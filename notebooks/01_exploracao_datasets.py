#!/usr/bin/env python3
"""
Etapa 01 — Análise exploratória dos datasets ROAD e HCRL Car-Hacking.

Objetivo: caracterizar estrutura, volume, IDs CAN únicos e distribuição
normal vs. ataque de cada dataset, e produzir uma comparação estrutural
direta entre os dois — insumo para justificar a adoção de features
comportamentais universais (seção 4 do CONTEXTO_PROJETO.md).

Fontes dos formatos:
- ROAD: readme.md do próprio dataset (Verma et al., arXiv:2012.14600) —
  logs em formato candump `(timestamp) can0 ID#PAYLOAD`; ground truth de
  ataque em capture_metadata.json (injection_id, injection_interval).
- HCRL Car-Hacking: descrição oficial do HCRL (Korea University) — CSVs de
  ataque com colunas Timestamp, CAN ID, DLC, DATA[0..DLC-1], Flag (R/T);
  tráfego normal em .txt com formato próprio ("Timestamp: ... ID: ... DLC: ...").

Reprodutibilidade: o script é determinístico (não há amostragem nem
aleatoriedade); reexecutá-lo sobre os dados brutos intocados em data/raw/
produz sempre o mesmo eda_summary.json.

Execução (da raiz do projeto):
    python3 notebooks/01_exploracao_datasets.py
Saída:
    notebooks/output/eda_summary.json  (números citados em docs/01_exploracao_datasets.md)
"""

import csv
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT_DIR = Path(__file__).resolve().parent / "output"

# Formato candump usado nos .log do ROAD: "(1110000000.000000) can0 0F4#960C010204B10240"
ROAD_LINE = re.compile(r"^\((\d+\.\d+)\)\s+\S+\s+([0-9A-Fa-f]+)#([0-9A-Fa-f]*)")

# Formato do normal_run_data.txt do HCRL:
# "Timestamp: 1479121434.850202        ID: 0350    000    DLC: 8    05 28 84 66 6d 00 00 a2"
HCRL_NORMAL_LINE = re.compile(
    r"Timestamp:\s*([\d.]+)\s+ID:\s*([0-9a-fA-F]+)\s+\d+\s+DLC:\s*(\d+)\s*(.*)"
)


def parse_road_log(path: Path):
    """Percorre um .log do ROAD e retorna estatísticas agregadas."""
    n = 0
    ids = Counter()
    payload_len = Counter()
    ts_first = ts_last = None
    bad_lines = 0
    with open(path, "r", encoding="ascii", errors="strict") as f:
        for line in f:
            m = ROAD_LINE.match(line)
            if not m:
                if line.strip():
                    bad_lines += 1
                continue
            ts = float(m.group(1))
            can_id = int(m.group(2), 16)
            payload = m.group(3)
            if ts_first is None:
                ts_first = ts
            ts_last = ts
            n += 1
            ids[can_id] += 1
            payload_len[len(payload) // 2] += 1
    return {
        "n_msgs": n,
        "bad_lines": bad_lines,
        "ts_first": ts_first,
        "ts_last": ts_last,
        "duration_sec": (ts_last - ts_first) if n else None,
        "unique_ids": sorted(ids),
        "n_unique_ids": len(ids),
        "id_counter": ids,
        "payload_len_dist": dict(sorted(payload_len.items())),
    }


def analyze_road():
    road = RAW / "road"
    result = {"ambient": {}, "attacks": {}}

    amb_meta = json.load(open(road / "ambient" / "capture_metadata.json"))
    atk_meta = json.load(open(road / "attacks" / "capture_metadata.json"))
    result["ambient_metadata_keys"] = sorted(amb_meta[next(iter(amb_meta))].keys())
    result["attack_metadata_keys"] = sorted(atk_meta[next(iter(atk_meta))].keys())

    all_ids_ambient = Counter()
    for path in sorted((road / "ambient").glob("*.log")):
        stats = parse_road_log(path)
        all_ids_ambient.update(stats.pop("id_counter"))
        name = path.stem
        stats["on_dyno"] = amb_meta.get(name, {}).get("on_dyno")
        stats["elapsed_sec_metadata"] = amb_meta.get(name, {}).get("elapsed_sec")
        result["ambient"][name] = stats

    all_ids_attacks = Counter()
    for path in sorted((road / "attacks").glob("*.log")):
        name = path.stem
        stats = parse_road_log(path)
        id_counter = stats.pop("id_counter")
        all_ids_attacks.update(id_counter)

        # metadados: logs "_masquerade" compartilham a entrada do capture base
        meta = atk_meta.get(name) or atk_meta.get(name.replace("_masquerade", ""))
        stats["has_metadata"] = meta is not None
        if meta:
            stats["injection_id"] = meta.get("injection_id")
            stats["injection_data_str"] = meta.get("injection_data_str")
            stats["injection_interval"] = meta.get("injection_interval")
            stats["modified"] = meta.get("modified")
            # Estimativa de distribuição ataque vs. normal: mensagens dentro da
            # janela de injeção (intervalo relativo ao início da captura).
            interval = meta.get("injection_interval")
            inj_id = meta.get("injection_id")
            if interval and stats["ts_first"] is not None:
                t0 = stats["ts_first"] + interval[0]
                t1 = stats["ts_first"] + interval[1]
                in_window = 0
                target_in_window = 0
                target_total = 0
                # "XXX" indica que nenhum ID único foi alvo (ex.: fuzzing) —
                # ver readme.md do ROAD ("injected_aid = Null ... all aids are injected")
                inj_id_int = None
                if inj_id is not None:
                    try:
                        inj_id_int = int(str(inj_id), 16)
                    except ValueError:
                        inj_id_int = None
                with open(path, "r", encoding="ascii") as f:
                    for line in f:
                        m = ROAD_LINE.match(line)
                        if not m:
                            continue
                        ts = float(m.group(1))
                        cid = int(m.group(2), 16)
                        if inj_id_int is not None and cid == inj_id_int:
                            target_total += 1
                        if t0 <= ts <= t1:
                            in_window += 1
                            if inj_id_int is not None and cid == inj_id_int:
                                target_in_window += 1
                stats["window_sec"] = interval[1] - interval[0]
                stats["msgs_in_injection_window"] = in_window
                stats["pct_msgs_in_injection_window"] = round(100 * in_window / stats["n_msgs"], 2)
                stats["target_id_msgs_total"] = target_total if inj_id_int is not None else None
                stats["target_id_msgs_in_window"] = target_in_window if inj_id_int is not None else None
        result["attacks"][name] = stats

    result["n_unique_ids_ambient"] = len(all_ids_ambient)
    result["n_unique_ids_attacks"] = len(all_ids_attacks)
    result["n_unique_ids_total"] = len(set(all_ids_ambient) | set(all_ids_attacks))
    result["ids_only_in_attacks"] = sorted(
        f"0x{i:03X}" for i in set(all_ids_attacks) - set(all_ids_ambient)
    )
    result["_all_ids"] = sorted(set(all_ids_ambient) | set(all_ids_attacks))
    result["_benign_ids"] = sorted(all_ids_ambient)
    result["totals"] = {
        "n_msgs_ambient": sum(v["n_msgs"] for v in result["ambient"].values()),
        "n_msgs_attacks": sum(v["n_msgs"] for v in result["attacks"].values()),
    }
    return result


def analyze_hcrl_attack_csv(path: Path):
    """CSV sem cabeçalho: Timestamp, CAN ID (hex), DLC, DATA[0..DLC-1], Flag.

    O número de colunas varia com o DLC (linhas com DLC < 8 têm menos bytes),
    por isso o parsing é posicional a partir do fim (Flag = último campo).
    """
    n = 0
    flags = Counter()
    ids = set()
    ids_attack = Counter()
    dlc_dist = Counter()
    ts_first = ts_last = None
    n_fields_dist = Counter()
    with open(path, "r", encoding="ascii", newline="") as f:
        for row in csv.reader(f):
            if not row:
                continue
            n += 1
            ts = float(row[0])
            can_id = int(row[1], 16)
            dlc = int(row[2])
            flag = row[-1].strip()
            if ts_first is None:
                ts_first = ts
            ts_last = ts
            ids.add(can_id)
            flags[flag] += 1
            dlc_dist[dlc] += 1
            n_fields_dist[len(row)] += 1
            if flag == "T":
                ids_attack[can_id] += 1
    top_attack_ids = [
        {"id": f"0x{i:03X}", "n": c} for i, c in ids_attack.most_common(5)
    ]
    return {
        "n_msgs": n,
        "flags": dict(flags),
        "pct_attack": round(100 * flags.get("T", 0) / n, 2) if n else None,
        "n_unique_ids": len(ids),
        "n_unique_ids_flagged_T": len(ids_attack),
        "top_attack_ids": top_attack_ids,
        "dlc_dist": dict(sorted(dlc_dist.items())),
        "n_fields_dist": dict(sorted(n_fields_dist.items())),
        "ts_first": ts_first,
        "ts_last": ts_last,
        "duration_sec": (ts_last - ts_first) if n else None,
        "_ids": ids,
    }


def analyze_hcrl_normal_txt(path: Path):
    n = 0
    ids = set()
    dlc_dist = Counter()
    ts_first = ts_last = None
    bad_lines = 0
    with open(path, "r", encoding="ascii") as f:
        for line in f:
            m = HCRL_NORMAL_LINE.match(line)
            if not m:
                if line.strip():
                    bad_lines += 1
                continue
            n += 1
            ts = float(m.group(1))
            ids.add(int(m.group(2), 16))
            dlc_dist[int(m.group(3))] += 1
            if ts_first is None:
                ts_first = ts
            ts_last = ts
    return {
        "n_msgs": n,
        "bad_lines": bad_lines,
        "n_unique_ids": len(ids),
        "dlc_dist": dict(sorted(dlc_dist.items())),
        "ts_first": ts_first,
        "ts_last": ts_last,
        "duration_sec": (ts_last - ts_first) if n else None,
        "flags": None,  # arquivo normal não possui coluna Flag
        "_ids": ids,
    }


def analyze_hcrl():
    hcrl = RAW / "hcrl"
    result = {"files": {}}
    all_ids = set()
    for name in ["DoS_dataset.csv", "Fuzzy_dataset.csv", "gear_dataset.csv", "RPM_dataset.csv"]:
        stats = analyze_hcrl_attack_csv(hcrl / name)
        all_ids |= stats.pop("_ids")
        result["files"][name] = stats
    stats = analyze_hcrl_normal_txt(hcrl / "normal_run_data.txt")
    ids_normal = stats.pop("_ids")
    result["files"]["normal_run_data.txt"] = stats
    result["n_unique_ids_total"] = len(all_ids | ids_normal)
    result["n_unique_ids_attack_files"] = len(all_ids)
    result["n_unique_ids_normal_file"] = len(ids_normal)
    result["_all_ids"] = sorted(all_ids | ids_normal)
    result["_benign_ids"] = sorted(ids_normal)
    result["totals"] = {
        "n_msgs_total": sum(v["n_msgs"] for v in result["files"].values()),
        "n_msgs_flag_T": sum(
            (v["flags"] or {}).get("T", 0) for v in result["files"].values()
        ),
        "n_msgs_flag_R": sum(
            (v["flags"] or {}).get("R", 0) for v in result["files"].values()
        ),
    }
    return result


def compare(road, hcrl):
    road_ids = set(road.pop("_all_ids"))
    hcrl_ids = set(hcrl.pop("_all_ids"))
    inter = road_ids & hcrl_ids
    # Comparação restrita aos IDs benignos (tráfego ambiente/normal): é a
    # comparação relevante, pois os conjuntos "totais" incluem IDs aleatórios
    # injetados pelos ataques de fuzzing (no HCRL, todo o espaço de 2^11 IDs).
    road_benign = set(road.pop("_benign_ids"))
    hcrl_benign = set(hcrl.pop("_benign_ids"))
    inter_benign = road_benign & hcrl_benign
    return {
        "all_ids": {
            "n_ids_road": len(road_ids),
            "n_ids_hcrl": len(hcrl_ids),
            "n_ids_intersection": len(inter),
            "jaccard": round(len(inter) / len(road_ids | hcrl_ids), 4),
            "note": (
                "Conjuntos poluídos pelos IDs aleatórios do fuzzing (o HCRL "
                "Fuzzy cobre todo o espaço de 2^11 = 2048 IDs); usar a "
                "comparação benigna abaixo."
            ),
        },
        "benign_ids": {
            "n_ids_road_ambient": len(road_benign),
            "n_ids_hcrl_normal": len(hcrl_benign),
            "n_ids_intersection": len(inter_benign),
            "jaccard": round(
                len(inter_benign) / len(road_benign | hcrl_benign), 4
            ),
            "intersection": sorted(f"0x{i:03X}" for i in sorted(inter_benign)),
            "note": (
                "Interseção meramente numérica: mesmo quando um valor de ID "
                "existe nos dois veículos, a semântica (ECU/sinal) é diferente "
                "— IDs não são transferíveis entre datasets."
            ),
        },
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Analisando ROAD...")
    road = analyze_road()
    print("Analisando HCRL...")
    hcrl = analyze_hcrl()
    summary = {
        "road": road,
        "hcrl": hcrl,
        "comparison": compare(road, hcrl),
    }
    out = OUT_DIR / "eda_summary.json"
    with open(out, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"Resumo salvo em {out}")

    print("\n=== Síntese ===")
    print(f"ROAD: {road['totals']['n_msgs_ambient']:,} msgs ambient / "
          f"{road['totals']['n_msgs_attacks']:,} msgs em capturas de ataque / "
          f"{road['n_unique_ids_total']} IDs únicos")
    print(f"HCRL: {hcrl['totals']['n_msgs_total']:,} msgs / "
          f"{hcrl['n_unique_ids_total']} IDs únicos / "
          f"{hcrl['totals']['n_msgs_flag_T']:,} msgs com Flag=T")
    ben = summary["comparison"]["benign_ids"]
    print(f"IDs benignos: ROAD={ben['n_ids_road_ambient']} HCRL={ben['n_ids_hcrl_normal']} "
          f"interseção={ben['n_ids_intersection']} (Jaccard={ben['jaccard']})")


if __name__ == "__main__":
    main()
