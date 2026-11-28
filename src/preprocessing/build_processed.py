#!/usr/bin/env python3
"""Etapa 02 — Constrói data/processed/ a partir de data/raw/ (ROAD + HCRL).

Para cada captura, gera um Parquet no esquema normalizado (ver parsers.py)
com as colunas adicionais:
    segment : int32 — segmento contíguo (novo segmento após gap > limiar)

e registra em notebooks/output/preprocess_summary.json:
    - contagens por captura (frames, rótulos, segmentos, tempo de gap removido)
    - validações da rotulagem do ROAD (ver docs/02):
        * fabricação vs. masquerade: nº de injetados na fabricação deve ser
          próximo do nº de injetados na variante masquerade (que é gabarito
          direto, pois lá os legítimos foram removidos pelo dataset);
        * taxa de casamento do padrão de payload FORA da janela de injeção
          (estimativa de contaminação por casamento acidental);
        * fuzzing: payloads FF..FF fora da janela (idem).

Determinístico; reexecutar do zero produz os mesmos arquivos.
Execução: .venv/bin/python src/preprocessing/build_processed.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from preprocessing.parsers import (  # noqa: E402
    assign_segments,
    parse_hcrl_attack_csv,
    parse_hcrl_normal_txt,
    parse_road_log,
)
from preprocessing.road_labels import (  # noqa: E402
    FUZZING_PAYLOAD,
    label_road_attack,
    payload_matches,
)

RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
SUMMARY_PATH = ROOT / "notebooks" / "output" / "preprocess_summary.json"

# Limiar de segmentação por gap (s). Justificativa (docs/02, P4): mediana dos
# gaps ~243 us e p99 <= 5,8 ms em todos os arquivos HCRL; os únicos gaps acima
# de 0,72 s são as pausas de standby (22 s a 2,15 h). 1 s fica ~3 ordens de
# magnitude acima do p99 e não corta tráfego legítimo.
GAP_THRESHOLD_S = 1.0


def base_stats(df: pd.DataFrame) -> dict:
    gaps = df["timestamp"].diff().fillna(0.0)
    seg_gap_time = float(gaps[gaps > GAP_THRESHOLD_S].sum())
    span = float(df["timestamp"].iloc[-1] - df["timestamp"].iloc[0])
    lab = df["label"].value_counts().to_dict()
    return {
        "n_frames": int(len(df)),
        "n_label_benign": int(lab.get(0, 0)),
        "n_label_attack": int(lab.get(1, 0)),
        "n_label_unknown": int(lab.get(-1, 0)),
        "n_segments": int(df["segment"].nunique()),
        "span_sec": round(span, 3),
        "active_sec": round(span - seg_gap_time, 3),
        "gap_removed_sec": round(seg_gap_time, 3),
        "n_unique_ids": int(df["arb_id"].nunique()),
    }


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def process_road(summary: dict) -> None:
    road = RAW / "road"
    amb_meta = json.load(open(road / "ambient" / "capture_metadata.json"))
    atk_meta = json.load(open(road / "attacks" / "capture_metadata.json"))

    summary["road"] = {"ambient": {}, "attacks": {}, "label_validation": {}}

    for path in sorted((road / "ambient").glob("*.log")):
        df = parse_road_log(path)
        df["segment"] = assign_segments(df["timestamp"], GAP_THRESHOLD_S)
        write_parquet(df, OUT / "road" / "ambient" / f"{path.stem}.parquet")
        summary["road"]["ambient"][path.stem] = base_stats(df)

    fabric_counts: dict[str, int] = {}
    masq_counts: dict[str, int] = {}
    for path in sorted((road / "attacks").glob("*.log")):
        name = path.stem
        meta = atk_meta.get(name) or atk_meta.get(name.replace("_masquerade", ""))
        df = parse_road_log(path)
        df["label"] = label_road_attack(df, meta)
        df["segment"] = assign_segments(df["timestamp"], GAP_THRESHOLD_S)
        write_parquet(df, OUT / "road" / "attacks" / f"{name}.parquet")
        st = base_stats(df)

        # validação: casamentos de padrão fora da janela (contaminação)
        interval = meta.get("injection_interval")
        if interval is not None:
            t0 = df["timestamp"].iloc[0]
            outside = ~df["timestamp"].between(t0 + interval[0], t0 + interval[1])
            inj_id = str(meta.get("injection_id"))
            if inj_id.upper() == "XXX":
                false_like = int((outside & (df["payload"] == FUZZING_PAYLOAD)).sum())
                st["ff_payload_outside_window"] = false_like
            else:
                target_out = outside & (df["arb_id"] == int(inj_id, 16))
                st["target_frames_outside_window"] = int(target_out.sum())
                if not meta.get("modified", False):
                    match_out = target_out & payload_matches(
                        df["payload"], meta["injection_data_str"])
                    st["pattern_match_outside_window"] = int(match_out.sum())
            if name.endswith("_masquerade"):
                masq_counts[name.replace("_masquerade", "")] = st["n_label_attack"]
            elif inj_id.upper() != "XXX":
                fabric_counts[name] = st["n_label_attack"]
        summary["road"]["attacks"][name] = st

    # validação cruzada fabricação x masquerade
    for base, n_fab in fabric_counts.items():
        n_masq = masq_counts.get(base)
        if n_masq:
            summary["road"]["label_validation"][base] = {
                "n_injected_fabrication_rule": n_fab,
                "n_injected_masquerade_baseline": n_masq,
                "ratio": round(n_fab / n_masq, 4),
            }


def process_hcrl(summary: dict) -> None:
    hcrl = RAW / "hcrl"
    summary["hcrl"] = {}
    for name in ["DoS_dataset.csv", "Fuzzy_dataset.csv",
                 "gear_dataset.csv", "RPM_dataset.csv"]:
        df = parse_hcrl_attack_csv(hcrl / name)
        df["segment"] = assign_segments(df["timestamp"], GAP_THRESHOLD_S)
        stem = name.rsplit(".", 1)[0]
        write_parquet(df, OUT / "hcrl" / f"{stem}.parquet")
        st = base_stats(df)
        # distribuição de rótulos por segmento (os ataques ficam de um lado
        # da pausa de standby?)
        st["attack_frames_per_segment"] = {
            str(k): int(v) for k, v in
            df[df["label"] == 1].groupby("segment").size().items()
        }
        summary["hcrl"][stem] = st

    df = parse_hcrl_normal_txt(hcrl / "normal_run_data.txt")
    df["segment"] = assign_segments(df["timestamp"], GAP_THRESHOLD_S)
    write_parquet(df, OUT / "hcrl" / "normal_run_data.parquet")
    st = base_stats(df)
    st["n_bad_lines_discarded"] = df.attrs.get("n_bad_lines", 0)
    summary["hcrl"]["normal_run_data"] = st


def main() -> None:
    summary = {"gap_threshold_s": GAP_THRESHOLD_S}
    print("Processando ROAD...")
    process_road(summary)
    print("Processando HCRL...")
    process_hcrl(summary)
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(SUMMARY_PATH, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"Resumo salvo em {SUMMARY_PATH}")

    print("\n=== Validação da rotulagem ROAD (fabricação vs masquerade) ===")
    for base, v in summary["road"]["label_validation"].items():
        print(f"  {base}: regra={v['n_injected_fabrication_rule']:,} "
              f"baseline={v['n_injected_masquerade_baseline']:,} "
              f"razão={v['ratio']}")


if __name__ == "__main__":
    main()
