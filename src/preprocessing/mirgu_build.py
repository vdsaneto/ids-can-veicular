#!/usr/bin/env python3
"""Etapa 11 / E3 — Converte o CAN-MIRGU (Rajapaksha et al.) para o esquema
normalizado do projeto (ver parsers.py) e extrai os intervalos de ataque.

Entrada: data/raw/mirgu/{Attack/<tipo>/*.log, Attack/Attacks_metadata.json,
         Benign/Day_N/*.log}. Linha do log: "(ts) can0 ID#DATA rótulo".
Saída:
    data/processed/mirgu/<mesmo caminho>.parquet — timestamp, arb_id, dlc,
        payload, label (rótulo do arquivo), segment
    data/processed/mirgu/intervals.json — por arquivo de ataque, a lista de
        intervalos [{target_id, start, end, technique, kind}] tirada do JSON
        de metadados (que tem vírgulas finais; é lido de forma tolerante)
    notebooks/output/mirgu_manifest.json — contagens e validações

Rótulo do arquivo: nas suspensões, label = 1 marca TODOS os quadros dentro do
intervalo (não há quadro removido para rotular); nas injeções e masquerades,
marca os quadros injetados. A avaliação usa os intervalos (D58), não esse
rótulo, para os pares de supressão.

Execução (da raiz): .venv/bin/python -I src/preprocessing/mirgu_build.py
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from preprocessing.build_processed import GAP_THRESHOLD_S  # noqa: E402
from preprocessing.parsers import assign_segments  # noqa: E402

RAW = ROOT / "data" / "raw" / "mirgu"
OUT = ROOT / "data" / "processed" / "mirgu"
REPORT = ROOT / "notebooks" / "output" / "mirgu_manifest.json"

# nome do arquivo -> chave no JSON, quando diferem
META_KEY = {
    "Steering_angle_replay": "Steering_angle_replay_attack",
    "Reverse_speedometer_fuzzing_attack": "Reverse_speedometer_and_fuzzing_attack",
    "Fuzzing_valid_IDs_DoS": "Fuzzing_valid_IDs_and_DoS_attack",
}
_LINE = re.compile(r"^\((\d+\.\d+)\) (\S+) ([0-9A-Fa-f]{3})#([0-9A-Fa-f]*) ([01])$")


def load_metadata(path: Path) -> dict:
    txt = re.sub(r",(\s*[}\]])", r"\1", path.read_text())
    return json.loads(txt)


def intervals_of(entry: dict) -> list[dict]:
    """Intervalos de um registro do JSON. Chaves: *_interval ou
    *_interval_N, com *_CAN_id[_N] e attack_technique[_N] correspondentes."""
    out = []
    for k, iv in entry.items():
        m = re.fullmatch(r"(injection|masquerade|suspension)_interval(_\d+)?", k)
        if not m:
            continue
        kind, suf = m.group(1), m.group(2) or ""
        cid = entry.get(f"{kind}_CAN_id{suf}", entry.get(f"{kind}_CAN_id"))
        tech = entry.get(f"attack_technique{suf}",
                         entry.get("attack_technique"))
        out.append({"kind": kind, "target_id": None if cid in (None, "XXX")
                    else int(cid, 16), "target_id_str": cid,
                    "start": float(iv[0]), "end": float(iv[1]),
                    "technique": tech})
    return sorted(out, key=lambda d: d["start"])


def parse_mirgu_log(path: Path) -> pd.DataFrame:
    lines = pd.read_csv(path, header=None, names=["line"], sep="\x01",
                        engine="c", dtype=str)["line"]
    parts = lines.str.extract(_LINE)
    if parts.isna().any().any():
        bad = int(parts.isna().any(axis=1).sum())
        raise ValueError(f"{path}: {bad} linha(s) fora do formato")
    payload = parts[3].str.upper()
    if (payload.str.len() > 16).any() or (payload.str.len() % 2).any():
        raise ValueError(f"{path}: payload inválido")
    df = pd.DataFrame({
        "timestamp": parts[0].astype(np.float64),
        "arb_id": parts[2].apply(int, base=16).astype(np.uint16),
        "dlc": (payload.str.len() // 2).astype(np.uint8),
        "payload": payload,
        "label": parts[4].astype(np.int8),
    })
    d = np.diff(df["timestamp"].to_numpy())
    df.attrs["n_ts_inversions"] = int((d < 0).sum())
    df.attrs["interfaces"] = sorted(parts[1].unique().tolist())
    if (d < 0).any():
        df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    df["segment"] = assign_segments(df["timestamp"], GAP_THRESHOLD_S)
    return df


def main() -> None:
    meta = load_metadata(RAW / "Attack" / "Attacks_metadata.json")
    intervals, files, used = {}, {}, set()
    for log in sorted(RAW.glob("*/**/*.log")):
        rel = log.relative_to(RAW).with_suffix("")
        df = parse_mirgu_log(log)
        (OUT / rel.parent).mkdir(parents=True, exist_ok=True)
        df.to_parquet(OUT / f"{rel}.parquet", index=False)
        ts = df["timestamp"].to_numpy()
        info = {"n_frames": int(len(df)), "n_label1": int(df["label"].sum()),
                "n_ids": int(df["arb_id"].nunique()),
                "t0": float(ts[0]), "t1": float(ts[-1]),
                "n_segments": int(df["segment"].max() + 1),
                "n_ts_inversions": df.attrs["n_ts_inversions"],
                "interfaces": df.attrs["interfaces"]}
        if rel.parts[0] == "Attack":
            key = META_KEY.get(log.stem, log.stem)
            if key not in meta:
                raise KeyError(f"{rel}: sem registro no JSON ({key})")
            used.add(key)
            ivs = intervals_of(meta[key])
            if not ivs:
                raise ValueError(f"{rel}: registro sem intervalo")
            for iv in ivs:  # o intervalo tem de cair dentro do arquivo
                iv["inside_file"] = bool(ts[0] <= iv["start"] < iv["end"]
                                         <= ts[-1])
                lab = df["label"].to_numpy() == 1
                inside = (ts >= iv["start"]) & (ts <= iv["end"])
                iv["n_label1_inside"] = int((lab & inside).sum())
            info["n_label1_outside_all_intervals"] = int(
                ((df["label"].to_numpy() == 1) & ~np.any(
                    [(ts >= iv["start"]) & (ts <= iv["end"]) for iv in ivs],
                    axis=0)).sum())
            intervals[str(rel)] = {"meta_key": key,
                                   "attack_type": meta[key].get("attack_type"),
                                   "intervals": ivs}
        files[str(rel)] = info
        print(rel, info, flush=True)
    with open(OUT / "intervals.json", "w") as f:
        json.dump(intervals, f, indent=1)
    rpt = {"source": str(RAW.relative_to(ROOT)), "files": files,
           "metadata_keys_without_file": sorted(set(meta) - used),
           "intervals_outside_file": [k for k, v in intervals.items()
                                      if not all(i["inside_file"]
                                                 for i in v["intervals"])]}
    with open(REPORT, "w") as f:
        json.dump(rpt, f, indent=1)
    print({k: v for k, v in rpt.items() if k != "files"})


if __name__ == "__main__":
    main()
