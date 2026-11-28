#!/usr/bin/env python3
"""Etapa 11 / E3 — Duas verificações nos dados do ctt sobre o método de
Kidmose e Meng (2024), sem reproduzir o modelo deles.

Kidmose e Meng classificam quadro a quadro com `timestamp`, `time delta`
(diferença para o quadro anterior, de qualquer ID), ID e bytes do payload, e
descartam as amostras com time delta negativo, que tomam por "capturas
emendadas" (§III-B). Aqui, na ordem original de cada CSV distinto:

1. Delta negativo: quantos quadros seriam descartados, quantos têm rótulo 1
   e que fração dos quadros de ataque some, por tipo de ataque.
2. O que o time delta separa (AUC, com 0,5 = nada):
   (a) dentro dos arquivos de ataque, quadro de ataque × quadro benigno
       (sinal do ataque);
   (b) quadros benignos de arquivo de ataque × quadros de attack-free e
       accessory (o atalho da D63: o arquivo, não o ataque).
   AUC calculada sobre o delta com sinal invertido (delta menor = mais
   suspeito), por veículo.

Execução (da raiz): .venv/bin/python -I src/preprocessing/ctt_kidmose_check.py
Saída: notebooks/output/ctt_kidmose_check.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from detection.evaluate import compute_auc  # noqa: E402
from preprocessing.ctt_build import RAW  # noqa: E402

MAN = ROOT / "data" / "processed" / "ctt" / "manifest.csv"
OUT = ROOT / "notebooks" / "output" / "ctt_kidmose_check.json"
SAMPLE = 200_000  # quadros por grupo e veículo para a AUC
SEED = 42


def kind(name: str) -> str:
    if name.startswith("attack-free"):
        return "attack-free"
    return "accessory" if name.startswith("accessory") else "attack"


def main() -> None:
    rng = np.random.default_rng(SEED)
    man = pd.read_csv(MAN)
    files = man.drop_duplicates("md5")
    neg_rows, by_type = [], {}
    deltas: dict = {}  # (veículo, grupo) -> lista de arrays
    for r in files.itertuples():
        csv = RAW / r.set / r.subset / f"{r.file}.csv"
        df = pd.read_csv(csv, usecols=["timestamp", "attack"],
                         dtype={"timestamp": np.float64, "attack": np.int8})
        d = np.diff(df["timestamp"].to_numpy())
        lab = df["attack"].to_numpy()[1:]
        k = kind(r.file)
        neg = d < 0
        if k == "attack":
            t = r.file.rsplit("-", 1)[0]
            e = by_type.setdefault(t, {"n_attack": 0, "n_attack_dropped": 0,
                                       "n_dropped": 0})
            e["n_attack"] += int(df["attack"].sum())
            e["n_attack_dropped"] += int((neg & (lab == 1)).sum())
            e["n_dropped"] += int(neg.sum())
            pos = d[(lab == 1) & ~neg]
            ben = d[(lab == 0) & ~neg]
            deltas.setdefault((r.vehicle, "attack_frame"), []).append(pos)
            deltas.setdefault((r.vehicle, "benign_in_attack_file"),
                              []).append(ben)
        else:
            deltas.setdefault((r.vehicle, "benign_file"), []).append(d[~neg])
        neg_rows.append({"vehicle": r.vehicle, "file": r.file, "kind": k,
                         "n_frames": int(len(df)), "n_neg": int(neg.sum()),
                         "n_neg_label1": int((neg & (lab == 1)).sum())})
        print(r.vehicle, r.file, int(neg.sum()), flush=True)

    N = pd.DataFrame(neg_rows)

    def sample(v, g):
        x = np.concatenate(deltas.get((v, g), [np.array([])]))
        return x if len(x) <= SAMPLE else rng.choice(x, SAMPLE, replace=False)

    sep = {}
    for v in sorted(files["vehicle"].unique()):
        a, b, c = (sample(v, "attack_frame"),
                   sample(v, "benign_in_attack_file"),
                   sample(v, "benign_file"))
        sep[v] = {
            "median_delta_us": {"attack_frame": float(np.median(a) * 1e6),
                                "benign_in_attack_file":
                                    float(np.median(b) * 1e6),
                                "benign_file": float(np.median(c) * 1e6)},
            # delta menor = mais suspeito: AUC sobre -delta
            "auc_attack_vs_benign_same_files": compute_auc(-a, -b),
            "auc_benign_attackfile_vs_benign_file": compute_auc(-b, -c),
        }
    rpt = {
        "params": {"sample_per_group": SAMPLE, "seed": SEED},
        "negative_delta": {
            "n_dropped": int(N["n_neg"].sum()),
            "n_dropped_label1": int(N["n_neg_label1"].sum()),
            "n_dropped_in_benign_files": int(
                N.loc[N["kind"] != "attack", "n_neg"].sum()),
            "by_attack_type": by_type,
        },
        "time_delta_separation": sep,
    }
    with open(OUT, "w") as f:
        json.dump(rpt, f, indent=1)
    print(json.dumps(rpt, indent=1))


if __name__ == "__main__":
    main()
