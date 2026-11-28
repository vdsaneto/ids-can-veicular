#!/usr/bin/env python3
"""Etapa 11 / E3 — De qual trecho benigno saíram as suspensões e as
masquerades do CAN-MIRGU? (pré-requisito para usar Day_3/Day_4 no perfil)

As suspensões e masquerades são sintéticas: tráfego gravado do qual quadros
do ID-alvo foram removidos. Se esse tráfego for parte de Day_3/Day_4, usar
esses dias no perfil vazaria o próprio teste. Verificação em duas camadas:
1. Tempo: interseção dos intervalos [t0, t1] de cada arquivo com os dias
   benignos (os timestamps são absolutos, não normalizados).
2. Conteúdo (independe do timestamp): amostras de k-gramas da sequência
   (arb_id, payload), como em ctt_diag.py. Nas suspensões usam-se todos os
   quadros (o rótulo 1 marca o intervalo inteiro); nas masquerades e ataques
   reais, só os de rótulo 0. Cobertura de A por B = fração das amostras de A
   presentes em B.

Execução (da raiz): .venv/bin/python -I src/preprocessing/mirgu_provenance.py
Saída: notebooks/output/mirgu_provenance.json
"""

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from preprocessing.ctt_diag import K, MOD, kgram_samples  # noqa: E402

PROC = ROOT / "data" / "processed" / "mirgu"
REPORT = ROOT / "notebooks" / "output" / "mirgu_provenance.json"


def samples(rel: str, all_frames: bool) -> tuple[pd.DataFrame, float, float]:
    df = pd.read_parquet(PROC / f"{rel}.parquet",
                         columns=["timestamp", "arb_id", "payload", "label"])
    t0, t1 = float(df["timestamp"].iloc[0]), float(df["timestamp"].iloc[-1])
    if not all_frames:
        df = df[df["label"] == 0]
    s = kgram_samples(df).drop_duplicates("h", keep=False)
    return s, t0, t1


def main() -> None:
    rels = sorted(str(p.relative_to(PROC).with_suffix(""))
                  for p in PROC.glob("*/**/*.parquet"))
    benign = [r for r in rels if r.startswith("Benign/")]
    queries = [r for r in rels if r.startswith(("Attack/Suspension",
                                                "Attack/Masquerade"))]
    reals = [r for r in rels if r.startswith("Attack/Real")]
    S, span = {}, {}
    for r in benign + queries + reals:
        S[r], t0, t1 = samples(r, all_frames=r.startswith(
            "Attack/Suspension"))
        span[r] = (t0, t1)
        print(r, len(S[r]), flush=True)
    sets = {r: set(s["h"]) for r, s in S.items()}
    out = {"params": {"k": K, "mod": MOD},
           "benign_spans": {b: span[b] for b in benign}, "queries": {}}
    for q in queries:
        cov = {b: len(sets[q] & sets[b]) / max(len(sets[q]), 1)
               for b in benign + reals + queries if b != q}
        top = sorted(cov.items(), key=lambda kv: -kv[1])[:3]
        out["queries"][q] = {
            "span": span[q], "n_samples": len(sets[q]),
            "time_overlap_with_benign_days": {
                b: max(0.0, min(span[q][1], span[b][1])
                       - max(span[q][0], span[b][0])) for b in benign},
            "coverage_by_benign_days": {b: round(cov[b], 4) for b in benign},
            "top_sources": [(b, round(c, 4)) for b, c in top],
        }
    with open(REPORT, "w") as f:
        json.dump(out, f, indent=1)
    for q, v in out["queries"].items():
        print(q, v["coverage_by_benign_days"], v["top_sources"][:2])


if __name__ == "__main__":
    main()
