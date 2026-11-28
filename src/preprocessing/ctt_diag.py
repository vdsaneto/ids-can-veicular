#!/usr/bin/env python3
"""Etapa 11 / E3 — Diagnóstico de base benigna repetida no can-train-and-test
(D55; ajuste (b) da E3: os arquivos sem ataque também foram regravados?).

Pergunta: o tráfego benigno (label 0) de um arquivo de teste é uma gravação
nova ou a mesma gravação de um arquivo de treino com ataques inseridos?
Tamanho de arquivo não prova nada; aqui a comparação é pelo conteúdo.

Método (cego aos nomes dos arquivos):
1. Para cada CSV distinto (md5), a sequência de quadros benignos vira uma
   sequência de tokens t_i = hash64(arb_id, payload). Quadros de ataque são
   removidos, de modo que um ataque inserido sobre uma base não altera a
   sequência benigna (masquerade/alteração de payload só abre lacunas).
2. Hash de k = K quadros consecutivos (polinomial mod 2^64). Amostragem
   definida pelo conteúdo: guardam-se as posições com hash % MOD == 0, de modo
   que a mesma base gera as mesmas amostras em qualquer arquivo.
3. Cobertura de A por B = fração das amostras de A que aparecem em B.
   Para cada par com amostras em comum, o deslocamento de timestamp
   (ts_B - ts_A) das amostras comuns: se for constante, a base é a mesma
   inclusive no eixo do tempo ("com timestamp"); se o conteúdo coincide mas o
   tempo não, a base foi reaproveitada com timestamps refeitos.
Calibração: pares de veículos diferentes (cobertura esperada ~0) e
attack-free-1 × attack-free-2 do mesmo veículo.

Execução (da raiz): .venv/bin/python -I src/preprocessing/ctt_diag.py
Saída: notebooks/output/ctt_diag_base_benigna.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CTT = ROOT / "data" / "processed" / "ctt"
REPORT = ROOT / "notebooks" / "output" / "ctt_diag_base_benigna.json"

K = 32
MOD = 128
B = np.uint64(0x100000001B3)
TS_TOL = 1e-6  # s; deslocamento "constante" = todas as amostras comuns a TS_TOL do modal


def kgram_samples(ben: pd.DataFrame, k: int = K, mod: int = MOD
                  ) -> pd.DataFrame:
    """Amostras de k-gramas (h, pos, ts) da sequência de quadros recebida
    (colunas timestamp, arb_id, payload); o chamador escolhe os quadros."""
    tok = pd.util.hash_pandas_object(ben[["arb_id", "payload"]], index=False
                                     ).to_numpy(np.uint64)
    n = len(tok) - k + 1
    if n <= 0:
        return pd.DataFrame({"h": [], "pos": [], "ts": []})
    h = np.zeros(n, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for j in range(k):
            h = h * B + tok[j:j + n]
    keep = np.where(h % np.uint64(mod) == 0)[0]
    return pd.DataFrame({"h": h[keep], "pos": keep,
                         "ts": ben["timestamp"].to_numpy()[keep]})


def main() -> None:
    man = pd.read_csv(CTT / "manifest.csv")
    files = man.drop_duplicates("md5").reset_index(drop=True)
    samples = []
    for i, r in files.iterrows():
        df = pd.read_parquet(CTT / "files" / f"{r.md5}.parquet",
                             columns=["timestamp", "arb_id", "payload", "label"])
        s = kgram_samples(df[df["label"] == 0])
        # k-gramas repetidos dentro do próprio arquivo (tráfego estático) são
        # ambíguos para o alinhamento; ficam fora
        s = s.drop_duplicates("h", keep=False)
        s["f"] = i
        samples.append(s)
        print(i, r.vehicle, r.subset, r.file, len(s), flush=True)
    allS = pd.concat(samples, ignore_index=True)
    n_samp = allS.groupby("f").size()

    j = allS.merge(allS, on="h", suffixes=("_a", "_b"))
    j = j[j["f_a"] != j["f_b"]]
    j["dts"] = j["ts_b"] - j["ts_a"]
    pairs = []
    for (fa, fb), g in j.groupby(["f_a", "f_b"]):
        mode = g["dts"].round(6).mode().iloc[0]
        at_mode = (np.abs(g["dts"] - mode) <= TS_TOL).mean()
        a, b = files.loc[fa], files.loc[fb]
        pairs.append({
            "a": f"{a.vehicle}:{a.file}", "b": f"{b.vehicle}:{b.file}",
            "a_md5": a.md5, "b_md5": b.md5,
            "same_vehicle": bool(a.vehicle == b.vehicle),
            "coverage_a_by_b": round(g["h"].nunique() / n_samp[fa], 4),
            "n_common": int(g["h"].nunique()),
            "dts_mode_s": float(mode),
            "frac_common_at_mode": round(float(at_mode), 4),
        })
    P = pd.DataFrame(pairs)

    # melhor fonte de cada arquivo e cobertura total pela união dos outros
    union_cov = (j.groupby("f_a")["h"].nunique() / n_samp).reindex(
        range(len(files))).fillna(0)
    per_file = []
    for i, r in files.iterrows():
        sub = P[P["a_md5"] == r.md5].sort_values("coverage_a_by_b",
                                                 ascending=False)
        top = sub.iloc[0].to_dict() if len(sub) else {}
        occ = man[man["md5"] == r.md5]
        per_file.append({
            "md5": r.md5, "vehicle": r.vehicle, "file": r.file,
            "appears_in": sorted(f"{s}/{u}" for s, u in
                                 zip(occ["set"], occ["subset"])),
            "n_samples": int(n_samp[i]),
            "coverage_by_union_of_others": round(float(union_cov[i]), 4),
            "best_source": top.get("b"), "best_coverage":
                top.get("coverage_a_by_b", 0.0),
            "best_dts_mode_s": top.get("dts_mode_s"),
            "best_frac_at_mode": top.get("frac_common_at_mode"),
        })
    F = pd.DataFrame(per_file)
    cross = P[~P["same_vehicle"]]["coverage_a_by_b"]
    rpt = {
        "params": {"k": K, "mod": MOD, "ts_tol_s": TS_TOL},
        "n_distinct_files": int(len(files)),
        "calibration": {
            "cross_vehicle_pairs_with_common": int(len(cross)),
            "cross_vehicle_max_coverage": float(cross.max()) if len(cross)
            else 0.0,
        },
        "per_file": F.to_dict(orient="records"),
        "pairs_coverage_ge_0.05": P[P["coverage_a_by_b"] >= 0.05]
        .sort_values(["a", "coverage_a_by_b"], ascending=[True, False])
        .to_dict(orient="records"),
    }
    with open(REPORT, "w") as f:
        json.dump(rpt, f, indent=1)
    pd.set_option("display.width", 200)
    print(F[["vehicle", "file", "n_samples", "coverage_by_union_of_others",
             "best_source", "best_coverage", "best_dts_mode_s",
             "best_frac_at_mode"]].to_string())
    print(rpt["calibration"])


if __name__ == "__main__":
    main()
