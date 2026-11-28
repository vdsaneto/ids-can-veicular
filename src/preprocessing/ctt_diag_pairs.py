#!/usr/bin/env python3
"""Etapa 11 / E3 — Segunda parte do diagnóstico do can-train-and-test:
pares de base benigna comum, artefato de timestamp e vazamento por conjunto.

Parte de notebooks/output/ctt_diag_base_benigna.json (ctt_diag.py) e verifica:
1. Pares com cobertura >= 0,99: a sequência benigna (arb_id, payload) é
   idêntica quadro a quadro? Comprimento, duração e |Δts| após alinhar o
   início (o timestamp foi refeito ou só deslocado?).
2. Temporização global de cada arquivo (só quadros benignos): mediana do
   intervalo entre quadros consecutivos e fração < 50 µs. A 500 kbit/s o
   menor quadro CAN leva ~94 µs; intervalos sistematicamente menores indicam
   timestamps que não são do barramento.
3. Efeito do artefato nas features por (janela, ID): para cada par
   attack-free × arquivo de ataque com a mesma base, compara as features
   extraídas (só quadros benignos do arquivo de ataque) nos mesmos pares
   (janela, ID).
4. Vazamento por conjunto: arquivos de teste cuja base benigna é a de um
   arquivo do train_01 do mesmo conjunto.

Execução (da raiz): .venv/bin/python -I src/preprocessing/ctt_diag_pairs.py
Saída: notebooks/output/ctt_diag_pares_timestamp.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from features.extract import extract_capture  # noqa: E402

CTT = ROOT / "data" / "processed" / "ctt"
SRC = ROOT / "notebooks" / "output" / "ctt_diag_base_benigna.json"
REPORT = ROOT / "notebooks" / "output" / "ctt_diag_pares_timestamp.json"
MIN_FRAME_S = 94e-6  # quadro CAN de 0 byte a 500 kbit/s (47 bits)
FEATS = ["n_frames", "freq_hz", "mean_iat", "std_iat", "min_iat",
         "payload_entropy_bits"]


def benign(md5: str) -> pd.DataFrame:
    df = pd.read_parquet(CTT / "files" / f"{md5}.parquet")
    return df[df["label"] == 0].reset_index(drop=True)


def kind(name: str) -> str:
    if name.startswith("attack-free"):
        return "attack-free"
    return "accessory" if name.startswith("accessory") else "attack"


def main() -> None:
    man = pd.read_csv(CTT / "manifest.csv")
    files = man.drop_duplicates("md5").set_index("md5")
    diag = json.load(open(SRC))
    pairs = pd.DataFrame(diag["pairs_coverage_ge_0.05"])
    strong = pairs[pairs["coverage_a_by_b"] >= 0.99].copy()
    strong["key"] = [tuple(sorted(x)) for x in zip(strong.a_md5, strong.b_md5)]
    strong = strong.drop_duplicates("key")

    # 1. identidade quadro a quadro
    pair_rows = []
    for p in strong.itertuples():
        A, B = benign(p.a_md5), benign(p.b_md5)
        n = min(len(A), len(B))
        same = ((A["arb_id"].to_numpy()[:n] == B["arb_id"].to_numpy()[:n])
                & (A["payload"].to_numpy()[:n] == B["payload"].to_numpy()[:n]))
        ta = A["timestamp"].to_numpy()[:n] - A["timestamp"].iloc[0]
        tb = B["timestamp"].to_numpy()[:n] - B["timestamp"].iloc[0]
        pair_rows.append({
            "vehicle": files.loc[p.a_md5, "vehicle"],
            "a": files.loc[p.a_md5, "file"], "b": files.loc[p.b_md5, "file"],
            "a_md5": p.a_md5, "b_md5": p.b_md5,
            "len_a": len(A), "len_b": len(B),
            "identical_sequence": bool(len(A) == len(B) and same.all()),
            "frac_same_position": float(same.mean()),
            "dur_a_s": float(ta[-1]), "dur_b_s": float(tb[-1]),
            "abs_dts_p99_ms": float(np.quantile(np.abs(tb - ta), 0.99) * 1e3),
            "abs_dts_max_ms": float(np.abs(tb - ta).max() * 1e3),
        })
        print(pair_rows[-1]["vehicle"], pair_rows[-1]["a"], pair_rows[-1]["b"],
              pair_rows[-1]["identical_sequence"], flush=True)
    PR = pd.DataFrame(pair_rows)

    # 2. temporização global
    timing = []
    for md5, r in files.iterrows():
        t = benign(md5)["timestamp"].to_numpy()
        g = np.diff(t)
        timing.append({"md5": md5, "vehicle": r.vehicle, "file": r.file,
                       "kind": kind(r.file),
                       "median_gap_us": float(np.median(g) * 1e6),
                       "frac_gap_below_min_frame": float((g < MIN_FRAME_S)
                                                         .mean()),
                       "frac_gap_lt_50us": float((g < 50e-6).mean())})
    T = pd.DataFrame(timing)
    t_sum = T.groupby(["vehicle", "kind"]).agg(
        n=("file", "size"), median_gap_us_min=("median_gap_us", "min"),
        median_gap_us_max=("median_gap_us", "max"),
        frac_lt50_min=("frac_gap_lt_50us", "min"),
        frac_lt50_max=("frac_gap_lt_50us", "max")).round(4).reset_index()

    # 3. efeito nas features (pares attack-free × ataque)
    feat_rows = []
    for p in PR.itertuples():
        ka, kb = kind(p.a), kind(p.b)
        if {ka, kb} != {"attack-free", "attack"}:
            continue
        af, at = (p.a_md5, p.b_md5) if ka == "attack-free" else (p.b_md5,
                                                                 p.a_md5)
        ra, _, _ = extract_capture(benign(af), 1.0)
        rb, _, _ = extract_capture(benign(at), 1.0)
        j = ra.merge(rb, on=["segment", "win", "arb_id"], suffixes=("_a", "_b"))
        row = {"vehicle": p.vehicle, "attack_free": files.loc[af, "file"],
               "attack_file": files.loc[at, "file"], "n_pairs": len(j)}
        for c in FEATS:
            x, y = j[f"{c}_a"].astype(float), j[f"{c}_b"].astype(float)
            rel = (y - x).abs() / x.abs().replace(0, np.nan)
            row[f"{c}_frac_identical"] = float((x == y).mean())
            row[f"{c}_rel_diff_median"] = float(rel.median())
            row[f"{c}_rel_diff_p99"] = float(rel.quantile(0.99))
        feat_rows.append(row)
        print("features", row["vehicle"], row["attack_free"],
              row["attack_file"], flush=True)

    # 4. vazamento por conjunto: base de arquivo de teste = base de um
    # arquivo do train_01 do mesmo conjunto
    partner = {}
    # parceiro = cobertura >= 0,99 em algum sentido (inclui uma base contida
    # na outra, ex.: traverse fuzzing-1 ⊃ DoS-3), não só sequência idêntica
    for p in PR.itertuples():
        partner.setdefault(p.a_md5, set()).add(p.b_md5)
        partner.setdefault(p.b_md5, set()).add(p.a_md5)
    leak = []
    for set_, g in man.groupby("set"):
        train = set(g.loc[g["subset"] == "train_01", "md5"])
        for r in g[g["subset"] != "train_01"].itertuples():
            src = sorted(files.loc[m, "file"] for m in partner.get(r.md5, ())
                         if m in train)
            if src:
                leak.append({"set": set_, "subset": r.subset, "file": r.file,
                             "vehicle": r.vehicle, "train_partner": src})
    L = pd.DataFrame(leak)
    n_test = man[man["subset"] != "train_01"].groupby(["set", "subset"]).size()
    leak_sum = (L.groupby(["set", "subset"]).size().reindex(n_test.index)
                .fillna(0).astype(int).rename("n_with_train_base")
                .to_frame().assign(n_files=n_test).reset_index()
                if len(L) else n_test.rename("n_files").reset_index())

    rpt = {
        "min_frame_s": MIN_FRAME_S,
        "n_strong_pairs": int(len(PR)),
        "n_identical_sequence": int(PR["identical_sequence"].sum()),
        "pair_kinds": PR.assign(k=[f"{kind(a)}×{kind(b)}" for a, b in
                                   zip(PR.a, PR.b)])["k"].value_counts()
        .to_dict(),
        "abs_dts_max_ms_over_pairs": float(PR["abs_dts_max_ms"].max()),
        "files_without_partner": int(len(files) - len(partner)),
        "pairs": PR.to_dict(orient="records"),
        "timing_summary": t_sum.to_dict(orient="records"),
        "timing_per_file": T.to_dict(orient="records"),
        "feature_effect": feat_rows,
        "leak_per_set_summary": leak_sum.to_dict(orient="records"),
        "leak_per_set": L.to_dict(orient="records"),
    }
    with open(REPORT, "w") as f:
        json.dump(rpt, f, indent=1, default=str)
    print({k: rpt[k] for k in ["n_strong_pairs", "n_identical_sequence",
                               "pair_kinds", "abs_dts_max_ms_over_pairs",
                               "files_without_partner"]})
    print(t_sum.to_string())
    print(leak_sum.to_string())


if __name__ == "__main__":
    main()
