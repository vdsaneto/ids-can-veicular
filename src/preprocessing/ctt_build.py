#!/usr/bin/env python3
"""Etapa 11 / E3 — Converte o can-train-and-test v1 (Lampe & Meng, 2024) para
o esquema normalizado do projeto (ver parsers.py).

Entrada: data/raw/ctt/v1/extracted/can-train-and-test/set_0X/<subset>/<nome>.csv
         colunas: timestamp, arbitration_id (hex), data_field (hex), attack (0/1)
Saída:
    data/processed/ctt/files/<md5>.parquet — um por CSV de conteúdo distinto
        (o mesmo arquivo reaparece em vários sub-conjuntos; ex.: set_01/test_04
        e set_02/test_01 são os mesmos CSVs). Colunas: timestamp, arb_id, dlc,
        payload, label, segment.
    data/processed/ctt/manifest.csv — set, subset, file, vehicle, md5, ...
    notebooks/output/ctt_manifest.json — contagens e validações

Veículo: `vehicle_readme` segue o README (train_01, test_01 e test_03 = veículo
conhecido; test_02 e test_04 = desconhecido). `vehicle` é atribuído pelo
conteúdo (Jaccard dos IDs benignos com os attack-free do train_01 de cada
veículo) e é o que vale: o README erra o set_01/test_04 (ver relatório).

Validações (falham com exceção): rótulo em {0,1}; IDs e payloads hexadecimais;
payload com nº par de dígitos e <= 8 bytes. Inversões de timestamp são
contadas (ts_inv_*) e corrigidas por ordenação estável.

Execução (da raiz): .venv/bin/python src/preprocessing/ctt_build.py
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from preprocessing.build_processed import GAP_THRESHOLD_S  # noqa: E402
from preprocessing.parsers import assign_segments  # noqa: E402

RAW = ROOT / "data" / "raw" / "ctt" / "v1" / "extracted" / "can-train-and-test"
OUT = ROOT / "data" / "processed" / "ctt"
REPORT = ROOT / "notebooks" / "output" / "ctt_manifest.json"

VEHICLES = {  # set: (conhecido, desconhecido) — README.md do conjunto
    "set_01": ("impala", "silverado"),
    "set_02": ("traverse", "subaru"),
    "set_03": ("silverado", "subaru"),
    "set_04": ("subaru", "traverse"),
}
KNOWN_SUBSETS = {"train_01", "test_01_known_vehicle_known_attack",
                 "test_03_known_vehicle_unknown_attack"}


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_ctt_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"timestamp": np.float64, "arbitration_id": str,
                                  "data_field": str, "attack": np.int64},
                     keep_default_na=False, engine="c")
    if list(df.columns) != ["timestamp", "arbitration_id", "data_field",
                            "attack"]:
        raise ValueError(f"{path}: colunas inesperadas {list(df.columns)}")
    if not df["attack"].isin([0, 1]).all():
        raise ValueError(f"{path}: rótulo fora de {{0,1}}")
    # ex.: set_03/train_01/fuzzing-3 tem um payload com tabulação no fim
    n_ws = 0
    for c in ("arbitration_id", "data_field"):
        st = df[c].str.strip()
        n_ws += int((st != df[c]).sum())
        df[c] = st
    if not df["arbitration_id"].str.fullmatch(r"[0-9A-Fa-f]{1,3}").all():
        raise ValueError(f"{path}: arbitration_id não hexadecimal/11 bits")
    if not df["data_field"].str.fullmatch(r"(?:[0-9A-Fa-f]{2}){0,8}").all():
        raise ValueError(f"{path}: data_field inválido")
    # Inversões de timestamp (µs) ocorrem junto a quadros injetados: o
    # quadro de ataque recebeu carimbo de outra fonte. Registradas e
    # corrigidas por ordenação estável (a ordem relativa dos demais é mantida).
    d = np.diff(df["timestamp"].to_numpy())
    inv = np.where(d < 0)[0]
    att = df["attack"].to_numpy()
    info = {
        "n": int(len(inv)),
        "max_s": float(-d[inv].min()) if len(inv) else 0.0,
        "n_involving_attack_frame": int(((att[inv] == 1) |
                                         (att[inv + 1] == 1)).sum()),
        "n_fields_with_whitespace": n_ws,
    }
    if len(inv):
        df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    pay = df["data_field"]
    out = pd.DataFrame({
        "timestamp": df["timestamp"],
        "arb_id": df["arbitration_id"].apply(int, base=16).astype(np.uint16),
        "dlc": (pay.str.len() // 2).astype(np.uint8),
        "payload": pay.str.upper(),
        "label": df["attack"].astype(np.int8),
    })
    out["segment"] = assign_segments(out["timestamp"], GAP_THRESHOLD_S)
    out.attrs["ts_inversions"] = info
    return out


def main() -> None:
    (OUT / "files").mkdir(parents=True, exist_ok=True)
    rows, done, benign_ids = [], {}, {}
    for csv in sorted(RAW.glob("set_0*/*/*.csv")):
        set_, subset, name = csv.parts[-3], csv.parts[-2], csv.stem
        known, unknown = VEHICLES[set_]
        vehicle = known if subset in KNOWN_SUBSETS else unknown
        digest = md5_file(csv)
        if digest not in done:
            df = parse_ctt_csv(csv)
            df.to_parquet(OUT / "files" / f"{digest}.parquet", index=False)
            ts = df["timestamp"].to_numpy()
            benign_ids[digest] = set(df.loc[df["label"] == 0, "arb_id"]
                                     .unique().tolist())
            done[digest] = {
                "n_frames": int(len(df)),
                "n_attack": int(df["label"].sum()),
                "n_ids": int(df["arb_id"].nunique()),
                "t0": float(ts[0]), "duration_s": float(ts[-1] - ts[0]),
                "n_segments": int(df["segment"].max() + 1),
                **{f"ts_inv_{k}": v for k, v in
                   df.attrs["ts_inversions"].items()},
            }
            print(f"{set_}/{subset}/{name}: {done[digest]}", flush=True)
        rows.append({"set": set_, "subset": subset, "file": name,
                     "vehicle_readme": vehicle, "md5": digest,
                     "csv_bytes": csv.stat().st_size, **done[digest]})
    man = pd.DataFrame(rows)
    # Veículo pelo conteúdo: Jaccard dos IDs benignos com os attack-free-* do
    # train_01 de cada conjunto (veículo conhecido). O README atribui ao
    # set_01/test_04 o Silverado, mas esses CSVs são idênticos aos do
    # set_02/test_01 (Traverse); a atribuição por conteúdo resolve isso.
    ref = {}
    for set_, (known, _) in VEHICLES.items():
        af = man[(man["set"] == set_) & (man["subset"] == "train_01")
                 & man["file"].str.startswith("attack-free")]
        ref[known] = set().union(*(benign_ids[d] for d in af["md5"]))
    fp = {}
    for d, ids in benign_ids.items():
        jac = {v: len(ids & r) / len(ids | r) for v, r in ref.items()}
        best = max(jac, key=jac.get)
        second = sorted(jac.values())[-2]
        fp[d] = {"vehicle": best, "jaccard_best": round(jac[best], 4),
                 "jaccard_second": round(second, 4)}
    man["vehicle"] = man["md5"].map(lambda d: fp[d]["vehicle"])
    man["jaccard_best"] = man["md5"].map(lambda d: fp[d]["jaccard_best"])
    man["jaccard_second"] = man["md5"].map(lambda d: fp[d]["jaccard_second"])
    mism = man[man["vehicle"] != man["vehicle_readme"]]
    man.to_csv(OUT / "manifest.csv", index=False)
    # mesmo md5 com veículos diferentes indicaria erro de interpretação
    veh_per_md5 = man.groupby("md5")["vehicle"].nunique()
    rpt = {
        "source": str(RAW.relative_to(ROOT)),
        "n_csv": int(len(man)), "n_distinct_csv": int(man["md5"].nunique()),
        "n_lines_total": int(man["n_frames"].sum() + len(man)),
        "ts_inversions_total": int(man.drop_duplicates("md5")["ts_inv_n"].sum()),
        "ts_inversions_involving_attack": int(man.drop_duplicates("md5")[
            "ts_inv_n_involving_attack_frame"].sum()),
        "ts_inversion_max_s": float(man["ts_inv_max_s"].max()),
        "fields_with_whitespace_stripped": int(man.drop_duplicates("md5")[
            "ts_inv_n_fields_with_whitespace"].sum()),
        "md5_with_conflicting_vehicle": veh_per_md5[veh_per_md5 > 1]
        .index.tolist(),
        "vehicle_readme_vs_content_mismatch": mism.groupby(
            ["set", "subset", "vehicle_readme", "vehicle"]).size()
        .rename("n").reset_index().to_dict(orient="records"),
        "fingerprint_min_jaccard_best": float(man["jaccard_best"].min()),
        "fingerprint_max_jaccard_second": float(man["jaccard_second"].max()),
        "per_vehicle": man.drop_duplicates("md5").groupby("vehicle").agg(
            n_files=("md5", "size"), n_frames=("n_frames", "sum"),
            n_attack=("n_attack", "sum"), hours=("duration_s",
                                                 lambda s: s.sum() / 3600))
        .round(3).to_dict(orient="index"),
    }
    with open(REPORT, "w") as f:
        json.dump(rpt, f, indent=1)
    print(json.dumps({k: v for k, v in rpt.items() if k != "per_vehicle"}))
    print(json.dumps(rpt["per_vehicle"], indent=1))


if __name__ == "__main__":
    main()
