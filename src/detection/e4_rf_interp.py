#!/usr/bin/env python3
"""Etapa 11 / E4 — O que o Random Forest usa e o que a supervisão acrescenta.

Pergunta: nos pares em que o RF acerta e o estatístico unilateral
(`stat4_uni`) erra, que feature decide? Três medidas, no ROAD (RF treinado
no ROAD, test split) e no can-train-and-test (RF deixa-um-veículo-fora, cada
veículo deixado de fora):

1. Importâncias globais: impureza (do próprio RF) e permutação (queda da
   AUC_other ao embaralhar uma coluna z entre os pares de teste; 5
   repetições).
2. Pares "só o RF pega": atacados com RF > θ_rf e stat4_uni ≤ θ_stat
   (q0,999 do benigno de calibração de cada um). Para eles: mediana de cada
   z, e o contrafactual de neutralizar uma feature por vez (z → 0, o valor
   do perfil) e ver que fração continua acima de θ_rf. A feature cuja
   neutralização derruba o alerta é a que decide.
3. Os mesmos contrafactuais nos pares benignos de calibração com o mesmo
   nível de desvio de frequência (|z_freq| ≤ 2,5e6, i.e., até 2,5 quadros),
   para mostrar que o RF não alerta só pela frequência.

Execução (da raiz): .venv/bin/python -I src/detection/e4_rf_interp.py
                    [--features w1s_abs]
Saída: notebooks/output/e4_rf_interp.json
"""

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore", category=RuntimeWarning)

from detection.baseline import MAD_FLOOR  # noqa: E402
from detection.evaluate import compute_auc, road_variant  # noqa: E402
from detection.ml import (  # noqa: E402
    FEAT, OUT_DIR, ROAD_ATTACK_TRAIN, ZCOLS, prepare_data, zmatrix)
from detection.reanalysis import STAT_DETS, Capture, stat_score  # noqa: E402

Q = 0.999
N_PERM = 5
SEED = 42
FREQ_BAND = 2.5e6   # |z_freq| até 2,5 quadros (piso do MAD = 1e-6)


def rf_proba(rf, x: np.ndarray) -> np.ndarray:
    return rf.predict_proba(x)[:, 1] if len(x) else np.array([])


def analyse(rf, pairs: pd.DataFrame, is_pos: np.ndarray, is_oth: np.ndarray,
            cal: pd.DataFrame, rng) -> dict:
    """pairs: linhas avaliáveis dos arquivos de ataque (conhecidas);
    cal: benigno de calibração (conhecidas)."""
    xs, xc = zmatrix(pairs), zmatrix(cal)
    s_rf, s_rf_cal = rf_proba(rf, xs), rf_proba(rf, xc)
    s_st = stat_score(pairs, *STAT_DETS["stat4_uni"])
    s_st_cal = stat_score(cal, *STAT_DETS["stat4_uni"])
    th_rf = float(np.quantile(s_rf_cal, Q))
    th_st = float(np.quantile(s_st_cal[np.isfinite(s_st_cal)], Q))
    out = {"theta_rf": th_rf, "theta_stat4_uni": th_st,
           "theta_stat4_uni_frames": th_st * MAD_FLOOR,
           "n_pos": int(is_pos.sum()), "n_other": int(is_oth.sum()),
           "impurity_importance": dict(zip(ZCOLS, map(
               float, rf.feature_importances_)))}

    # permutação: queda da AUC_other
    base = compute_auc(s_rf[is_pos], s_rf[is_oth])
    sub = is_pos | is_oth
    xsub, ysub = xs[sub], is_pos[sub]
    perm = {}
    for j, c in enumerate(ZCOLS):
        drops = []
        for _ in range(N_PERM):
            xp = xsub.copy()
            xp[:, j] = rng.permutation(xp[:, j])
            sp = rf_proba(rf, xp)
            drops.append(base - compute_auc(sp[ysub], sp[~ysub]))
        perm[c] = {"mean": float(np.mean(drops)), "max": float(np.max(drops))}
    out["auc_other"] = base
    out["permutation_auc_drop"] = perm

    # pares que só o RF pega
    rf_hit, st_hit = s_rf > th_rf, s_st > th_st
    only = is_pos & rf_hit & ~st_hit
    out["pos_counts"] = {
        "both": int((is_pos & rf_hit & st_hit).sum()),
        "rf_only": int(only.sum()),
        "stat_only": int((is_pos & ~rf_hit & st_hit).sum()),
        "neither": int((is_pos & ~rf_hit & ~st_hit).sum())}

    def profile(mask):
        return {c: (float(np.nanmedian(pairs[c].to_numpy()[mask]))
                    if mask.any() else None) for c in ZCOLS}

    def neutralize(x):
        r = {}
        for j, c in enumerate(ZCOLS):
            xn = x.copy()
            xn[:, j] = 0.0
            r[c] = float((rf_proba(rf, xn) > th_rf).mean()) if len(x) else None
        return r

    def neutralize_all_but(x):
        r = {}
        for j, c in enumerate(ZCOLS):
            xn = np.zeros_like(x)
            xn[:, j] = x[:, j]
            r[c] = float((rf_proba(rf, xn) > th_rf).mean()) if len(x) else None
        return r

    out["rf_only"] = {
        "median_z": profile(only),
        "freq_frames_hist": (pd.Series(np.round(
            pairs["z_freq_hz"].to_numpy()[only] * MAD_FLOOR))
            .value_counts().sort_index().astype(int)
            .rename(lambda k: str(int(k))).to_dict()),
        "still_alert_if_zeroed": neutralize(xs[only]),
        "alert_with_only_this_feature": neutralize_all_but(xs[only]),
    }
    if "variant" in pairs:
        out["rf_only"]["by_unit"] = (pairs.loc[only, "variant"]
                                     .value_counts().astype(int).to_dict())
    # benigno de calibração na mesma faixa de frequência
    zf = cal["z_freq_hz"].to_numpy()
    band = (zf > 0.5e6) & (zf <= FREQ_BAND)
    out["calibration_same_freq_band"] = {
        "n": int(band.sum()),
        "rf_alert_rate": float((s_rf_cal[band] > th_rf).mean())
        if band.any() else None,
        "median_z": {c: float(np.nanmedian(cal[c].to_numpy()[band]))
                     if band.any() else None for c in ZCOLS}}
    pos_band = is_pos & (pairs["z_freq_hz"].to_numpy() > 0.5e6) & (
        pairs["z_freq_hz"].to_numpy() <= FREQ_BAND)
    out["attacked_same_freq_band"] = {
        "n": int(pos_band.sum()),
        "rf_alert_rate": float((s_rf[pos_band] > th_rf).mean())
        if pos_band.any() else None,
        "median_z": profile(pos_band)}
    return out


def pair_table(caps: dict, names: list[str]) -> tuple:
    rows, pos, oth = [], [], []
    for cn in names:
        df, bus = caps[cn]
        c = Capture(cn, df, bus)
        d = df[c.keep].copy()
        known = ~d["unknown_id"].to_numpy()
        d["variant"] = cn
        rows.append(d[known])
        pos.append(c.pos[known])
        oth.append(c.oth[known])
    return (pd.concat(rows, ignore_index=True), np.concatenate(pos),
            np.concatenate(oth))


def known(df: pd.DataFrame) -> pd.DataFrame:
    return df[~df["unknown_id"] & ~df["label_unknown"]].reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="w1s_abs")
    ap.add_argument("--only", choices=["road", "ctt"])
    args = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    out = OUT_DIR / "e4_rf_interp.json"
    rpt = json.loads(out.read_text()) if out.exists() else {}
    rpt["params"] = {"q": Q, "n_perm": N_PERM, "seed": SEED,
                     "freq_band_frames": FREQ_BAND * MAD_FLOOR,
                     "road_features": args.features}

    if args.only in (None, "road"):
        from sklearn.ensemble import RandomForestClassifier
        d = prepare_data(FEAT / args.features)
        tr = known(pd.concat([d.road_train_ben] + [d.road_atk[n][0]
                                                   for n in ROAD_ATTACK_TRAIN],
                             ignore_index=True))
        rf = RandomForestClassifier(
            n_estimators=200, class_weight="balanced_subsample",
            random_state=SEED, n_jobs=-1).fit(zmatrix(tr),
                                              tr["label_attack"].to_numpy())
        pairs, pos, oth = pair_table(d.road_atk_test, list(d.road_atk_test))
        pairs["variant"] = pairs["variant"].map(
            lambda n: road_variant(n)[0] + ("_masquerade"
                                            if road_variant(n)[1] else ""))
        rpt["road"] = analyse(rf, pairs, pos, oth, known(d.road_ben_ind), rng)
        out.write_text(json.dumps(rpt, indent=1, ensure_ascii=False))
        print(f"road {time.time() - t0:.0f}s", flush=True)

    if args.only in (None, "ctt"):
        from detection import eval_ctt as E
        man = pd.read_csv(E.MAN)
        man["kind"] = man["file"].map(E.kind)
        vehicles = [v[0] for v in E.VEHICLES.values()]
        P = {v: E.VehicleProfile(v, man) for v in vehicles}

        def train_rows(v):
            tr = man[(man["set"] == E.KNOWN_SET[v])
                     & (man["subset"] == "train_01")
                     & (man["kind"] == "attack")]
            return pd.concat([P[v].scored(m)[0] for m in tr["md5"]]
                             + [P[v].prof_rows], ignore_index=True)

        TR = {v: train_rows(v) for v in vehicles}
        rpt["ctt_lovo"] = {}
        for h in vehicles:
            rf = E.fit_rf(pd.concat([TR[v] for v in vehicles if v != h],
                                    ignore_index=True))
            md5s = man[(man["vehicle"] == h) & (man["kind"] == "attack")][
                "md5"].unique()
            caps = {m: P[h].scored(m) for m in md5s}
            pairs, pos, oth = pair_table(caps, list(caps))
            pairs["variant"] = pairs["variant"].map(
                man.drop_duplicates("md5").set_index("md5")["file"]
                .map(E.attack_type))
            rpt["ctt_lovo"][h] = analyse(rf, pairs, pos, oth,
                                         known(P[h].cal), rng)
            out.write_text(json.dumps(rpt, indent=1, ensure_ascii=False))
            print(f"ctt {h} {time.time() - t0:.0f}s", flush=True)
    rpt["elapsed_s"] = time.time() - t0
    out.write_text(json.dumps(rpt, indent=1, ensure_ascii=False))
    print(f"Salvo em {out}")


if __name__ == "__main__":
    main()
