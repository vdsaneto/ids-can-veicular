#!/usr/bin/env python3
"""Etapa 04 — Detectores comparados no espaço z por ID (P7) com features de
dinâmica de payload (P9).

Detectores avaliados (todos cegos quanto ao ID atacado; regra de ID
desconhecido = alerta, idêntica à Etapa 03):

- baseline4  — Etapa 03 (referência): max |z| sobre 4 features.
- baseline6  — mesmo detector com as 6 features (inclui mean_ham_bits e
  frac_changing_bytes) → isola o ganho de FEATURE.
- iforest    — Isolation Forest (Liu et al., 2008) treinado APENAS em tráfego
  benigno, sobre o vetor z (6 features, NaN→0) → isola o ganho de MODELO
  não supervisionado. O espaço z (desvios robustos por ID) resolve a
  incomparabilidade de escala entre IDs e entre veículos (P7): um modelo
  treinado no ROAD pode pontuar janelas do HCRL, pois ambas viram "desvios
  do normal do próprio ID". Transferência de modelo entre datasets é
  avaliada explicitamente (road→hcrl e hcrl→road).
- rf         — Random Forest supervisionado (Breiman, 2001) sobre o mesmo
  vetor z, treinado com rótulos de um dataset e testado (a) em capturas
  não vistas do mesmo dataset e (b) no outro dataset inteiro (validação
  cruzada ROAD↔HCRL da seção 4 do CONTEXTO_PROJETO.md, no espírito do
  can-train-and-test: veículo desconhecido e/ou ataque desconhecido).

Splits supervisionados (decisão D20):
- ROAD: treino = capturas *_1 (fabricação e masquerade) + fuzzing_1 +
  ambiente de perfil; teste = capturas *_2/*_3, fuzzing_2/3 e TODA a
  variante max_engine_coolant_temp (tipo de ataque ausente do treino).
- HCRL: treino = primeiros 50 % das janelas de cada arquivo de ataque +
  70 % iniciais do normal; teste = 50 % restantes + holdout do normal.

Rótulos de janela usados APENAS como alvo do supervisionado e na avaliação.
NaN de z (feature indisponível na janela) → 0 ("sem evidência") para os
modelos; o baseline segue ignorando NaN via nanmax. Linhas de ID
desconhecido não passam pelos modelos: score = +inf pela regra D14.

Semente fixa RANDOM_STATE = 42 em todos os estimadores (reprodutibilidade).

Execução: .venv/bin/python src/detection/ml.py [--window 1.0]
Saída:   notebooks/output/ml_eval_w{W}s.json
"""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from detection.baseline import (  # noqa: E402
    EXTENDED_FEATURES, SCORE_FEATURES, build_profile, score)
from detection.evaluate import (  # noqa: E402
    HCRL_PROFILE_FRACTION, ROAD_BENIGN_TEST_IND, ROAD_BENIGN_TEST_OOD,
    ROAD_PROFILE_CAPTURES, THETA_QUANTILES, benign_fpr,
    evaluate_attack_capture, load, road_variant)

FEAT = ROOT / "data" / "processed" / "features"
OUT_DIR = ROOT / "notebooks" / "output"

RANDOM_STATE = 42
ROAD_ATTACK_TRAIN = [
    "correlated_signal_attack_1", "correlated_signal_attack_1_masquerade",
    "fuzzing_attack_1",
    "max_speedometer_attack_1", "max_speedometer_attack_1_masquerade",
    "reverse_light_off_attack_1", "reverse_light_off_attack_1_masquerade",
    "reverse_light_on_attack_1", "reverse_light_on_attack_1_masquerade",
]
HCRL_ATTACK_TRAIN_FRACTION = 0.5
ZCOLS = [f"z_{f}" for f in EXTENDED_FEATURES]


def zmatrix(scored: pd.DataFrame) -> np.ndarray:
    return scored[ZCOLS].fillna(0.0).to_numpy()


def model_scores(model, scored: pd.DataFrame, kind: str) -> pd.DataFrame:
    """Anexa coluna score do modelo, preservando a regra de ID desconhecido."""
    out = scored.copy()
    known = ~out["unknown_id"].to_numpy()
    s = np.full(len(out), np.inf)
    if known.any():
        x = zmatrix(out[known])
        if kind == "iforest":
            s[known] = -model.score_samples(x)
        elif kind == "ocsvm":
            s[known] = -model.decision_function(x)
        elif kind == "svc":
            s[known] = model.decision_function(x)
        else:
            s[known] = model.predict_proba(x)[:, 1]
    out["score"] = s
    return out


def thetas_from_benign(scored_benign: pd.DataFrame, prefix: str = "") -> dict:
    d = scored_benign[~scored_benign["label_unknown"]]
    finite = d.loc[np.isfinite(d["score"]), "score"]
    return {f"{prefix}q{q}": float(finite.quantile(q))
            for q in THETA_QUANTILES}


def eval_attacks(captures: dict, thetas: dict) -> dict:
    return {name: evaluate_attack_capture(sc, bus, thetas)
            for name, (sc, bus) in captures.items()}


def aggregate_road(res: dict) -> dict:
    agg: dict = {}
    for name, m in res.items():
        var, is_masq = road_variant(name)
        key = f"{var}{'_masquerade' if is_masq else ''}"
        agg.setdefault(key, []).append(m)
    out = {}
    for key, ms in agg.items():
        e = {"n_captures": len(ms),
             "auc_blind_mean": float(np.nanmean([m["auc_blind"] for m in ms]))}
        for th in next(iter(ms))["at_theta"]:
            rec = [m["at_theta"][th]["recall_attacked"] for m in ms
                   if m["at_theta"][th]["recall_attacked"] is not None]
            fpo = [m["at_theta"][th]["fp_other_in_attack_windows"] for m in ms
                   if m["at_theta"][th]["fp_other_in_attack_windows"] is not None]
            e[f"recall_mean@{th}"] = float(np.mean(rec)) if rec else None
            e[f"fp_other_mean@{th}"] = float(np.mean(fpo)) if fpo else None
        out[key] = e
    return out


def split_hcrl_windows(per_id: pd.DataFrame, bus: pd.DataFrame,
                       frac: float) -> tuple:
    """Divide as janelas de uma captura HCRL em treino (primeiras `frac`,
    em ordem temporal) e teste (restantes)."""
    order = bus.sort_values(["segment", "win"])[["segment", "win"]]
    n_train = int(len(order) * frac)
    train_idx = pd.MultiIndex.from_frame(order.iloc[:n_train])
    key_rows = pd.MultiIndex.from_frame(per_id[["segment", "win"]])
    key_bus = pd.MultiIndex.from_frame(bus[["segment", "win"]])
    in_train_rows = key_rows.isin(train_idx)
    in_train_bus = key_bus.isin(train_idx)
    return (per_id[in_train_rows], per_id[~in_train_rows],
            bus[in_train_bus], bus[~in_train_bus])


def prepare_data(wdir: Path) -> SimpleNamespace:
    """Perfis (6 features), dados scoreados em z e splits de treino/teste.

    Compartilhado com src/detection/svm.py (Etapa 09), para que os modelos
    comparados vejam exatamente os mesmos dados.
    """
    # ---------- perfis (6 features) e dados scoreados em z ----------
    prof_road = build_profile(
        [load(wdir, f"road/ambient/{c}")[0] for c in ROAD_PROFILE_CAPTURES],
        EXTENDED_FEATURES)
    normal, normal_bus = load(wdir, "hcrl/normal_run_data")
    cut = normal["win"].quantile(HCRL_PROFILE_FRACTION)
    prof_hcrl = build_profile([normal[normal["win"] <= cut]],
                              EXTENDED_FEATURES)

    def sc_road(df):
        return score(df, prof_road, EXTENDED_FEATURES)

    def sc_hcrl(df):
        return score(df, prof_hcrl, EXTENDED_FEATURES)

    road_train_ben = pd.concat(
        [sc_road(load(wdir, f"road/ambient/{c}")[0])
         for c in ROAD_PROFILE_CAPTURES], ignore_index=True)
    road_ben_ind = pd.concat(
        [sc_road(load(wdir, f"road/ambient/{c}")[0])
         for c in ROAD_BENIGN_TEST_IND], ignore_index=True)
    road_ben_ood = pd.concat(
        [sc_road(load(wdir, f"road/ambient/{c}")[0])
         for c in ROAD_BENIGN_TEST_OOD], ignore_index=True)
    hcrl_ben_train = sc_hcrl(normal[normal["win"] <= cut])
    hcrl_ben_hold = sc_hcrl(normal[normal["win"] > cut])

    road_atk: dict = {}
    for p in sorted((wdir / "road" / "attacks").glob("*.parquet")):
        if p.stem.endswith("__bus"):
            continue
        per_id, bus = load(wdir, f"road/attacks/{p.stem}")
        if per_id["label_unknown"].any():  # accelerator fora do escopo (P2)
            continue
        road_atk[p.stem] = (sc_road(per_id), bus)

    hcrl_tr_rows, hcrl_atk_test = [], {}
    for stem in ["DoS_dataset", "Fuzzy_dataset", "gear_dataset", "RPM_dataset"]:
        per_id, bus = load(wdir, f"hcrl/{stem}")
        tr, te, _, bus_te = split_hcrl_windows(
            per_id, bus, HCRL_ATTACK_TRAIN_FRACTION)
        hcrl_tr_rows.append(sc_hcrl(tr))
        hcrl_atk_test[stem] = (sc_hcrl(te), bus_te)

    road_test_names = [n for n in road_atk if n not in ROAD_ATTACK_TRAIN]
    road_atk_test = {n: road_atk[n] for n in road_test_names}

    return SimpleNamespace(
        normal=normal, cut=cut, road_train_ben=road_train_ben,
        road_ben_ind=road_ben_ind, road_ben_ood=road_ben_ood,
        hcrl_ben_train=hcrl_ben_train, hcrl_ben_hold=hcrl_ben_hold,
        road_atk=road_atk, road_atk_test=road_atk_test,
        hcrl_tr_rows=hcrl_tr_rows, hcrl_atk_test=hcrl_atk_test)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=float, default=1.0)
    args = ap.parse_args()
    wdir = FEAT / f"w{args.window:g}s"
    rpt: dict = {"window_s": args.window, "random_state": RANDOM_STATE,
                 "detectors": {}}

    d = prepare_data(wdir)
    normal, cut = d.normal, d.cut
    road_train_ben, road_ben_ind = d.road_train_ben, d.road_ben_ind
    road_ben_ood = d.road_ben_ood
    hcrl_ben_train, hcrl_ben_hold = d.hcrl_ben_train, d.hcrl_ben_hold
    road_atk, road_atk_test = d.road_atk, d.road_atk_test
    hcrl_tr_rows, hcrl_atk_test = d.hcrl_tr_rows, d.hcrl_atk_test

    # ---------- baseline4 / baseline6 ----------
    for tag, feats in [("baseline4", SCORE_FEATURES),
                       ("baseline6", EXTENDED_FEATURES)]:
        p_r = build_profile(
            [load(wdir, f"road/ambient/{c}")[0] for c in ROAD_PROFILE_CAPTURES],
            feats)
        p_h = build_profile([normal[normal["win"] <= cut]], feats)
        ben_r = pd.concat(
            [score(load(wdir, f"road/ambient/{c}")[0], p_r, feats)
             for c in ROAD_BENIGN_TEST_IND], ignore_index=True)
        ben_h = score(normal[normal["win"] > cut], p_h, feats)
        th_r = thetas_from_benign(ben_r)
        th_h = thetas_from_benign(ben_h)
        res_r = eval_attacks(
            {n: (score(v[0], p_r, feats), v[1]) for n, v in road_atk.items()},
            th_r)
        res_h = eval_attacks(
            {n: (score(v[0], p_h, feats), v[1])
             for n, v in hcrl_atk_test.items()}, th_h)
        rpt["detectors"][tag] = {
            "road_theta": th_r, "hcrl_theta": th_h,
            "road_benign_ind": benign_fpr(score(pd.concat(
                [load(wdir, f"road/ambient/{c}")[0]
                 for c in ROAD_BENIGN_TEST_IND], ignore_index=True),
                p_r, feats), th_r),
            "road_by_variant": aggregate_road(res_r),
            "hcrl_attacks": res_h,
        }

    # ---------- Isolation Forest ----------
    if_road = IsolationForest(n_estimators=200, random_state=RANDOM_STATE,
                              n_jobs=-1).fit(zmatrix(road_train_ben))
    if_hcrl = IsolationForest(n_estimators=200, random_state=RANDOM_STATE,
                              n_jobs=-1).fit(zmatrix(hcrl_ben_train))
    for tag, model, native in [("iforest_road", if_road, "road"),
                               ("iforest_hcrl", if_hcrl, "hcrl")]:
        ben_r = model_scores(model, road_ben_ind, "iforest")
        ben_h = model_scores(model, hcrl_ben_hold, "iforest")
        th_r, th_h = thetas_from_benign(ben_r), thetas_from_benign(ben_h)
        rpt["detectors"][tag] = {
            "trained_on": native,
            "road_theta": th_r, "hcrl_theta": th_h,
            "road_benign_ind": benign_fpr(ben_r, th_r),
            "road_benign_ood": benign_fpr(
                model_scores(model, road_ben_ood, "iforest"), th_r),
            "road_by_variant": aggregate_road(eval_attacks(
                {n: (model_scores(model, sc, "iforest"), bus)
                 for n, (sc, bus) in road_atk.items()}, th_r)),
            "hcrl_attacks": eval_attacks(
                {n: (model_scores(model, sc, "iforest"), bus)
                 for n, (sc, bus) in hcrl_atk_test.items()}, th_h),
        }

    # ---------- Random Forest supervisionado ----------
    def fit_rf(train_rows: pd.DataFrame) -> RandomForestClassifier:
        d = train_rows[~train_rows["unknown_id"]
                       & ~train_rows["label_unknown"]]
        x, y = zmatrix(d), d["label_attack"].to_numpy()
        rf = RandomForestClassifier(
            n_estimators=200, class_weight="balanced_subsample",
            random_state=RANDOM_STATE, n_jobs=-1)
        rf.fit(x, y)
        return rf

    rf_road_train = pd.concat(
        [road_train_ben] + [road_atk[n][0] for n in ROAD_ATTACK_TRAIN],
        ignore_index=True)
    rf_hcrl_train = pd.concat([hcrl_ben_train] + hcrl_tr_rows,
                              ignore_index=True)
    rf_road = fit_rf(rf_road_train)
    rf_hcrl = fit_rf(rf_hcrl_train)
    def train_stats(train_rows: pd.DataFrame) -> dict:
        # n_rows/n_pos são a contagem PRÉ-filtro (o concat bruto); o `fit` roda
        # sobre as linhas de identificador conhecido, cuja contagem é a que
        # descreve o modelo de fato treinado — é essa que a monografia reporta.
        fitted = train_rows[~train_rows["unknown_id"]
                            & ~train_rows["label_unknown"]]
        return {
            "n_rows": int(len(train_rows)),
            "n_pos": int((train_rows["label_attack"] == 1).sum()),
            "n_rows_fitted": int(len(fitted)),
            "n_pos_fitted": int((fitted["label_attack"] == 1).sum()),
        }

    rpt["rf_train_stats"] = {
        "road": train_stats(rf_road_train),
        "hcrl": train_stats(rf_hcrl_train),
    }
    for tag, model in [("rf_road", rf_road), ("rf_hcrl", rf_hcrl)]:
        ben_r = model_scores(model, road_ben_ind, "rf")
        ben_h = model_scores(model, hcrl_ben_hold, "rf")
        th_r, th_h = thetas_from_benign(ben_r), thetas_from_benign(ben_h)
        rpt["detectors"][tag] = {
            "road_theta": th_r, "hcrl_theta": th_h,
            "road_benign_ind": benign_fpr(ben_r, th_r),
            "road_by_variant_TESTSPLIT": aggregate_road(eval_attacks(
                {n: (model_scores(model, sc, "rf"), bus)
                 for n, (sc, bus) in road_atk_test.items()}, th_r)),
            "hcrl_attacks_TESTSPLIT": eval_attacks(
                {n: (model_scores(model, sc, "rf"), bus)
                 for n, (sc, bus) in hcrl_atk_test.items()}, th_h),
        }
    rpt["rf_feature_importances"] = {
        "road": dict(zip(ZCOLS, map(float, rf_road.feature_importances_))),
        "hcrl": dict(zip(ZCOLS, map(float, rf_hcrl.feature_importances_))),
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"ml_eval_w{args.window:g}s.json"
    with open(out, "w") as f:
        json.dump(rpt, f, indent=2, ensure_ascii=False)
    print(f"Avaliação salva em {out}")

    for tag, det in rpt["detectors"].items():
        key = ("road_by_variant" if "road_by_variant" in det
               else "road_by_variant_TESTSPLIT")
        masq = {k: v for k, v in det[key].items() if k.endswith("_masquerade")}
        print(f"\n== {tag} — ROAD masquerade (recall@q0.999 / AUC) ==")
        for k, v in sorted(masq.items()):
            print(f"  {k}: {v.get('recall_mean@q0.999')} / "
                  f"{v['auc_blind_mean']:.3f}")
        hk = "hcrl_attacks" if "hcrl_attacks" in det else "hcrl_attacks_TESTSPLIT"
        print(f"== {tag} — HCRL (recall@q0.999 / FP_other) ==")
        for k, v in det[hk].items():
            t = v["at_theta"]["q0.999"]
            fo = t["fp_other_in_attack_windows"]
            print(f"  {k}: {t['recall_attacked']:.3f} / "
                  f"{fo if fo is None else round(fo, 3)}")


if __name__ == "__main__":
    main()
