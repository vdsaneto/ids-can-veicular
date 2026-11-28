#!/usr/bin/env python3
"""Etapa 10 — Verificações de robustez pedidas pela auditoria do artigo.

Responde a quatro perguntas, todas na janela de 1 s e com os mesmos dados
(`prepare_data`) e métricas (`evaluate_attack_capture`) das Etapas 04 e 09:

A. Mecanismo da FP_other no detector estatístico do HCRL. Qual feature leva
   cada par benigno, em janela de ataque, acima de θ? E quanto a frequência
   dos IDs benignos se desvia da mediana do perfil, dentro e fora das janelas
   de ataque? O desvio-padrão do IAT não é feature do detector (D13), então a
   explicação precisa vir das features usadas.

B. Escala do espaço z. Como o MAD de `freq_hz` é nulo em todos os IDs (o piso
   MAD_FLOOR = 1e-6 se aplica), os escores chegam a ~1e6–1e7. Modelos que
   dependem de distância ou de intervalo de valores (SVM com RBF, Isolation
   Forest) podem ser afetados por essa escala; o Random Forest não, pois é
   invariante a transformações monotônicas por feature. Aqui se retreinam
   IF, OCSVM e SVC sobre z comprimido, sign(z)·log1p(|z|), e se compara com a
   versão original.

C. Validação agrupada por captura (3 rodadas) para o Random Forest: treino nas
   capturas de índice k (k = 1, 2, 3) de cada variante do ROAD, teste nas
   demais e no HCRL. Estima a variabilidade do resultado da validação
   cruzada entre veículos sem misturar janelas da mesma captura entre treino
   e teste (o que um k-fold aleatório faria).

D. Detectores não supervisionados no mesmo test split do ROAD usado pelos
   supervisionados, para comparações diretas.

Execução (da raiz): .venv/bin/python notebooks/10_revisao_robustez.py
Saída: notebooks/output/revisao_robustez_w1s.json
"""

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.svm import SVC, OneClassSVM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore", category=RuntimeWarning)

from detection.baseline import (  # noqa: E402
    SCORE_FEATURES, build_profile, score)
from detection.evaluate import (  # noqa: E402
    HCRL_PROFILE_FRACTION, ROAD_BENIGN_TEST_IND, ROAD_PROFILE_CAPTURES,
    attack_windows_index, evaluate_attack_capture, load)
from detection.ml import (  # noqa: E402
    FEAT, OUT_DIR, RANDOM_STATE, ZCOLS, aggregate_road, eval_attacks,
    model_scores, prepare_data, thetas_from_benign, zmatrix)
from detection.svm import (  # noqa: E402
    OCSVM_NU, OCSVM_TRAIN_N, svc_train_set)

W = FEAT / "w1s"
HCRL_STEMS = ["DoS_dataset", "Fuzzy_dataset", "gear_dataset", "RPM_dataset"]


def q999(det: dict) -> dict:
    t = det["at_theta"]["q0.999"]
    return {"recall": t["recall_attacked"],
            "fp_other": t["fp_other_in_attack_windows"],
            "auc": det["auc_blind"]}


def summarize(res_hcrl: dict, res_road: dict | None = None) -> dict:
    out = {"hcrl": {k: q999(v) for k, v in res_hcrl.items()}}
    if res_road is not None:
        out["road"] = {k: {"recall@q0.999": v["recall_mean@q0.999"],
                           "recall@q0.99": v["recall_mean@q0.99"],
                           "fp_other@q0.999": v["fp_other_mean@q0.999"],
                           "auc": v["auc_blind_mean"]}
                       for k, v in res_road.items()}
    return out


# ------------------------------------------------------------------ A
def part_a() -> dict:
    normal, _ = load(W, "hcrl/normal_run_data")
    cut = normal["win"].quantile(HCRL_PROFILE_FRACTION)
    prof = build_profile([normal[normal["win"] <= cut]])
    ben = score(normal[normal["win"] > cut], prof)
    th = float(ben.loc[np.isfinite(ben["score"]), "score"].quantile(0.999))
    zc = [f"z_{f}" for f in SCORE_FEATURES]
    out = {"theta_q0.999": th,
           "n_ids_mad_floor": {f: int((prof[f"{f}_mad"] <= 1e-6).sum())
                               for f in SCORE_FEATURES},
           "n_ids_profile": int(len(prof)), "attacks": {}}
    for stem in HCRL_STEMS:
        per_id, bus = load(W, f"hcrl/{stem}")
        s = score(per_id, prof)
        s = s[~s["label_unknown"] & ~s["unknown_id"]]
        in_atk = pd.MultiIndex.from_frame(s[["segment", "win"]]).isin(
            attack_windows_index(bus))
        ben_atk = s[in_atk & (s["label_attack"] == 0)]
        ben_out = s[~in_atk & (s["label_attack"] == 0)]
        alarm = ben_atk[ben_atk["score"] > th]
        z = np.abs(alarm[zc].to_numpy())
        z = np.where(np.isnan(z), -1.0, z)
        driver = pd.Series(np.array(SCORE_FEATURES)[z.argmax(axis=1)])
        surv = {}
        for i, f in enumerate(SCORE_FEATURES):
            rest = np.delete(z, i, axis=1).max(axis=1)
            surv[f] = float((rest > th).mean()) if len(rest) else None

        def dev(d):
            med = prof["freq_hz_med"].reindex(d["arb_id"]).to_numpy()
            return np.abs(d["freq_hz"].to_numpy() - med)
        da, do = dev(ben_atk), dev(ben_out)
        out["attacks"][stem] = {
            "n_benign_pairs_attack_windows": int(len(ben_atk)),
            "fp_other": float(len(alarm) / len(ben_atk)),
            "fpr_outside_attack_windows": float(
                (ben_out["score"] > th).mean()),
            "alarm_driver_share": driver.value_counts(normalize=True)
            .round(4).to_dict(),
            "alarm_rate_if_feature_removed": surv,
            "freq_abs_dev_median_attack": float(np.median(da)),
            "freq_abs_dev_median_outside": float(np.median(do)),
            "share_freq_dev_ge2_attack": float((da >= 2).mean()),
            "share_freq_dev_ge2_outside": float((do >= 2).mean()),
            "freq_ratio_mean_attack_over_profile": float(np.nanmean(
                ben_atk["freq_hz"].to_numpy()
                / prof["freq_hz_med"].reindex(ben_atk["arb_id"]).to_numpy())),
        }
    return out


# ------------------------------------------------------------------ B
def compress(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in ZCOLS:
        out[c] = np.sign(out[c]) * np.log1p(np.abs(out[c]))
    return out


def eval_model(model, d, kind: str, road_key: str, tf=lambda x: x) -> dict:
    ben_r = model_scores(model, tf(d.road_ben_ind), kind)
    ben_h = model_scores(model, tf(d.hcrl_ben_hold), kind)
    th_r, th_h = thetas_from_benign(ben_r), thetas_from_benign(ben_h)
    road_set = d.road_atk if road_key == "all" else d.road_atk_test
    res_r = aggregate_road(eval_attacks(
        {n: (model_scores(model, tf(sc), kind), bus)
         for n, (sc, bus) in road_set.items()}, th_r))
    res_h = eval_attacks(
        {n: (model_scores(model, tf(sc), kind), bus)
         for n, (sc, bus) in d.hcrl_atk_test.items()}, th_h)
    return summarize(res_h, res_r)


def part_b(d) -> dict:
    out = {}
    for tag, tf in [("z_original", lambda x: x), ("z_log", compress)]:
        t0 = time.time()
        r = {}
        tr_ben = tf(d.road_train_ben)
        known = tr_ben[~tr_ben["unknown_id"]]
        ifo = IsolationForest(n_estimators=200, random_state=RANDOM_STATE,
                              n_jobs=-1).fit(zmatrix(known))
        r["iforest_road"] = eval_model(ifo, d, "iforest", "test", tf)
        sub = known[~known["label_unknown"]].sample(
            n=min(OCSVM_TRAIN_N, len(known)), random_state=RANDOM_STATE)
        oc = OneClassSVM(kernel="rbf", gamma="scale", nu=OCSVM_NU).fit(
            zmatrix(sub))
        r["ocsvm_road"] = eval_model(oc, d, "ocsvm", "test", tf)
        from detection.ml import ROAD_ATTACK_TRAIN
        rows = pd.concat([d.road_train_ben]
                         + [d.road_atk[n][0] for n in ROAD_ATTACK_TRAIN],
                         ignore_index=True)
        st = tf(svc_train_set(rows))
        for C in (1.0, 10.0):
            svc = SVC(kernel="rbf", gamma="scale", C=C,
                      class_weight="balanced", random_state=RANDOM_STATE)
            svc.fit(zmatrix(st), st["label_attack"].to_numpy())
            r[f"svc_road_C{C:g}"] = eval_model(svc, d, "svc", "test", tf)
        r["time_s"] = time.time() - t0
        out[tag] = r
    return out


# ------------------------------------------------------------------ C
def fit_rf(rows: pd.DataFrame) -> RandomForestClassifier:
    x = rows[~rows["unknown_id"] & ~rows["label_unknown"]]
    rf = RandomForestClassifier(n_estimators=200,
                                class_weight="balanced_subsample",
                                random_state=RANDOM_STATE, n_jobs=-1)
    return rf.fit(zmatrix(x), x["label_attack"].to_numpy())


def part_c(d) -> dict:
    out = {}
    for k in (1, 2, 3):
        train_names = [n for n in d.road_atk
                       if n.endswith(f"_{k}") or n.endswith(f"_{k}_masquerade")]
        test = {n: v for n, v in d.road_atk.items() if n not in train_names}
        rows = pd.concat([d.road_train_ben]
                         + [d.road_atk[n][0] for n in train_names],
                         ignore_index=True)
        x = rows[~rows["unknown_id"] & ~rows["label_unknown"]]
        rf = fit_rf(rows)
        ben_r = model_scores(rf, d.road_ben_ind, "rf")
        ben_h = model_scores(rf, d.hcrl_ben_hold, "rf")
        th_r, th_h = thetas_from_benign(ben_r), thetas_from_benign(ben_h)
        res_r = aggregate_road(eval_attacks(
            {n: (model_scores(rf, sc, "rf"), bus)
             for n, (sc, bus) in test.items()}, th_r))
        res_h = eval_attacks(
            {n: (model_scores(rf, sc, "rf"), bus)
             for n, (sc, bus) in d.hcrl_atk_test.items()}, th_h)
        out[f"train_index_{k}"] = dict(
            summarize(res_h, res_r), train_captures=sorted(train_names),
            n_pos_fitted=int((x["label_attack"] == 1).sum()))
    return out


# ------------------------------------------------------------------ D
def part_d(d) -> dict:
    prof = build_profile([load(W, f"road/ambient/{c}")[0]
                          for c in ROAD_PROFILE_CAPTURES])
    ben = pd.concat([score(load(W, f"road/ambient/{c}")[0], prof)
                     for c in ROAD_BENIGN_TEST_IND], ignore_index=True)
    fin = ben.loc[np.isfinite(ben["score"]), "score"]
    th = {f"q{q}": float(fin.quantile(q)) for q in (0.99, 0.999)}
    res = {}
    for n, (_, bus) in d.road_atk_test.items():
        per_id, _ = load(W, f"road/attacks/{n}")
        res[n] = evaluate_attack_capture(score(per_id, prof), bus, th)
    agg = aggregate_road(res)
    return {"baseline4_road_testsplit": {
        k: {"recall@q0.999": v["recall_mean@q0.999"],
            "fp_other@q0.999": v["fp_other_mean@q0.999"],
            "auc": v["auc_blind_mean"], "n_captures": v["n_captures"]}
        for k, v in agg.items()}}


def main() -> None:
    t0 = time.time()
    rpt = {"window_s": 1.0, "random_state": RANDOM_STATE}
    rpt["A_mecanismo_fp_other_hcrl"] = part_a()
    print("A ok", round(time.time() - t0), "s", flush=True)
    d = prepare_data(W)
    rpt["D_nao_supervisionados_test_split"] = part_d(d)
    print("D ok", round(time.time() - t0), "s", flush=True)
    rpt["C_rf_validacao_agrupada"] = part_c(d)
    print("C ok", round(time.time() - t0), "s", flush=True)
    rpt["B_escala_z"] = part_b(d)
    print("B ok", round(time.time() - t0), "s", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "revisao_robustez_w1s.json"
    with open(out, "w") as f:
        json.dump(rpt, f, indent=2, ensure_ascii=False, default=float)
    print(f"Salvo em {out}")


if __name__ == "__main__":
    main()
