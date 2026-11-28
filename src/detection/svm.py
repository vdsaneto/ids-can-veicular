#!/usr/bin/env python3
"""Etapa 09 — SVM no mesmo protocolo da Etapa 04 (pedido do orientador).

Acrescenta à comparação de detectores as duas variantes de SVM, sobre o mesmo
vetor z por ID (6 features), os mesmos splits, a mesma calibração de limiar por
quantil do benigno e as mesmas métricas (recall, FP_other, AUC cega):

- ocsvm — One-Class SVM (kernel RBF) treinado APENAS em tráfego benigno: mesmo
  regime de informação do baseline e do Isolation Forest. Score =
  -decision_function (quanto mais fora da fronteira do normal, maior).
- svc   — SVM supervisionado (kernel RBF, class_weight="balanced"), par
  direto do Random Forest. Score = decision_function (distância assinada à
  fronteira de decisão; não usa probability=True, que exigiria validação
  cruzada interna e não altera o ordenamento).

Pergunta que o experimento responde: a redução da FP_other na validação
cruzada ROAD→HCRL (Etapa 04) é mérito do Random Forest ou da representação no
espaço z? Se o SVC também a reduzir, o ganho é da representação.

Subamostragem (decisão D33): o custo de treino do SVM com kernel cresce de
forma aproximadamente quadrática com o número de exemplos, inviável para as
~594 mil linhas do treino do ROAD. Por isso:
- ocsvm: OCSVM_TRAIN_N linhas benignas sorteadas do conjunto de treino;
- svc:   TODOS os positivos + SVC_NEG_N negativos sorteados.
A avaliação usa os conjuntos de teste completos, sem subamostragem.

Semente fixa RANDOM_STATE = 42 (sorteios e estimadores).

Execução: .venv/bin/python src/detection/svm.py [--window 1.0]
Saída:   notebooks/output/svm_eval_w{W}s.json
"""

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.svm import SVC, OneClassSVM

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from detection.evaluate import benign_fpr  # noqa: E402
from detection.ml import (  # noqa: E402
    FEAT, OUT_DIR, RANDOM_STATE, ROAD_ATTACK_TRAIN, aggregate_road,
    eval_attacks, model_scores, prepare_data, thetas_from_benign, zmatrix)

OCSVM_TRAIN_N = 20_000
OCSVM_NU = 0.01
SVC_NEG_N = 50_000


def fit_ocsvm(benign: pd.DataFrame) -> OneClassSVM:
    d = benign[~benign["unknown_id"] & ~benign["label_unknown"]]
    d = d.sample(n=min(OCSVM_TRAIN_N, len(d)), random_state=RANDOM_STATE)
    return OneClassSVM(kernel="rbf", gamma="scale", nu=OCSVM_NU).fit(
        zmatrix(d))


def svc_train_set(train_rows: pd.DataFrame,
                  seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Todos os positivos + SVC_NEG_N negativos sorteados (D33)."""
    d = train_rows[~train_rows["unknown_id"] & ~train_rows["label_unknown"]]
    pos = d[d["label_attack"] == 1]
    neg = d[d["label_attack"] == 0]
    neg = neg.sample(n=min(SVC_NEG_N, len(neg)), random_state=seed)
    return pd.concat([pos, neg], ignore_index=True)


def fit_svc(train_rows: pd.DataFrame, C: float = 1.0, gamma="scale",
            seed: int = RANDOM_STATE) -> tuple:
    d = svc_train_set(train_rows, seed)
    svc = SVC(kernel="rbf", gamma=gamma, C=C, class_weight="balanced",
              random_state=seed)
    svc.fit(zmatrix(d), d["label_attack"].to_numpy())
    n_pos = int((d["label_attack"] == 1).sum())
    return svc, {"n_pos": n_pos, "n_neg": int(len(d) - n_pos),
                 "n_support_vectors": int(svc.support_vectors_.shape[0])}


def eval_supervised(model, d: SimpleNamespace, kind: str) -> dict:
    """Mesma avaliação do RF na Etapa 04: limiar pelo benigno de teste de cada
    dataset; ROAD no test split; HCRL nos 50 % finais (validação cruzada quando
    o modelo foi treinado no ROAD)."""
    ben_r = model_scores(model, d.road_ben_ind, kind)
    ben_h = model_scores(model, d.hcrl_ben_hold, kind)
    th_r, th_h = thetas_from_benign(ben_r), thetas_from_benign(ben_h)
    return {
        "road_theta": th_r, "hcrl_theta": th_h,
        "road_benign_ind": benign_fpr(ben_r, th_r),
        "road_by_variant_TESTSPLIT": aggregate_road(eval_attacks(
            {n: (model_scores(model, sc, kind), bus)
             for n, (sc, bus) in d.road_atk_test.items()}, th_r)),
        "hcrl_attacks_TESTSPLIT": eval_attacks(
            {n: (model_scores(model, sc, kind), bus)
             for n, (sc, bus) in d.hcrl_atk_test.items()}, th_h),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=float, default=1.0)
    args = ap.parse_args()
    wdir = FEAT / f"w{args.window:g}s"
    rpt: dict = {"window_s": args.window, "random_state": RANDOM_STATE,
                 "ocsvm_train_n": OCSVM_TRAIN_N, "ocsvm_nu": OCSVM_NU,
                 "svc_neg_n": SVC_NEG_N, "detectors": {}, "train_stats": {},
                 "timing_s": {}}
    d = prepare_data(wdir)

    # ---------- One-Class SVM ----------
    for tag, ben, native in [("ocsvm_road", d.road_train_ben, "road"),
                             ("ocsvm_hcrl", d.hcrl_ben_train, "hcrl")]:
        t0 = time.time()
        model = fit_ocsvm(ben)
        rpt["timing_s"][f"{tag}_fit"] = time.time() - t0
        rpt["train_stats"][tag] = {
            "n_train": min(OCSVM_TRAIN_N, len(ben)),
            "n_support_vectors": int(model.support_vectors_.shape[0])}
        t0 = time.time()
        ben_r = model_scores(model, d.road_ben_ind, "ocsvm")
        ben_h = model_scores(model, d.hcrl_ben_hold, "ocsvm")
        th_r, th_h = thetas_from_benign(ben_r), thetas_from_benign(ben_h)
        rpt["detectors"][tag] = {
            "trained_on": native,
            "road_theta": th_r, "hcrl_theta": th_h,
            "road_benign_ind": benign_fpr(ben_r, th_r),
            "road_benign_ood": benign_fpr(
                model_scores(model, d.road_ben_ood, "ocsvm"), th_r),
            "road_by_variant": aggregate_road(eval_attacks(
                {n: (model_scores(model, sc, "ocsvm"), bus)
                 for n, (sc, bus) in d.road_atk.items()}, th_r)),
            "hcrl_attacks": eval_attacks(
                {n: (model_scores(model, sc, "ocsvm"), bus)
                 for n, (sc, bus) in d.hcrl_atk_test.items()}, th_h),
        }
        rpt["timing_s"][f"{tag}_eval"] = time.time() - t0
        print(f"{tag}: fit {rpt['timing_s'][f'{tag}_fit']:.0f}s, "
              f"eval {rpt['timing_s'][f'{tag}_eval']:.0f}s", flush=True)

    # ---------- SVM supervisionado ----------
    svc_road_train = pd.concat(
        [d.road_train_ben] + [d.road_atk[n][0] for n in ROAD_ATTACK_TRAIN],
        ignore_index=True)
    svc_hcrl_train = pd.concat([d.hcrl_ben_train] + d.hcrl_tr_rows,
                               ignore_index=True)
    for tag, train_rows in [("svc_road", svc_road_train),
                            ("svc_hcrl", svc_hcrl_train)]:
        t0 = time.time()
        model, stats = fit_svc(train_rows)
        rpt["timing_s"][f"{tag}_fit"] = time.time() - t0
        rpt["train_stats"][tag] = stats
        t0 = time.time()
        rpt["detectors"][tag] = eval_supervised(model, d, "svc")
        rpt["timing_s"][f"{tag}_eval"] = time.time() - t0
        print(f"{tag}: fit {rpt['timing_s'][f'{tag}_fit']:.0f}s, "
              f"eval {rpt['timing_s'][f'{tag}_eval']:.0f}s", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"svm_eval_w{args.window:g}s.json"
    with open(out, "w") as f:
        json.dump(rpt, f, indent=2, ensure_ascii=False)
    print(f"Avaliação salva em {out}")

    for tag, det in rpt["detectors"].items():
        key = ("road_by_variant" if "road_by_variant" in det
               else "road_by_variant_TESTSPLIT")
        print(f"\n== {tag} — ROAD (recall@q0.999 / FP_other / AUC) ==")
        for k, v in sorted(det[key].items()):
            print(f"  {k}: {v.get('recall_mean@q0.999')} / "
                  f"{v.get('fp_other_mean@q0.999')} / "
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
