#!/usr/bin/env python3
"""Etapa 09b — Robustez do SVC: ajuste de hiperparâmetros e sementes.

A Etapa 09 (src/detection/svm.py) usou o SVC com hiperparâmetros padrão
(C = 1, gamma = "scale"), e o SVC não reproduziu o ganho do Random Forest na
validação cruzada ROAD→HCRL. Esta etapa testa se a conclusão sobrevive a:

1. Ajuste de C e gamma (grade 3×3), escolhido SÓ com dados de treino do ROAD:
   o conjunto de treino do SVC (D33) é dividido em 70 % / 30 %, estratificado
   pelo rótulo; cada configuração treina nos 70 % e é avaliada nos 30 % pelo
   critério operacional do trabalho — recall das linhas atacadas ao limiar
   q0,999 das linhas benignas da própria validação (desempate: AUC). Nem o
   test split do ROAD nem o HCRL entram na escolha (decisão D36).
2. Variância da subamostra de negativos: a configuração escolhida é retreinada
   no conjunto completo com três sementes e avaliada no protocolo da Etapa 04.

Ressalva: a divisão de validação é por linha, não por captura; linhas da mesma
captura podem cair nos dois lados. Serve para escolher hiperparâmetros, não
para reportar desempenho — o desempenho reportado vem do test split e do HCRL.

Execução: .venv/bin/python src/detection/svm_tuning.py [--window 1.0]
Saída:   notebooks/output/svm_tuning_w{W}s.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from detection.evaluate import compute_auc  # noqa: E402
from detection.ml import (  # noqa: E402
    FEAT, OUT_DIR, RANDOM_STATE, ROAD_ATTACK_TRAIN, prepare_data, zmatrix)
from detection.svm import eval_supervised, fit_svc, svc_train_set  # noqa: E402

GRID_C = [0.1, 1.0, 10.0]
GRID_GAMMA = ["scale", 0.1, 1.0]
VAL_FRACTION = 0.3
SEEDS = [42, 7, 2026]


def validate(train: pd.DataFrame, val: pd.DataFrame, C: float, gamma) -> dict:
    svc = SVC(kernel="rbf", gamma=gamma, C=C, class_weight="balanced",
              random_state=RANDOM_STATE)
    svc.fit(zmatrix(train), train["label_attack"].to_numpy())
    s = svc.decision_function(zmatrix(val))
    y = val["label_attack"].to_numpy()
    theta = float(np.quantile(s[y == 0], 0.999))
    return {"C": C, "gamma": gamma,
            "recall@q0.999": float((s[y == 1] > theta).mean()),
            "auc": float(compute_auc(s[y == 1], s[y == 0])),
            "n_support_vectors": int(svc.support_vectors_.shape[0])}


def summary(det: dict) -> dict:
    """Recall/FP_other no HCRL (q0,999) e recall da fabricação no ROAD."""
    hcrl = {k: {"recall": v["at_theta"]["q0.999"]["recall_attacked"],
                "fp_other": v["at_theta"]["q0.999"]
                ["fp_other_in_attack_windows"],
                "auc": v["auc_blind"]}
            for k, v in det["hcrl_attacks_TESTSPLIT"].items()}
    road = {k: {"recall@q0.99": v["recall_mean@q0.99"],
                "recall@q0.999": v["recall_mean@q0.999"],
                "auc": v["auc_blind_mean"]}
            for k, v in det["road_by_variant_TESTSPLIT"].items()}
    return {"hcrl": hcrl, "road": road}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=float, default=1.0)
    args = ap.parse_args()
    wdir = FEAT / f"w{args.window:g}s"
    d = prepare_data(wdir)
    road_train = pd.concat(
        [d.road_train_ben] + [d.road_atk[n][0] for n in ROAD_ATTACK_TRAIN],
        ignore_index=True)
    rpt: dict = {"window_s": args.window, "grid_C": GRID_C,
                 "grid_gamma": GRID_GAMMA, "val_fraction": VAL_FRACTION,
                 "seeds": SEEDS, "grid": [], "runs": {}}

    # ---------- 1. grade, escolhida só no treino do ROAD ----------
    full = svc_train_set(road_train, RANDOM_STATE)
    tr, va = train_test_split(full, test_size=VAL_FRACTION,
                              stratify=full["label_attack"],
                              random_state=RANDOM_STATE)
    for C in GRID_C:
        for gamma in GRID_GAMMA:
            t0 = time.time()
            r = validate(tr, va, C, gamma)
            r["time_s"] = time.time() - t0
            rpt["grid"].append(r)
            print(f"C={C} gamma={gamma}: recall={r['recall@q0.999']:.3f} "
                  f"auc={r['auc']:.4f} ({r['time_s']:.0f}s)", flush=True)
    best = max(rpt["grid"], key=lambda r: (r["recall@q0.999"], r["auc"]))
    rpt["best"] = {"C": best["C"], "gamma": best["gamma"]}
    print(f"Escolhido: C={best['C']} gamma={best['gamma']}", flush=True)

    # ---------- 2. escolhida × sementes, no protocolo da Etapa 04 ----------
    for seed in SEEDS:
        t0 = time.time()
        model, stats = fit_svc(road_train, C=best["C"], gamma=best["gamma"],
                               seed=seed)
        det = eval_supervised(model, d, "svc")
        rpt["runs"][f"seed{seed}"] = {"train_stats": stats,
                                      "summary": summary(det),
                                      "time_s": time.time() - t0}
        s = rpt["runs"][f"seed{seed}"]["summary"]["hcrl"]
        print(f"seed {seed}: " + "  ".join(
            f"{k[:5]} {v['recall']:.3f}/{v['fp_other']:.3f}"
            for k, v in s.items()), flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"svm_tuning_w{args.window:g}s.json"
    with open(out, "w") as f:
        json.dump(rpt, f, indent=2, ensure_ascii=False)
    print(f"Salvo em {out}")


if __name__ == "__main__":
    main()
