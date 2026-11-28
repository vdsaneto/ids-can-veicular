#!/usr/bin/env python3
"""Etapa 11 / E4 — Modelos de ML do ROAD e do HCRL como faixa entre sementes.

Motivo (D59, D65): os modelos de ML do ROAD mudam com a subamostra sorteada
(OCSVM, IForest, bootstrap do RF, negativos do SVC), e uma única semente não
basta. Aqui cada modelo é treinado com SEEDS sementes (semente dos sorteios
e do estimador) e avaliado no protocolo da E1:

- unidades: variantes do test split do ROAD (fabricação e masquerade
  separadas) e capturas do test split do HCRL (50 % finais);
- θ nativo (q0,99 / q0,999 do benigno de calibração do próprio conjunto)
  e estrangeiro (do outro conjunto);
- recall dos pares atacados, FP_other, FPR fora do ataque, AUC_other; FPR no
  benigno ROAD in-distribution e fora da distribuição (θ nativo).

Modelos: iforest, ocsvm_raw (Etapa 09, sem pré-processamento), ocsvm
(asinh + padronização, `svm_e4.py`), svc (configuração escolhida por
captura em `e4_svm_tuning_<features>.json`), rf; cada um treinado no ROAD e
no HCRL. Referência determinística: stat4_uni, stat6_uni, stat4_bi.
IC por bootstrap (o mesmo da E1) só na semente 42.

Execução (da raiz): .venv/bin/python -I src/detection/e4_models.py
                    [--features w1s_abs]
Saída: notebooks/output/e4_models_<features>.json
"""

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore", category=RuntimeWarning)

from detection.evaluate import compute_auc, road_variant  # noqa: E402
from detection.ml import (  # noqa: E402
    FEAT, OUT_DIR, ROAD_ATTACK_TRAIN, prepare_data, zmatrix)
from detection.reanalysis import (  # noqa: E402
    STAT_DETS, Capture, boot_rate, finite_benign, stat_score)
from detection.svm_e4 import fit_ocsvm, fit_svc  # noqa: E402

SEEDS = [42, 7, 2026, 1, 2, 3]
Q_OPER = [0.99, 0.999]
REF_STATS = ["stat4_uni", "stat6_uni", "stat4_bi"]
KINDS = ["iforest", "ocsvm_raw", "ocsvm", "svc", "rf"]


def model_score(m, kind: str, df: pd.DataFrame) -> np.ndarray:
    known = ~df["unknown_id"].to_numpy()
    s = np.full(len(df), np.inf)
    if known.any():
        x = zmatrix(df[known])
        if kind == "iforest":
            s[known] = -m.score_samples(x)
        elif kind.startswith("ocsvm"):
            s[known] = -m.decision_function(x)
        elif kind == "svc":
            s[known] = m.decision_function(x)
        else:
            s[known] = m.predict_proba(x)[:, 1]
    return s


def fit(kind: str, ben: pd.DataFrame, sup: pd.DataFrame, cfg: dict,
        seed: int):
    if kind == "iforest":
        return IsolationForest(n_estimators=200, random_state=seed,
                               n_jobs=-1).fit(zmatrix(
                                   ben[~ben["unknown_id"]
                                       & ~ben["label_unknown"]]))
    if kind == "ocsvm_raw":
        return fit_ocsvm(ben, None, seed)
    if kind == "ocsvm":
        return fit_ocsvm(ben, "asinh_std", seed)
    if kind == "svc":
        return fit_svc(sup, cfg, seed)[0]
    x = sup[~sup["unknown_id"] & ~sup["label_unknown"]]
    return RandomForestClassifier(
        n_estimators=200, class_weight="balanced_subsample",
        random_state=seed, n_jobs=-1).fit(zmatrix(x),
                                          x["label_attack"].to_numpy())


def make_evaluator(d):
    """Avaliador da E1 (unidades, θ nativo e estrangeiro) sobre os splits de
    `prepare_data`. Devolve evaluate(score_df, rng)."""
    benign = {"road_ben_ind": d.road_ben_ind, "road_ben_ood": d.road_ben_ood,
              "hcrl_ben_hold": d.hcrl_ben_hold}
    sets = {"road_test": ("road_ben_ind", "hcrl_ben_hold", d.road_atk_test),
            "hcrl_test": ("hcrl_ben_hold", "road_ben_ind", d.hcrl_atk_test)}
    units, capobj = {}, {}
    for sn, (_, _, caps) in sets.items():
        u: dict = {}
        for cn in caps:
            if sn == "road_test":
                var, masq = road_variant(cn)
                u.setdefault(var + ("_masquerade" if masq else ""),
                             []).append(cn)
            else:
                u[cn] = [cn]
        units[sn] = u
        capobj[sn] = {cn: Capture(cn, *caps[cn]) for cn in caps}
    def evaluate(score_df, rng) -> dict:
        """score_df(df) -> escores. Devolve benign_fpr e results."""
        sb = {bn: score_df(b) for bn, b in benign.items()}
        th = {bn: {q: float(np.quantile(finite_benign(benign[bn], sb[bn]), q))
                   for q in Q_OPER} for bn in ("road_ben_ind",
                                               "hcrl_ben_hold")}
        bfpr = {}
        for bn, b in benign.items():
            cal = "hcrl_ben_hold" if bn.startswith("hcrl") else "road_ben_ind"
            keep = ~b["label_unknown"].to_numpy()
            bfpr[bn] = {f"native_q{q}": float((sb[bn][keep]
                                               > th[cal][q]).mean())
                        for q in Q_OPER}
        res = {}
        for sn, (cal, foreign, caps) in sets.items():
            sc = {cn: score_df(caps[cn][0]) for cn in caps}
            res[sn] = {}
            for un, cns in units[sn].items():
                cl = [capobj[sn][c] for c in cns]
                ss = [sc[c] for c in cns]
                ent = {"n_pos": int(sum(c.pos.sum() for c in cl)),
                       "operating": {}}
                for tag, bn in (("native", cal), ("foreign", foreign)):
                    for q in Q_OPER:
                        al = [s > th[bn][q] for s in ss]
                        rs = [c.rates(a) for c, a in zip(cl, al)]
                        r = {k: (float(np.mean([x[k] for x in rs
                                                if x[k] is not None]))
                                 if any(x[k] is not None for x in rs)
                                 else None)
                             for k in ("recall", "fp_other", "fpr_out")}
                        if rng is not None:
                            r["recall_ci"] = boot_rate(cl, al, "pos", rng)
                            r["fp_other_ci"] = boot_rate(cl, al, "oth", rng)
                        ent["operating"][f"{tag}_q{q}"] = r
                pos = np.concatenate([s[c.keep][c.pos]
                                      for c, s in zip(cl, ss)])
                oth = np.concatenate([s[c.keep][c.oth]
                                      for c, s in zip(cl, ss)])
                ent["auc_other"] = compute_auc(pos, oth)
                res[sn][un] = ent
        return {"thresholds": {bn: {f"q{q}": v for q, v in t.items()}
                               for bn, t in th.items()},
                "benign_fpr": bfpr, "results": res}

    return evaluate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="w1s_abs")
    args = ap.parse_args()
    t0 = time.time()
    tun = json.loads((OUT_DIR / f"e4_svm_tuning_{args.features}.json")
                     .read_text())
    cfg = {"road": tun["road"]["best"], "hcrl": tun["hcrl"]["best"]}
    d = prepare_data(FEAT / args.features)
    train = {
        "road": (d.road_train_ben, pd.concat(
            [d.road_train_ben] + [d.road_atk[n][0] for n in ROAD_ATTACK_TRAIN],
            ignore_index=True)),
        "hcrl": (d.hcrl_ben_train, pd.concat(
            [d.hcrl_ben_train] + d.hcrl_tr_rows, ignore_index=True)),
    }
    evaluate = make_evaluator(d)
    print(f"dados prontos {time.time() - t0:.0f}s", flush=True)

    rpt: dict = {"features": args.features, "seeds": SEEDS,
                 "svc_config": cfg, "reference": {}, "models": {}}
    rng = np.random.default_rng(42)
    for det in REF_STATS:
        rpt["reference"][det] = evaluate(
            lambda df, det=det: stat_score(df, *STAT_DETS[det]), rng)
    print(f"referências {time.time() - t0:.0f}s", flush=True)

    for seed in SEEDS:
        for kind in KINDS:
            for src in ("road", "hcrl"):
                name = f"{kind}_{src}"
                t1 = time.time()
                m = fit(kind, *train[src], cfg[src], seed)
                ev = evaluate(lambda df, m=m, k=kind: model_score(m, k, df),
                              np.random.default_rng(42) if seed == 42
                              else None)
                ev["time_s"] = time.time() - t1
                rpt["models"].setdefault(name, {})[str(seed)] = ev
                print(f"seed {seed} {name} {ev['time_s']:.0f}s", flush=True)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_DIR / f"e4_models_{args.features}.json").write_text(
            json.dumps(rpt, indent=1, ensure_ascii=False))

    # faixas entre sementes
    rng_rpt: dict = {}
    for name, by_seed in rpt["models"].items():
        rng_rpt[name] = {}
        first = next(iter(by_seed.values()))
        for sn, us in first["results"].items():
            for un, ent in us.items():
                e = rng_rpt[name].setdefault(sn, {}).setdefault(un, {})
                vals = [by_seed[s]["results"][sn][un] for s in by_seed]
                a = [v["auc_other"] for v in vals if v["auc_other"] is not None]
                e["auc_other"] = [min(a), max(a)] if a else None
                for op in ent["operating"]:
                    for k in ("recall", "fp_other", "fpr_out"):
                        x = [v["operating"][op][k] for v in vals
                             if v["operating"][op][k] is not None]
                        e[f"{op}/{k}"] = [min(x), max(x)] if x else None
    rpt["ranges"] = rng_rpt
    rpt["elapsed_s"] = time.time() - t0
    out = OUT_DIR / f"e4_models_{args.features}.json"
    out.write_text(json.dumps(rpt, indent=1, ensure_ascii=False))
    print(f"Salvo em {out}")


if __name__ == "__main__":
    main()
