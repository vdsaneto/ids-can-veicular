#!/usr/bin/env python3
"""Etapa 11 / E4 — SVM refeito: pré-processamento e ajuste por captura.

Corrige os dois problemas do SVM das Etapas 09/09b (achados I3 e I7, docs/11):

- I7, escala: o vetor z tem cauda de até 1e8 (piso do MAD, D39), com a
  mediana perto de 0. O RBF sobre esses valores crus só vê os extremos.
  Agora o vetor passa por asinh (≈ log com sinal; asinh(1e6) ≈ 14,5) e por
  padronização ajustada no treino. A padronização sozinha (sem asinh) entra
  na grade como alternativa.
- I3, ajuste: a validação era por linha, com linhas da mesma captura nos dois
  lados. Agora é deixa-uma-captura-fora no treino de cada conjunto:
  ROAD, as 9 capturas de ataque de treino (ROAD_ATTACK_TRAIN); HCRL, as 4
  capturas (primeiros 50 % de cada). O benigno de treino é dividido em
  blocos contíguos (um por dobra), e o bloco da dobra fica fora do treino.
  Critério em cada configuração, somado nas dobras: recall dos pares
  atacados da captura retirada menos a FP_other dela (pares benignos das
  janelas de ataque), com θ = q0,999 do bloco benigno retirado. Desempate:
  AUC média das dobras. Test split do ROAD e do HCRL fora da escolha.

O One-Class SVM é só-benigno e não tem ajuste com ataque (seria
supervisão). Fica com nu = 0,01 e gamma = "scale", agora sobre o vetor
pré-processado; a versão crua da Etapa 09 continua no E4 como referência.

Execução (da raiz): .venv/bin/python -I src/detection/svm_e4.py
                    [--features w1s_abs] [--only road|hcrl]
Saída: notebooks/output/e4_svm_tuning_<features>.json
"""

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC, OneClassSVM

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from detection.evaluate import attack_windows_index, compute_auc  # noqa: E402
from detection.ml import (  # noqa: E402
    FEAT, OUT_DIR, RANDOM_STATE, ROAD_ATTACK_TRAIN, prepare_data, zmatrix)

PREPS = ["std", "asinh_std"]
GRID_C = [0.1, 1.0, 10.0, 100.0]
GRID_GAMMA = ["scale", 0.01, 0.1, 1.0]
SVC_NEG_N = 50_000        # negativos no treino final (D33)
TUNE_NEG_N = 20_000       # negativos por dobra no ajuste
OCSVM_TRAIN_N = 20_000
OCSVM_NU = 0.01
Q_TUNE = 0.999
N_JOBS = 5                # dobras em paralelo (SVC é monothread)


def preprocessor(prep: str):
    steps = []
    if prep == "asinh_std":
        steps.append(FunctionTransformer(np.arcsinh))
    elif prep != "std":
        raise ValueError(prep)
    steps.append(StandardScaler())
    return steps


def make_svc(prep: str, C: float, gamma, seed: int):
    return make_pipeline(*preprocessor(prep), SVC(
        kernel="rbf", C=C, gamma=gamma, class_weight="balanced",
        random_state=seed))


def usable(df: pd.DataFrame) -> pd.DataFrame:
    return df[~df["unknown_id"] & ~df["label_unknown"]]


def svc_train_set(rows: pd.DataFrame, seed: int, n_neg: int) -> pd.DataFrame:
    """Todos os positivos + n_neg negativos sorteados (D33)."""
    d = usable(rows)
    pos = d[d["label_attack"] == 1]
    neg = d[d["label_attack"] == 0]
    neg = neg.sample(n=min(n_neg, len(neg)), random_state=seed)
    return pd.concat([pos, neg], ignore_index=True)


def fit_svc(rows: pd.DataFrame, cfg: dict, seed: int):
    d = svc_train_set(rows, seed, SVC_NEG_N)
    m = make_svc(cfg["prep"], cfg["C"], cfg["gamma"], seed)
    m.fit(zmatrix(d), d["label_attack"].to_numpy())
    n_pos = int(d["label_attack"].sum())
    return m, {"n_pos": n_pos, "n_neg": int(len(d) - n_pos),
               "n_support_vectors": int(m[-1].support_vectors_.shape[0])}


def fit_ocsvm(benign: pd.DataFrame, prep: str | None, seed: int):
    """prep=None reproduz a Etapa 09 (vetor cru)."""
    d = usable(benign)
    d = d.sample(n=min(OCSVM_TRAIN_N, len(d)), random_state=seed)
    oc = OneClassSVM(kernel="rbf", gamma="scale", nu=OCSVM_NU)
    m = make_pipeline(*preprocessor(prep), oc) if prep else oc
    return m.fit(zmatrix(d))


# ------------------------------------------------------------ ajuste
def folds(atk: list[tuple[pd.DataFrame, pd.DataFrame]],
          benign: pd.DataFrame) -> list[dict]:
    """Dobra k: captura de ataque k e bloco benigno contíguo k fora."""
    ben = usable(benign).reset_index(drop=True)
    blocks = np.array_split(np.arange(len(ben)), len(atk))
    out = []
    for k, (df, bus) in enumerate(atk):
        d = usable(df)
        in_atk = pd.MultiIndex.from_frame(d[["segment", "win"]]).isin(
            attack_windows_index(bus))
        att = d["label_attack"].to_numpy() == 1
        train = pd.concat(
            [ben.drop(index=blocks[k])]
            + [usable(a) for j, (a, _) in enumerate(atk) if j != k],
            ignore_index=True)
        out.append({"train": train, "x_pos": zmatrix(d[att]),
                    "x_oth": zmatrix(d[in_atk & ~att]),
                    "x_ben": zmatrix(ben.iloc[blocks[k]])})
    return out


def fold_eval(prep, C, gamma, seed, x, y, x_pos, x_oth, x_ben) -> tuple:
    m = make_svc(prep, C, gamma, seed).fit(x, y)
    th = float(np.quantile(m.decision_function(x_ben), Q_TUNE))
    # DoS do HCRL: o ID injetado é desconhecido (regra D14, fora do modelo),
    # e a dobra não tem positivos avaliáveis
    sp = m.decision_function(x_pos) if len(x_pos) else np.array([])
    so = m.decision_function(x_oth) if len(x_oth) else np.array([])
    auc = compute_auc(sp, so) if len(sp) and len(so) else None
    return (int((sp > th).sum()), len(sp), int((so > th).sum()), len(so),
            auc)


def tune(fs: list[dict], seed: int) -> list[dict]:
    grid = []
    sets = []
    for f in fs:
        tr = svc_train_set(f["train"], seed, TUNE_NEG_N)
        sets.append((zmatrix(tr), tr["label_attack"].to_numpy()))
    par = Parallel(n_jobs=N_JOBS)
    for prep, C, gamma in itertools.product(PREPS, GRID_C, GRID_GAMMA):
        t0 = time.time()
        rs = par(delayed(fold_eval)(prep, C, gamma, seed, x, y, f["x_pos"],
                                    f["x_oth"], f["x_ben"])
                 for f, (x, y) in zip(fs, sets))
        k_pos, n_pos, k_oth, n_oth = (sum(r[i] for r in rs)
                                      for i in range(4))
        aucs = [r[4] for r in rs if r[4] is not None]
        r = {"prep": prep, "C": C, "gamma": gamma,
             "recall": k_pos / n_pos, "fp_other": k_oth / max(n_oth, 1),
             "auc_other_mean": float(np.mean(aucs)) if aucs else None,
             "n_pos": n_pos, "n_other": n_oth,
             "time_s": time.time() - t0}
        r["criterion"] = r["recall"] - r["fp_other"]
        grid.append(r)
        print(f"  {prep:9s} C={C:<5} gamma={gamma!s:5s} "
              f"recall={r['recall']:.3f} fp_other={r['fp_other']:.3f} "
              f"auc={r['auc_other_mean'] or float('nan'):.4f} "
              f"({r['time_s']:.0f}s)", flush=True)
    return grid


def reference(fs: list[dict], seed: int) -> dict:
    """RF (mesmos treinos subamostrados) e stat4_uni nas mesmas dobras e com
    o mesmo critério, para separar o efeito do modelo do efeito do protocolo
    deixa-uma-captura-fora. stat4_uni sobre as colunas z (ordem ZCOLS =
    EXTENDED_FEATURES): max(z_freq, 0) e |z| de mean_iat, min_iat, entropia.
    """
    from sklearn.ensemble import RandomForestClassifier

    def st(x):
        return np.maximum(np.maximum(x[:, 0], 0), np.abs(x[:, 1:4]).max(1))

    out = {}
    for name in ("rf", "stat4_uni"):
        k_pos = n_pos = k_oth = n_oth = 0
        aucs = []
        for f in fs:
            if name == "rf":
                tr = svc_train_set(f["train"], seed, TUNE_NEG_N)
                m = RandomForestClassifier(
                    n_estimators=200, class_weight="balanced_subsample",
                    random_state=seed, n_jobs=N_JOBS).fit(
                    zmatrix(tr), tr["label_attack"].to_numpy())
                sc = (lambda x, m=m: m.predict_proba(x)[:, 1] if len(x)
                      else np.array([]))
            else:
                sc = st
            th = float(np.quantile(sc(f["x_ben"]), Q_TUNE))
            sp, so = sc(f["x_pos"]), sc(f["x_oth"])
            k_pos += int((sp > th).sum())
            n_pos += len(sp)
            k_oth += int((so > th).sum())
            n_oth += len(so)
            if len(sp) and len(so):
                aucs.append(compute_auc(sp, so))
        out[name] = {"recall": k_pos / n_pos,
                     "fp_other": k_oth / max(n_oth, 1),
                     "auc_other_mean": float(np.mean(aucs)) if aucs else None}
        print(f"  ref {name}: {out[name]}", flush=True)
    return out


def best_of(grid: list[dict]) -> dict:
    b = max(grid, key=lambda r: (r["criterion"], r["auc_other_mean"] or 0))
    return {"prep": b["prep"], "C": b["C"], "gamma": b["gamma"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="w1s_abs")
    ap.add_argument("--only", choices=["road", "hcrl"])
    ap.add_argument("--ref", action="store_true",
                    help="só as referências (RF, stat4_uni) nas dobras")
    args = ap.parse_args()
    out = OUT_DIR / f"e4_svm_tuning_{args.features}.json"
    rpt = json.loads(out.read_text()) if out.exists() else {}
    rpt.update({"features": args.features, "preps": PREPS, "grid_C": GRID_C,
                "grid_gamma": GRID_GAMMA, "tune_neg_n": TUNE_NEG_N,
                "q_tune": Q_TUNE, "seed": RANDOM_STATE,
                "criterion": "recall - fp_other (soma nas dobras), "
                             "desempate auc_other médio"})
    d = prepare_data(FEAT / args.features)
    todo = {
        "road": ([d.road_atk[n] for n in ROAD_ATTACK_TRAIN], d.road_train_ben),
        "hcrl": ([(r, None) for r in d.hcrl_tr_rows], d.hcrl_ben_train),
    }
    for name, (atk, ben) in todo.items():
        if args.only and name != args.only:
            continue
        if name == "hcrl":  # bus das metades de treino
            from detection.evaluate import load
            from detection.ml import HCRL_ATTACK_TRAIN_FRACTION, \
                split_hcrl_windows
            atk = []
            for stem, rows in zip(["DoS_dataset", "Fuzzy_dataset",
                                   "gear_dataset", "RPM_dataset"],
                                  d.hcrl_tr_rows):
                per_id, bus = load(FEAT / args.features, f"hcrl/{stem}")
                bus_tr = split_hcrl_windows(per_id, bus,
                                            HCRL_ATTACK_TRAIN_FRACTION)[2]
                atk.append((rows, bus_tr))
        print(f"== {name}: {len(atk)} dobras", flush=True)
        fs = folds(atk, ben)
        if args.ref:
            rpt[name]["reference"] = reference(fs, RANDOM_STATE)
        else:
            grid = tune(fs, RANDOM_STATE)
            rpt[name] = {"n_folds": len(atk), "grid": grid,
                         "best": best_of(grid)}
        print(f"escolhido {name}: {rpt[name]['best']}", flush=True)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rpt, indent=1, ensure_ascii=False))
    print(f"Salvo em {out}")


if __name__ == "__main__":
    main()
