#!/usr/bin/env python3
"""Etapa 11 / E3 — Teste de supressão no CAN-MIRGU: unilateral × bilateral.

Pergunta: o detector unilateral (só aumento de frequência, oficial desde a
E1) perde a supressão de um ID, que o bilateral vê pela queda de frequência
(linha de ausência, D57)? E quanto custa o bilateral em falso positivo?

Protocolo (mesmos detectores e métricas da E1, `reanalysis.py`):
    perfil       = Benign/Day_3 (w1s_abs: com linhas de ausência);
    calibração θ = Benign/Day_4 (benigno separado do perfil), quantis Q_GRID;
    operação     = q0,99 e q0,999.
Rótulos:
    suspensões  — D58: positivo = (janela, ID-alvo) com label_suppr = 1 fora
                  de janela de borda; janela de ataque = janela que intersecta
                  o intervalo; janelas de borda saem das métricas principais
                  (recall nelas reportado à parte).
    masquerades e injeções reais — rótulo por quadro, como na E1 (positivo =
                  par com quadro injetado; janela de ataque = janela com quadro
                  injetado). `Multiple_attacks_2` fica fora (D64: intervalo 6
                  ausente no JSON).
Também: cobertura da linha de ausência nas suspensões (quantas janelas-alvo
não de borda têm linha), FPR no Day_4 por detector e θ em quadros.

Execução (da raiz): .venv/bin/python -I src/detection/eval_mirgu.py
Saída: notebooks/output/e3_mirgu_supressao.json
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from detection.baseline import (EXTENDED_FEATURES, MAD_FLOOR,  # noqa: E402
                                build_profile, score)
from detection.reanalysis import (Q_GRID, Q_OPER, RANDOM_STATE,  # noqa: E402
                                  STAT_DETS, Capture, evaluate_unit,
                                  finite_benign, stat_score)

WDIR = ROOT / "data" / "processed" / "features" / "w1s_abs" / "mirgu"
OUT = ROOT / "notebooks" / "output" / "e3_mirgu_supressao.json"
PROFILE = "Benign/Day_3/Benign_day3_file1"
CALIB = "Benign/Day_4/Benign_day4_file1"
EXCLUDE = {"Attack/Real_attacks/Multiple_attacks_2"}


def _f(x) -> str:
    return "—" if x is None else f"{x:.4f}"


def load(rel: str):
    return (pd.read_parquet(WDIR / f"{rel}.parquet"),
            pd.read_parquet(WDIR / f"{rel}__bus.parquet"))


def as_suppression(df: pd.DataFrame, bus: pd.DataFrame):
    """Converte para o formato de Capture (label_attack = positivo; janela
    de ataque = bus.label_attack), sem as janelas de borda."""
    edge_w = pd.MultiIndex.from_frame(bus.loc[bus["edge_window"],
                                              ["segment", "win"]])
    in_edge = pd.MultiIndex.from_frame(df[["segment", "win"]]).isin(edge_w)
    main = df[~in_edge].copy()
    main["label_attack"] = main["label_suppr"].astype(np.int8)
    b = bus[~bus["edge_window"]].copy()
    b["label_attack"] = b["attack_window"].astype(np.int8)
    edge = df[in_edge & (df["label_suppr"] == 1).to_numpy()]
    return main, b, edge


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(RANDOM_STATE)
    rels = sorted(str(p.relative_to(WDIR).with_suffix(""))
                  for p in WDIR.glob("*/**/*.parquet")
                  if not p.stem.endswith("__bus"))
    prof_rows, _ = load(PROFILE)
    profile = build_profile([prof_rows], EXTENDED_FEATURES)
    cal_rows, _ = load(CALIB)
    cal = score(cal_rows, profile, EXTENDED_FEATURES)

    groups = {"suspension": [], "masquerade": [], "real": []}
    caps, edges, coverage = {}, {}, {}
    for rel in rels:
        if not rel.startswith("Attack/") or rel in EXCLUDE:
            continue
        df, bus = load(rel)
        sc = score(df, profile, EXTENDED_FEATURES)
        if rel.startswith("Attack/Suspension"):
            main_df, b, edge = as_suppression(sc, bus)
            caps[rel] = (main_df, b)
            edges[rel] = edge
            groups["suspension"].append(rel)
            # janelas-alvo esperadas (não de borda) × linhas existentes
            n_attack_win = int((bus["attack_window"]
                                & ~bus["edge_window"]).sum())
            pos = main_df[main_df["label_attack"] == 1]
            coverage[rel] = {
                "target": int(df.loc[df["label_suppr"] == 1, "arb_id"]
                              .iloc[0]) if (df["label_suppr"] == 1).any()
                else None,
                "n_attack_windows_non_edge": n_attack_win,
                "n_positive_rows": int(len(pos)),
                "n_positive_rows_absent": int(pos["absent"].sum()),
                "n_positive_rows_present": int((~pos["absent"]).sum()),
                "n_edge_target_rows": int(len(edge)),
            }
        else:
            caps[rel] = (sc, bus)
            groups["masquerade" if "Masquerade" in rel else "real"].append(
                rel)
    print(f"escores prontos {time.time() - t0:.0f}s", flush=True)

    capobj = {cn: Capture(cn, *caps[cn]) for cn in caps}
    S = {det: {cn: stat_score(caps[cn][0], *STAT_DETS[det]) for cn in caps}
         for det in STAT_DETS}
    S_cal = {det: stat_score(cal, *STAT_DETS[det]) for det in STAT_DETS}
    S_edge = {det: {cn: stat_score(edges[cn], *STAT_DETS[det])
                    for cn in edges} for det in STAT_DETS}
    TH = {det: {q: float(np.quantile(finite_benign(cal, S_cal[det]), q))
                for q in Q_GRID} for det in STAT_DETS}

    rpt: dict = {
        "profile": PROFILE, "calibration": CALIB,
        "excluded": sorted(EXCLUDE), "q_oper": Q_OPER,
        "thresholds": {d: {f"q{q}": TH[d][q] for q in Q_OPER} for d in TH},
        "theta_in_frames": {d: {f"q{q}": TH[d][q] * MAD_FLOOR for q in Q_OPER}
                            for d in TH},
        "calibration_fpr": {d: {f"q{q}": float(
            (finite_benign(cal, S_cal[d]) > TH[d][q]).mean()) for q in Q_OPER}
            for d in TH},
        "absent_coverage_suspension": coverage,
        "groups": groups, "results": {}, "per_capture": {}, "edge_recall": {},
    }
    for det in STAT_DETS:
        th_named = {f"native_q{q}": TH[det][q] for q in Q_OPER}

        def run(cns):
            def alert_fn(i, key, cns=cns):
                th = TH[det][key[1]] if isinstance(key, tuple) \
                    else th_named[key]
                return S[det][cns[i]] > th
            return evaluate_unit([capobj[c] for c in cns], alert_fn,
                                 [S[det][c] for c in cns],
                                 finite_benign(cal, S_cal[det]), th_named,
                                 rng)

        rpt["results"][det] = {g: run(cns) for g, cns in groups.items()}
        rpt["per_capture"][det] = {}
        for cn in caps:
            r = capobj[cn].rates(S[det][cn] > TH[det][0.999])
            r99 = capobj[cn].rates(S[det][cn] > TH[det][0.99])
            rpt["per_capture"][det][cn] = {"q0.999": r, "q0.99": r99}
        rpt["edge_recall"][det] = {
            cn: {f"q{q}": (float((S_edge[det][cn] > TH[det][q]).mean())
                           if len(S_edge[det][cn]) else None)
                 for q in Q_OPER} for cn in edges}
        print(f"avaliado {det} {time.time() - t0:.0f}s", flush=True)

    rpt["elapsed_s"] = time.time() - t0
    with open(OUT, "w") as f:
        json.dump(rpt, f, indent=1, ensure_ascii=False)
    print("salvo em", OUT)
    for det in STAT_DETS:
        for g in groups:
            o = rpt["results"][det][g]["operating"]
            print(f"{det:10s} {g:11s} " + "  ".join(
                f"{k}: rec={_f(v['recall'])} fpo={_f(v['fp_other'])} "
                f"fpr_out={_f(v['fpr_out'])}" for k, v in o.items()))


if __name__ == "__main__":
    main()
