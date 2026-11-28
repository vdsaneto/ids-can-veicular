#!/usr/bin/env python3
"""Etapa 11 / E1 — Reanálise central após o parecer de banca (docs/11).

Responde, com os dados e splits atuais (`prepare_data`, Etapas 04/09):

1. Detector estatístico unilateral na frequência (D43): `freq_upper`
   (max(z_freq, 0) e |z| nas demais) e `rate_upper` (sensibilidade: IATs só
   para baixo), contra o bilateral original, com 4 e 6 features.
2. Calibração separada de discriminação (achado C2). Para cada detector e
   unidade de avaliação (variante do ROAD, captura do HCRL):
   - curva de operação: θ = quantil q do escore no benigno de calibração,
     q numa grade de 1 − 1e-5 a ~0,68 → (FPR na calibração, recall,
     FP_other, FPR fora do ataque);
   - pontos operacionais: θ nativo (q0,99 / q0,999 do benigno do próprio
     conjunto) e θ estrangeiro (mesmos quantis, benigno do OUTRO conjunto);
   - discriminação sem calibração (oráculo): AUC entre pares atacados e pares
     benignos dentro das janelas de ataque (AUC_other) e FP_other a recall
     fixo (θ escolhido na própria unidade de teste; mede separabilidade, não
     é ponto de operação realizável).
3. Híbrido avaliado como sistema (achado C3): regra atual em OU (ID
   desconhecido | RF > θ_rf | estatístico bilateral de 6 features > θ_est,
   como em `src/realtime/streaming.py` e no artefato), a mesma regra com o
   estatístico unilateral, e uma fusão por máximo de escores calibrados
   (ECDF no benigno do ROAD, mesmo θ único para o sistema).
4. HCRL→ROAD: modelos treinados no HCRL avaliados no test split do ROAD.
5. Intervalos de confiança de 95 % por bootstrap percentil em dois níveis
   (capturas da variante com reposição; dentro de cada captura, blocos de
   BLOCK_WINDOWS janelas consecutivas com reposição, para respeitar a
   dependência temporal entre janelas). Para recall com poucos positivos,
   também o intervalo exato de Clopper-Pearson (ignora a dependência).

Detectores (escores cegos ao ID atacado; ID desconhecido = +inf):
  stat4_bi, stat4_uni, stat4_rate, stat6_bi, stat6_uni,
  iforest_road, iforest_hcrl, ocsvm_road, ocsvm_hcrl (configuração da
  Etapa 09, sem padronização — refeito na E4), rf_road, rf_hcrl,
  hyb_or_bi (artefato atual), hyb_or_uni, hyb_maxcal_uni, e as variantes
  hyb_or_uni4 / hyb_maxcal_uni4 com o estatístico de 4 features.
O SVC fica para a E4 (será refeito com padronização e ajuste por captura).

Conjuntos de avaliação:
  road_test  — test split do ROAD (Etapa 04), todos os detectores;
  hcrl_test  — 50 % finais das capturas do HCRL, todos os detectores;
  road_all / hcrl_full — capturas inteiras, só detectores estatísticos
               (não treinam com ataque), para casar com a Tabela do artigo.

Execução: .venv/bin/python src/detection/reanalysis.py [--features w1s_abs]
Saída:    notebooks/output/reanalise_e1_<features>.json
"""

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.ensemble import IsolationForest, RandomForestClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore", category=RuntimeWarning)

from detection.baseline import (  # noqa: E402
    EXTENDED_FEATURES, MAD_FLOOR, SCORE_FEATURES, build_profile,
    max_deviation, score)
from detection.evaluate import (  # noqa: E402
    attack_windows_index, compute_auc, load, road_variant)
from detection.ml import (  # noqa: E402
    FEAT, HCRL_PROFILE_FRACTION, OUT_DIR, RANDOM_STATE, ROAD_ATTACK_TRAIN,
    model_scores, prepare_data, zmatrix)
from detection.svm import fit_ocsvm  # noqa: E402

WINDOW_S = 1.0
HCRL_STEMS = ["DoS_dataset", "Fuzzy_dataset", "gear_dataset", "RPM_dataset"]
Q_OPER = [0.99, 0.999]
Q_GRID = sorted(set(np.round(1 - np.logspace(-5, -0.5, 46), 8)) | set(Q_OPER))
FIXED_RECALL = [0.5, 0.9, 0.95, 0.99]
BLOCK_WINDOWS = 5
N_BOOT = 1000
SMALL_N = 50          # abaixo disso, reporta também Clopper-Pearson

STAT_DETS = {  # nome -> (features, direção)
    "stat4_bi": (SCORE_FEATURES, "bilateral"),
    "stat4_uni": (SCORE_FEATURES, "freq_upper"),
    "stat4_rate": (SCORE_FEATURES, "rate_upper"),
    "stat6_bi": (EXTENDED_FEATURES, "bilateral"),
    "stat6_uni": (EXTENDED_FEATURES, "freq_upper"),
}
HYBRIDS = {  # nome -> (componente RF, componente estatístico, regra)
    "hyb_or_bi": ("rf_road", "stat6_bi", "or"),
    "hyb_or_uni": ("rf_road", "stat6_uni", "or"),
    "hyb_maxcal_uni": ("rf_road", "stat6_uni", "maxcal"),
    # mesmas regras com o estatístico de 4 features (sem dinâmica de payload)
    "hyb_or_uni4": ("rf_road", "stat4_uni", "or"),
    "hyb_maxcal_uni4": ("rf_road", "stat4_uni", "maxcal"),
}


# ------------------------------------------------------------ escores
def stat_score(df: pd.DataFrame, feats, direction) -> np.ndarray:
    s = max_deviation({f: df[f"z_{f}"].to_numpy() for f in feats}, direction)
    return np.where(df["unknown_id"].to_numpy(), np.inf, s)


def finite_benign(df: pd.DataFrame, s: np.ndarray) -> np.ndarray:
    keep = ~df["label_unknown"].to_numpy() & np.isfinite(s)
    return s[keep]


class ECDF:
    """F(s) = fração do benigno de referência com escore ≤ s.

    SUPERADA (D81, D88): esta forma tem o defeito de empate no topo descrito
    na docs/18 §2. Fica assim só para reproduzir o `reanalise_e1_*.json`
    histórico; a fusão válida é `detection/fusion.py` (fração < s), usada
    pelo `ec_final.py`.
    """

    def __init__(self, ref: np.ndarray):
        self.ref = np.sort(ref)

    def __call__(self, s: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.ref, s, side="right") / len(self.ref)


# ------------------------------------------------------------ capturas
class Capture:
    """Pares avaliáveis (sem label_unknown) de uma captura de ataque, com
    grupos (atacado / outro na janela de ataque / fora) e blocos de janelas
    para o bootstrap."""

    def __init__(self, name: str, df: pd.DataFrame, bus: pd.DataFrame):
        self.name = name
        self.keep = ~df["label_unknown"].to_numpy()
        d = df[self.keep]
        in_atk = pd.MultiIndex.from_frame(d[["segment", "win"]]).isin(
            attack_windows_index(bus))
        att = d["label_attack"].to_numpy() == 1
        self.pos, self.oth, self.out = att, in_atk & ~att, ~in_atk
        key = (d["segment"].to_numpy().astype(np.int64) * 10_000_000
               + d["win"].to_numpy().astype(np.int64))
        uniq = np.unique(key)
        self.block = np.searchsorted(uniq, key) // BLOCK_WINDOWS
        self.n_blocks = int(self.block.max()) + 1 if len(key) else 0

    def rates(self, alert: np.ndarray) -> dict:
        a = alert[self.keep]
        f = (lambda m: float(a[m].mean()) if m.any() else None)
        return {"recall": f(self.pos), "fp_other": f(self.oth),
                "fpr_out": f(self.out)}

    def block_counts(self, alert: np.ndarray, group: np.ndarray):
        a = alert[self.keep]
        n = np.bincount(self.block[group], minlength=self.n_blocks)
        k = np.bincount(self.block[group], weights=a[group],
                        minlength=self.n_blocks)
        return n, k


def boot_rate(caps: list[Capture], alerts: list[np.ndarray], gname: str,
              rng: np.random.Generator) -> list | None:
    """IC 95 % da média entre capturas da taxa do grupo, em dois níveis."""
    per_cap = []
    for c, a in zip(caps, alerts):
        g = getattr(c, gname)
        if not g.any():
            continue
        n, k = c.block_counts(a, g)
        idx = rng.integers(0, c.n_blocks, size=(N_BOOT, c.n_blocks))
        nn, kk = n[idx].sum(1), k[idx].sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            per_cap.append(np.where(nn > 0, kk / nn, np.nan))
    if not per_cap:
        return None
    m = np.vstack(per_cap)                       # (n_caps, N_BOOT)
    pick = rng.integers(0, len(m), size=(N_BOOT, len(m)))
    reps = np.nanmean(m[pick, np.arange(N_BOOT)[:, None]], axis=1)
    lo, hi = np.nanpercentile(reps, [2.5, 97.5])
    return [float(lo), float(hi)]


def clopper_pearson(k: int, n: int, a: float = 0.05) -> list:
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return [float(lo), float(hi)]


# ------------------------------------------------------------ avaliação
def evaluate_unit(caps: list[Capture], alert_fn, scores: list | None,
                  ben_cal: np.ndarray | None, thetas: dict,
                  rng: np.random.Generator) -> dict:
    """Métricas de uma unidade (variante = lista de capturas).

    alert_fn(capture_index, key) -> vetor de alerta, com key = ("q", q) para
    a curva ou o nome de um ponto operacional em `thetas`.
    scores: escores por captura (detector de escore único) ou None (OU).
    """
    out = {"n_captures": len(caps),
           "n_pos": int(sum(c.pos.sum() for c in caps)),
           "n_other": int(sum(c.oth.sum() for c in caps)),
           "n_out": int(sum(c.out.sum() for c in caps)),
           "operating": {}, "curve": {}}

    def mean_rates(alerts):
        rs = [c.rates(a) for c, a in zip(caps, alerts)]
        res = {}
        for k in ("recall", "fp_other", "fpr_out"):
            v = [r[k] for r in rs if r[k] is not None]
            res[k] = float(np.mean(v)) if v else None
        return res

    for name in thetas:
        alerts = [alert_fn(i, name) for i in range(len(caps))]
        r = mean_rates(alerts)
        r["recall_ci"] = boot_rate(caps, alerts, "pos", rng)
        r["fp_other_ci"] = boot_rate(caps, alerts, "oth", rng)
        if out["n_pos"] < SMALL_N:
            k = int(sum(a[c.keep][c.pos].sum() for c, a in zip(caps, alerts)))
            r["recall_pooled_k"] = k
            r["recall_ci_clopper_pearson"] = clopper_pearson(k, out["n_pos"])
        out["operating"][name] = r

    curve = {"q": [], "recall": [], "fp_other": [], "fpr_out": []}
    for q in Q_GRID:
        r = mean_rates([alert_fn(i, ("q", q)) for i in range(len(caps))])
        curve["q"].append(q)
        for k in ("recall", "fp_other", "fpr_out"):
            curve[k].append(r[k])
    out["curve"] = curve

    if scores is not None:   # discriminação sem calibração (pares agregados)
        pos = np.concatenate([s[c.keep][c.pos] for c, s in zip(caps, scores)])
        oth = np.concatenate([s[c.keep][c.oth] for c, s in zip(caps, scores)])
        out["auc_other"] = compute_auc(pos, oth)
        allneg = np.concatenate([s[c.keep][~c.pos]
                                 for c, s in zip(caps, scores)])
        out["auc_blind_pooled"] = compute_auc(pos, allneg)
        fr = {}
        sp = np.sort(pos)[::-1]
        for r in FIXED_RECALL:
            if len(sp) == 0 or len(oth) == 0:
                fr[str(r)] = None
                continue
            t = sp[int(np.ceil(r * len(sp))) - 1]
            fr[str(r)] = {
                "theta": float(t),
                "recall": float((pos >= t).mean()),
                "fp_other": float((oth >= t).mean()),
                "fpr_calibration": (float((ben_cal >= t).mean())
                                    if ben_cal is not None else None)}
        out["fixed_recall_oracle"] = fr
    else:                    # OU: melhor ponto da grade com recall ≥ r
        fr = {}
        for r in FIXED_RECALL:
            ok = [(f, q) for q, rc, f in zip(curve["q"], curve["recall"],
                                             curve["fp_other"])
                  if rc is not None and f is not None and rc >= r]
            fr[str(r)] = ({"fp_other": min(ok)[0], "q": min(ok)[1]}
                          if ok else None)
        out["fixed_recall_grid"] = fr
    return out


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=f"w{WINDOW_S:g}s",
                    help="subdiretório de data/processed/features (padrão "
                         "w1s; w1s_abs = com linhas de ausência, D57)")
    args = ap.parse_args()
    t0 = time.time()
    wdir = FEAT / args.features
    rng = np.random.default_rng(RANDOM_STATE)
    d = prepare_data(wdir)
    print(f"dados prontos {time.time() - t0:.0f}s", flush=True)

    # capturas inteiras do HCRL (só para os estatísticos)
    normal, _ = load(wdir, "hcrl/normal_run_data")
    cut = normal["win"].quantile(HCRL_PROFILE_FRACTION)
    prof_h = build_profile([normal[normal["win"] <= cut]], EXTENDED_FEATURES)
    hcrl_full = {s: (score(load(wdir, f"hcrl/{s}")[0], prof_h,
                           EXTENDED_FEATURES), load(wdir, f"hcrl/{s}")[1])
                 for s in HCRL_STEMS}

    # conjuntos: nome -> (benigno de calibração, benigno estrangeiro,
    #                     capturas de ataque, agrupar por variante?)
    sets = {
        "road_test": ("road_ben_ind", "hcrl_ben_hold", d.road_atk_test, True),
        "hcrl_test": ("hcrl_ben_hold", "road_ben_ind", d.hcrl_atk_test, False),
        "road_all": ("road_ben_ind", "hcrl_ben_hold", d.road_atk, True),
        "hcrl_full": ("hcrl_ben_hold", "road_ben_ind", hcrl_full, False),
    }
    benign = {"road_ben_ind": d.road_ben_ind, "road_ben_ood": d.road_ben_ood,
              "hcrl_ben_hold": d.hcrl_ben_hold}

    # ---------------- modelos ----------------
    models = {}
    models["iforest_road"] = (IsolationForest(
        n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1).fit(
        zmatrix(d.road_train_ben)), "iforest")
    models["iforest_hcrl"] = (IsolationForest(
        n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1).fit(
        zmatrix(d.hcrl_ben_train)), "iforest")
    models["ocsvm_road"] = (fit_ocsvm(d.road_train_ben), "ocsvm")
    models["ocsvm_hcrl"] = (fit_ocsvm(d.hcrl_ben_train), "ocsvm")

    def fit_rf(rows):
        x = rows[~rows["unknown_id"] & ~rows["label_unknown"]]
        return RandomForestClassifier(
            n_estimators=200, class_weight="balanced_subsample",
            random_state=RANDOM_STATE, n_jobs=-1).fit(
            zmatrix(x), x["label_attack"].to_numpy())

    models["rf_road"] = (fit_rf(pd.concat(
        [d.road_train_ben] + [d.road_atk[n][0] for n in ROAD_ATTACK_TRAIN],
        ignore_index=True)), "rf")
    models["rf_hcrl"] = (fit_rf(pd.concat(
        [d.hcrl_ben_train] + d.hcrl_tr_rows, ignore_index=True)), "rf")
    print(f"modelos treinados {time.time() - t0:.0f}s", flush=True)

    # ---------------- escores (cache) ----------------
    def score_df(det: str, df: pd.DataFrame) -> np.ndarray:
        if det in STAT_DETS:
            return stat_score(df, *STAT_DETS[det])
        m, kind = models[det]
        return model_scores(m, df, kind)["score"].to_numpy()

    single = list(STAT_DETS) + list(models)
    S: dict = {det: {} for det in single}
    for det in single:
        for bn, bdf in benign.items():
            S[det][bn] = score_df(det, bdf)
        for sn, (_, _, caps, _) in sets.items():
            if sn in ("road_all", "hcrl_full") and det not in STAT_DETS:
                continue
            for cn, (cdf, _) in caps.items():
                if (sn == "road_all" and cn in d.road_atk_test
                        and (cn, "road_test") in S[det]):
                    S[det][(cn, sn)] = S[det][(cn, "road_test")]
                else:
                    S[det][(cn, sn)] = score_df(det, cdf)
        print(f"  escores {det} {time.time() - t0:.0f}s", flush=True)

    # fusão por máximo de escores calibrados (ECDF no benigno do ROAD)
    for hname, (rf_det, st_det, rule) in HYBRIDS.items():
        if rule != "maxcal":
            continue
        fr = ECDF(finite_benign(d.road_ben_ind, S[rf_det]["road_ben_ind"]))
        fs = ECDF(finite_benign(d.road_ben_ind, S[st_det]["road_ben_ind"]))
        S[hname] = {}
        for key, s_rf in S[rf_det].items():
            if key not in S[st_det]:
                continue
            s_st = S[st_det][key]
            a, b = fr(s_rf), fs(s_st)
            fused = np.maximum(a, b) + 1e-6 * np.minimum(a, b)  # desempate
            S[hname][key] = np.where(np.isinf(s_rf) | np.isinf(s_st),
                                     np.inf, fused)
        single.append(hname)

    # ---------------- limiares ----------------
    def thetas_for(det: str, bn: str, qs) -> dict:
        ben = finite_benign(benign[bn], S[det][bn])
        return {q: float(np.quantile(ben, q)) for q in qs}

    TH: dict = {}
    for det in single:
        TH[det] = {bn: thetas_for(det, bn, sorted(set(Q_GRID)))
                   for bn in ("road_ben_ind", "hcrl_ben_hold")}

    rpt: dict = {
        "window_s": WINDOW_S, "features": args.features,
        "random_state": RANDOM_STATE,
        "q_grid": Q_GRID, "block_windows": BLOCK_WINDOWS, "n_boot": N_BOOT,
        "mad_floor": MAD_FLOOR,
        "thresholds": {det: {bn: {f"q{q}": TH[det][bn][q] for q in Q_OPER}
                             for bn in TH[det]} for det in single},
        "benign_fpr": {}, "results": {}}
    # limiar do estatístico em quadros (MAD da frequência no piso: θ·1e-6)
    rpt["stat_theta_in_frames"] = {
        det: {bn: {f"q{q}": TH[det][bn][q] * MAD_FLOOR for q in Q_OPER}
              for bn in TH[det]} for det in STAT_DETS}

    for det in single + list(k for k, v in HYBRIDS.items() if v[2] == "or"):
        rpt["benign_fpr"][det] = {}
        for bn in benign:
            cal = "hcrl_ben_hold" if bn.startswith("hcrl") else "road_ben_ind"
            ent = {}
            for q in Q_OPER:
                if det in HYBRIDS and HYBRIDS[det][2] == "or":
                    r, s = HYBRIDS[det][:2]
                    a = ((S[r][bn] > TH[r][cal][q])
                         | (S[s][bn] > TH[s][cal][q]))
                else:
                    a = S[det][bn] > TH[det][cal][q]
                a = a[~benign[bn]["label_unknown"].to_numpy()]
                ent[f"native_q{q}"] = float(a.mean())
            rpt["benign_fpr"][det][bn] = ent

    # ---------------- avaliação por conjunto ----------------
    all_dets = single + [k for k, v in HYBRIDS.items() if v[2] == "or"]
    for sn, (cal, foreign, caps_d, by_var) in sets.items():
        if by_var:
            units: dict = {}
            for cn in caps_d:
                var, masq = road_variant(cn)
                units.setdefault(var + ("_masquerade" if masq else ""),
                                 []).append(cn)
        else:
            units = {cn: [cn] for cn in caps_d}
        capobj = {cn: Capture(cn, *caps_d[cn]) for cn in caps_d}
        for det in all_dets:
            if sn in ("road_all", "hcrl_full") and det not in STAT_DETS:
                continue
            is_or = det in HYBRIDS and HYBRIDS[det][2] == "or"
            comps = HYBRIDS[det][:2] if is_or else (det,)
            th_named = {}
            for q in Q_OPER:
                th_named[f"native_q{q}"] = {c: TH[c][cal][q] for c in comps}
                th_named[f"foreign_q{q}"] = {c: TH[c][foreign][q]
                                             for c in comps}
            res = {}
            for un, cns in units.items():
                cl = [capobj[c] for c in cns]

                def alert_fn(i, key, cns=cns):
                    th = ({c: TH[c][cal][key[1]] for c in comps}
                          if isinstance(key, tuple) else th_named[key])
                    a = None
                    for c in comps:
                        x = S[c][(cns[i], sn)] > th[c]
                        a = x if a is None else (a | x)
                    return a

                scores = (None if is_or
                          else [S[det][(c, sn)] for c in cns])
                ben_cal = (None if is_or else
                           finite_benign(benign[cal], S[det][cal]))
                res[un] = evaluate_unit(cl, alert_fn, scores, ben_cal,
                                        th_named, rng)
            rpt["results"].setdefault(det, {})[sn] = res
        print(f"avaliado {sn} {time.time() - t0:.0f}s", flush=True)

    rpt["elapsed_s"] = time.time() - t0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"reanalise_e1_{args.features}.json"
    with open(out, "w") as f:
        json.dump(rpt, f, indent=1, ensure_ascii=False)
    print(f"Salvo em {out}")
    print_summary(rpt)


def print_summary(rpt: dict) -> None:
    def fmt(x):
        return "  -  " if x is None else f"{x:.3f}"
    for sn in ("hcrl_test", "road_test", "hcrl_full", "road_all"):
        print(f"\n===== {sn}: recall / FP_other @ native q0.999 | "
              f"FP_other@recall0.95 (oráculo) | AUC_other =====")
        for det, by in rpt["results"].items():
            if sn not in by:
                continue
            print(f"-- {det}")
            for un, r in by[sn].items():
                o = r["operating"]["native_q0.999"]
                fr = r.get("fixed_recall_oracle") or r.get(
                    "fixed_recall_grid")
                f95 = fr["0.95"]["fp_other"] if fr and fr["0.95"] else None
                print(f"   {un:38s} {fmt(o['recall'])} / "
                      f"{fmt(o['fp_other'])} | {fmt(f95)} | "
                      f"{fmt(r.get('auc_other'))}")


if __name__ == "__main__":
    main()
