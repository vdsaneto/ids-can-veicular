#!/usr/bin/env python3
"""E5 — Análise das execuções ao vivo registradas por `e5_live.py`.

Sobre o registro de cada avaliação (passo 0,1 s, janela 1 s), aplica os
detectores e as regras de fusão depois da execução:

  rf               probabilidade do RF do artefato (treinado no ROAD)
  stat4_uni        max-|z| de 4 features, frequência unilateral (D43)
  stat4_bi         idem, bilateral
  stat6_bi         bilateral de 6 features (componente do OU original)
  stat4_rate_cal   calibração por feature (D73), intervalos só para baixo
  hyb_or_bi        ID desconhecido | rf | stat6_bi  (regra da Fase 2 original)
  hyb_or_uni4      ID desconhecido | rf | stat4_uni
  hyb_maxcal_uni4  max(ECDF_rf, ECDF_stat4_uni) > θ  (fusão da E1)

Todos alertam em ID desconhecido. Limiares: quantis q do escore nas
execuções de calibração (só benigno, mesmo regime de streaming). Para os
detectores que precisam de uma referência benigna (stat4_rate_cal e as ECDFs
da fusão), a referência é a primeira metade da calibração e o θ é tirado da
segunda metade. Duas calibrações: `basic_short_0_150` (principal; disjunta do
treino do RF e do fundo dos ataques) e `extended_short_0_60` (a da Fase 2
original; captura que está no treino do RF e no perfil).

Persistência k: um par (avaliação, ID) só alerta se o escore passou de θ nas
k últimas avaliações daquele ID (k = 1 é a regra sem persistência).

Métricas por execução de ataque (alvo = ID atacado; em DoS/fuzzing, qualquer
ID injetado):
  detected / latência   primeiro alerta no alvo em [início, fim + 1 s]
  fase                  posição do início do ataque dentro do passo da
                        pontuadora; latência = (1 − fase)·passo + m·passo
  sustentação           fração das avaliações com janela inteira dentro do
                        ataque em que o alvo alerta
  FP_other              fração dos pares (avaliação, ID não injetado) em
                        alerta em [início, fim + 1 s]; e nº de IDs distintos
  fundo                 alertas por segundo antes do ataque (benigno puro)

Intervalos: Clopper-Pearson para a taxa de detecção; bootstrap percentil
sobre as execuções (reamostragem das repetições) para médias.

Execução: .venv/bin/python -I src/realtime/e5_analyze.py
Saída:    notebooks/output/e5_fase2.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from detection.baseline import (EXTENDED_FEATURES, SCORE_FEATURES,  # noqa: E402
                                max_deviation)
from detection.stat_cal import CalibratedMax  # noqa: E402
from detection.fusion import ECDF  # noqa: E402
from realtime.e5_live import LIVE, STRIDE_S, load_detector  # noqa: E402

DET = load_detector()

OUT = ROOT / "notebooks" / "output" / "e5_fase2.json"
QS = [0.99, 0.999, 0.9999]
KS = [1, 2, 3]
GRACE_S = 1.0
N_BOOT = 2000
SEED = 2026
SINGLE = ["rf", "stat4_uni", "stat4_bi", "stat6_bi", "stat4_rate_cal",
          "hyb_maxcal_uni4"]
OR_RULES = {"hyb_or_bi": ("rf", "stat6_bi"),
            "hyb_or_uni4": ("rf", "stat4_uni")}
DETS = SINGLE + list(OR_RULES)


def stat(df, feats, direction):
    s = max_deviation({f: df[f"z_{f}"].to_numpy() for f in feats}, direction)
    return np.where(df["unknown_id"].to_numpy(), np.inf, s)


# ECDF da fusão: a de `detection.fusion` (fração estritamente abaixo, D81).
# A versão anterior (≤) empatava o topo benigno discreto do stat4_uni com
# escores acima de todo o benigno.


class Scorer:
    """Escores de todos os detectores simples, com referências tiradas da
    primeira metade de uma calibração."""

    def __init__(self, ref: pd.DataFrame):
        r = ref.assign(label_unknown=False)
        self.cal = CalibratedMax(r, SCORE_FEATURES, "rate_upper")
        base = self.base(r)
        self.e_rf = ECDF(base["rf"])
        self.e_st = ECDF(base["stat4_uni"])

    @staticmethod
    def base(df):
        rf = np.where(df["unknown_id"], np.inf, df["rf_proba"].fillna(0.0))
        return {"rf": rf,
                "stat4_uni": stat(df, SCORE_FEATURES, "freq_upper"),
                "stat4_bi": stat(df, SCORE_FEATURES, "bilateral"),
                "stat6_bi": stat(df, EXTENDED_FEATURES, "bilateral")}

    def __call__(self, df):
        s = self.base(df)
        s["stat4_rate_cal"] = self.cal(df.assign(label_unknown=False))
        a, b = self.e_rf(s["rf"]), self.e_st(s["stat4_uni"])
        fused = np.maximum(a, b) + 1e-6 * np.minimum(a, b)
        s["hyb_maxcal_uni4"] = np.where(
            np.isinf(s["rf"]) | np.isinf(s["stat4_uni"]), np.inf, fused)
        return s


# O ROAD tem o ID 0xFFF, que não cabe em 11 bits: no replay por SocketCAN ele
# chega como 0x7FF (máscara CAN_SFF_MASK), fora do perfil, e dispararia a
# regra de ID desconhecido a cada avaliação. Os z e o RF dessas linhas são
# recalculados com o perfil do 0xFFF (as features registradas não dependem
# do ID).
ALIAS = {0x7FF: 0xFFF}


def fix_alias(df: pd.DataFrame, det, keep=None) -> pd.DataFrame:
    """`keep`: máscara de linhas que não devem ser corrigidas (janela de um
    ataque que injetou o próprio 0x7FF)."""
    for live, orig in ALIAS.items():
        m = (df["arb_id"] == live).to_numpy()
        if keep is not None:
            m &= ~keep
        if not m.any() or live in det._known or orig not in det._known:
            continue
        df = df.copy()
        z = np.column_stack([
            (df.loc[m, f].to_numpy() - det._med[f][orig]) / det._mad[f][orig]
            for f in det.features])
        for j, f in enumerate(det.features):
            df.loc[m, f"z_{f}"] = z[:, j]
        df.loc[m, "rf_proba"] = det.rf.predict_proba(np.nan_to_num(z))[:, 1]
        df.loc[m, "unknown_id"] = False
        df.loc[m, "arb_id"] = orig
    return df


def valid_rows(df, meta):
    """Avaliações com a janela inteira dentro do fundo reproduzido."""
    t_end = meta["t_play_mono"] + meta["_bg_dur"] - 0.05
    df = df[df["t"] <= t_end].reset_index(drop=True)
    keep = None
    if set(meta.get("injected_ids") or []) & set(ALIAS):
        t = df["t"].to_numpy()
        keep = ((t >= meta["attack_first_mono"])
                & (t <= meta["attack_last_mono"] + GRACE_S))
    return fix_alias(df, DET, keep)


def prev_index(df) -> np.ndarray:
    """Para cada linha, a linha do mesmo ID na avaliação imediatamente
    anterior (−1 se o ID não estava na janela anterior)."""
    tick = np.round((df["t"].to_numpy() - df["t"].min()) / STRIDE_S
                    ).astype(np.int64)
    aid = df["arb_id"].to_numpy().astype(np.int64)
    key = aid * 10_000_000 + tick
    pos = pd.Series(np.arange(len(df)), index=key)
    pos = pos[~pos.index.duplicated()]
    prev = pos.reindex(key - 1).to_numpy()
    return np.where(np.isnan(prev), -1, prev).astype(np.int64)


def persist(prev: np.ndarray, exc: np.ndarray, k: int) -> np.ndarray:
    """Alerta só se as k últimas avaliações consecutivas do mesmo ID
    excederam θ."""
    out = exc.copy()
    j = np.arange(len(exc))
    for _ in range(k - 1):
        j = np.where(j >= 0, prev[np.maximum(j, 0)], -1)
        out &= (j >= 0) & exc[np.maximum(j, 0)]
    return out


def alerts(S, TH, det, q):
    if det in OR_RULES:
        a, b = OR_RULES[det]
        return (S[a] > TH[a][q]) | (S[b] > TH[b][q])
    return S[det] > TH[det][q]


def cp(k, n, a=0.05):
    lo = beta.ppf(a / 2, k, n - k + 1) if k else 0.0
    hi = beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return [float(lo), float(hi)]


def boot_mean(x, rng):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if len(x) == 0:
        return {"mean": None, "ci95": None, "n": 0}
    b = rng.choice(x, (N_BOOT, len(x))).mean(axis=1)
    return {"mean": float(x.mean()),
            "ci95": [float(np.quantile(b, .025)), float(np.quantile(b, .975))],
            "n": int(len(x))}


def load_runs():
    runs = []
    for js in sorted(LIVE.glob("att_*.json")):
        meta = json.loads(js.read_text())
        meta["_bg_dur"] = meta["bg_duration_s"]
        df = pd.read_parquet(js.with_suffix(".parquet"))
        runs.append((meta, valid_rows(df, meta)))
    return runs


def run_metrics(meta, df, alert: np.ndarray) -> dict:
    t = df["t"].to_numpy()
    aid = df["arb_id"].to_numpy()
    t0, t1 = meta["attack_first_mono"], meta["attack_last_mono"]
    inj = set(meta["injected_ids"])
    is_tgt = np.isin(aid, list(inj))
    in_att = (t >= t0) & (t <= t1 + GRACE_S)
    tg = alert & is_tgt & in_att
    first = t[tg].min() if tg.any() else None
    ticks = np.array(meta["tick_times"])
    prev = ticks[ticks <= t0]
    phase = ((t0 - prev.max()) / STRIDE_S) if len(prev) else None
    full = (t >= t0 + 1.0) & (t <= t1)
    full_ticks = np.unique(t[full])
    sus = (len(np.unique(t[tg & full])) / len(full_ticks)
           if len(full_ticks) else None)
    oth = in_att & ~is_tgt
    pre = t < t0
    pre_dur = (t0 - meta["t_play_mono"] - 1.0)
    lat = (first - t0) if first is not None else None
    return {
        "detected": first is not None,
        "latency_s": lat,
        "phase": phase,
        "extra_ticks": (int(round((lat - (1 - phase) * STRIDE_S) / STRIDE_S))
                        if lat is not None and phase is not None else None),
        "sustain": sus,
        "fp_other_pairs": float(alert[oth].mean()) if oth.any() else None,
        "fp_other_ids": int(len(np.unique(aid[alert & oth]))),
        "bg_alerts": int(alert[pre].sum()),
        "bg_pairs": int(pre.sum()),
        "bg_alerts_per_s": float(alert[pre].sum() / pre_dur),
        "bg_ids": [int(x) for x in aid[alert & pre]],
    }


def main() -> None:
    rng = np.random.default_rng(SEED)
    calibs = {}
    for js in sorted(LIVE.glob("calib_*.json")):
        meta = json.loads(js.read_text())
        meta["_bg_dur"] = meta["duration_s"]
        df = valid_rows(pd.read_parquet(js.with_suffix(".parquet")), meta)
        calibs[meta["name"]] = (meta, df)
    runs = load_runs()
    rpt = {"stride_s": STRIDE_S, "grace_s": GRACE_S, "quantiles": QS,
           "persistence_k": KS, "calibrations": {}, "runs_sanity": [],
           "results": {}}
    for meta, df in runs:
        rpt["runs_sanity"].append({
            "run": f"{meta['condition']}_r{meta['rep']:02d}",
            "recv": meta["n_frames_received"],
            "expected": meta["n_frames_expected"],
            "rx_dropped": meta["kernel_delta"]["rx_dropped"],
            "eval_ms_p99": meta["eval_ms_p99"],
            "tick_gap_ms_max": meta["tick_gap_ms_max"],
            "inject_late_ms_p99": meta["inject_late_ms_p99"],
            "phase_bg_offset_s": meta["bg_offset_s"]})

    for cname, (cmeta, cdf) in calibs.items():
        half = cdf["t"] < cdf["t"].median()
        sc = Scorer(cdf[half])
        Sc_ref = sc(cdf[~half])
        Sc_all = sc(cdf)
        TH = {}
        for det in SINGLE:
            src = Sc_ref if det in ("stat4_rate_cal", "hyb_maxcal_uni4") \
                else Sc_all
            x = src[det][np.isfinite(src[det])]
            TH[det] = {q: float(np.quantile(x, q)) for q in QS}
        rpt["calibrations"][cname] = {
            "n_pairs": int(len(cdf)), "n_ticks": int(cdf["t"].nunique()),
            "frames": [cmeta["n_frames_received"], cmeta["n_frames_expected"]],
            "theta": {d: {f"q{q}": v for q, v in TH[d].items()}
                      for d in TH},
            "stat_theta_frames": {d: {f"q{q}": TH[d][q] * 1e-6 for q in QS}
                                  for d in ("stat4_uni", "stat4_bi",
                                            "stat6_bi")}}
        res = {}
        scored = [(m, d, sc(d), prev_index(d)) for m, d in runs]
        for det in DETS:
            for q in QS:
                for k in KS:
                    key = f"{det}|q{q}|k{k}"
                    per = {}
                    for m, d, S, pv in scored:
                        a = persist(pv, alerts(S, TH, det, q), k)
                        r = run_metrics(m, d, a)
                        r["_bgid"] = r.pop("bg_ids")
                        per.setdefault(m["condition"], []).append(r)
                    res[key] = {c: summarize(v, rng) for c, v in per.items()}
        rpt["results"][cname] = res
        print(f"calibração {cname} pronta", flush=True)

    OUT.write_text(json.dumps(rpt, indent=1, ensure_ascii=False))
    print(f"Salvo em {OUT}")


def summarize(rs: list, rng) -> dict:
    n = len(rs)
    k = sum(r["detected"] for r in rs)
    lats = [r["latency_s"] for r in rs if r["latency_s"] is not None]
    bgid = pd.Series([i for r in rs for i in r["_bgid"]], dtype=int)
    top = bgid.value_counts().head(8)
    bg_s = sum(r["bg_alerts"] for r in rs)
    return {
        "n_runs": n, "detected": k, "detect_rate_ci95": cp(k, n),
        "latency_s": {
            "median": float(np.median(lats)) if lats else None,
            "p90": float(np.quantile(lats, .9)) if lats else None,
            "max": float(max(lats)) if lats else None,
            "values": [round(x, 4) for x in lats]},
        "phase": [round(r["phase"], 3) if r["phase"] is not None else None
                  for r in rs],
        "extra_ticks": [r["extra_ticks"] for r in rs],
        "sustain": boot_mean([r["sustain"] for r in rs], rng),
        "fp_other_pairs": boot_mean([r["fp_other_pairs"] for r in rs], rng),
        "fp_other_ids": boot_mean([r["fp_other_ids"] for r in rs], rng),
        "bg_alerts_per_s": boot_mean([r["bg_alerts_per_s"] for r in rs], rng),
        "bg_pair_rate": (bg_s / sum(r["bg_pairs"] for r in rs)
                         if rs else None),
        "bg_top_ids": {f"0x{int(i):03X}": int(c) for i, c in top.items()},
        "bg_alerts_total": int(bg_s),
    }


if __name__ == "__main__":
    main()
