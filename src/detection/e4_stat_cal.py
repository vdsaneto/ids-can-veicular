#!/usr/bin/env python3
"""Etapa 11 / E4 — Estatístico com calibração por feature (D72).

Hipótese saída da interpretabilidade do RF (`e4_rf_interp.json`): os pares
que só o RF pega têm desvio de frequência de 1 quadro (abaixo do θ) e
desvios de dezenas a centenas de MADs no intervalo entre quadros, que o
max-|z| não vê porque o θ está na escala do piso do MAD (1e6). Se for isso,
um detector só-benigno que calibra cada feature separadamente
(`stat_cal.CalibratedMax`) recupera esses pares sem supervisão.

Detectores: stat4_uni e stat4_rate (referência, max-|z|) e as versões
calibradas stat4_uni_cal, stat4_rate_cal, stat6_uni_cal. ECDF por feature no
benigno de perfil; θ no benigno de calibração (o mesmo da E1/E3).

Avaliação:
  ROAD e HCRL — protocolo da E1 (`e4_models.make_evaluator`); a ECDF é a do
                próprio conjunto (ROAD: road_train_ben; HCRL:
                hcrl_ben_train).
  ctt         — cada veículo com o próprio perfil e θ (como no lovo da E3:
                todos os arquivos de ataque distintos do veículo), média por
                arquivo; AUC_other agregada; recall por tipo de ataque.

Execução (da raiz): .venv/bin/python -I src/detection/e4_stat_cal.py
                    [--features w1s_abs]
Saída: notebooks/output/e4_stat_cal.json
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

from detection.baseline import EXTENDED_FEATURES, SCORE_FEATURES  # noqa: E402
from detection.e4_models import make_evaluator  # noqa: E402
from detection.evaluate import compute_auc  # noqa: E402
from detection.ml import FEAT, OUT_DIR, prepare_data  # noqa: E402
from detection.reanalysis import STAT_DETS, Capture, stat_score  # noqa: E402
from detection.stat_cal import CalibratedMax  # noqa: E402

Q_OPER = [0.99, 0.999]
CAL_DETS = {"stat4_uni_cal": (SCORE_FEATURES, "freq_upper"),
            "stat4_rate_cal": (SCORE_FEATURES, "rate_upper"),
            "stat6_uni_cal": (EXTENDED_FEATURES, "freq_upper")}
REF_DETS = ["stat4_uni", "stat4_rate"]


def scorer(det: str, ref: pd.DataFrame):
    if det in CAL_DETS:
        return CalibratedMax(ref, *CAL_DETS[det])
    return lambda df: stat_score(df, *STAT_DETS[det])


def ctt_eval(rng) -> dict:
    from detection import eval_ctt as E
    man = pd.read_csv(E.MAN)
    man["kind"] = man["file"].map(E.kind)
    ftype = man.drop_duplicates("md5").set_index("md5")["file"].map(
        E.attack_type)
    out = {}
    for v in [x[0] for x in E.VEHICLES.values()]:
        P = E.VehicleProfile(v, man)
        md5s = list(man[(man["vehicle"] == v) & (man["kind"] == "attack")][
            "md5"].unique())
        caps = {m: P.scored(m) for m in md5s}
        out[v] = {}
        for det in REF_DETS + list(CAL_DETS):
            sc = scorer(det, P.prof_rows)
            cal = P.cal[~P.cal["label_unknown"]]
            s_cal = sc(cal)
            s_cal = s_cal[np.isfinite(s_cal)]
            th = {q: float(np.quantile(s_cal, q)) for q in Q_OPER}
            per, pos, oth, by_t = [], [], [], {}
            for m, (df, bus) in caps.items():
                c = Capture(m, df, bus)
                s = sc(df)
                a = {q: s > th[q] for q in Q_OPER}
                per.append({q: c.rates(a[q]) for q in Q_OPER})
                pos.append(s[c.keep][c.pos])
                oth.append(s[c.keep][c.oth])
                r = c.rates(a[0.999])["recall"]
                if r is not None:
                    by_t.setdefault(ftype[m], []).append(r)
            ent = {"n_files": len(caps), "theta": {f"q{q}": th[q]
                                                    for q in Q_OPER},
                   "operating": {}}
            for q in Q_OPER:
                ent["operating"][f"q{q}"] = {
                    k: float(np.mean([p[q][k] for p in per
                                      if p[q][k] is not None]))
                    for k in ("recall", "fp_other", "fpr_out")}
            ent["calibration_fpr"] = {f"q{q}": float((s_cal > th[q]).mean())
                                      for q in Q_OPER}
            ent["auc_other"] = compute_auc(np.concatenate(pos),
                                           np.concatenate(oth))
            ent["recall_q0.999_by_attack_type"] = {
                t: float(np.mean(x)) for t, x in sorted(by_t.items())}
            out[v][det] = ent
            o = ent["operating"]["q0.999"]
            print(f"ctt {v:9s} {det:15s} rec={o['recall']:.3f} "
                  f"fpo={o['fp_other']:.4f} fpr_out={o['fpr_out']:.4f} "
                  f"auc={ent['auc_other']:.4f}", flush=True)
        del caps, P
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="w1s_abs")
    args = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(42)
    d = prepare_data(FEAT / args.features)
    evaluate = make_evaluator(d)
    rpt: dict = {"features": args.features, "q_oper": Q_OPER,
                 "cal_dets": {k: [v[0], v[1]] for k, v in CAL_DETS.items()},
                 "road_hcrl": {}}
    for det in REF_DETS + list(CAL_DETS):
        for src, ref in (("road", d.road_train_ben),
                         ("hcrl", d.hcrl_ben_train)):
            if det in REF_DETS and src == "hcrl":
                continue  # max-|z| não depende da referência
            name = det if det in REF_DETS else f"{det}_{src}"
            rpt["road_hcrl"][name] = evaluate(scorer(det, ref), rng)
            r = rpt["road_hcrl"][name]["results"]
            print(name, {u: round(e["operating"]["native_q0.999"]["recall"]
                                  or 0, 3)
                         for sn in r for u, e in r[sn].items()}, flush=True)
    del d
    rpt["ctt"] = ctt_eval(rng)
    rpt["elapsed_s"] = time.time() - t0
    out = OUT_DIR / "e4_stat_cal.json"
    out.write_text(json.dumps(rpt, indent=1, ensure_ascii=False))
    print(f"Salvo em {out}")


if __name__ == "__main__":
    main()
