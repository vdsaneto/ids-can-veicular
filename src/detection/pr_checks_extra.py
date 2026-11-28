#!/usr/bin/env python3
"""PR — Verificações complementares da pré-revisão (docs/19).

Mesmos itens e detectores do `ec_final.py` (semente 42 do RF), θ e ECDFs na
calibração inteira (protocolo da EC). Por unidade agregada:

E1. Regra de ID desconhecido: fração dos pares atacados com ID fora do
    perfil (escore +inf em todo detector) e recall só nos pares atacados de
    ID conhecido.
E2. Regra em OU (rf | stat4_uni), ausente da EC: com cada componente em
    q0,999 (orçamento de FPR ~2x) e em q0,9995 (orçamento igual ao da
    fusão), contra a fusão por máximo calibrado.
E3. Fusão com a ECDF antiga (fração <= s, D81): recall, para conferir os
    números "antes" da docs/18 §2 na semente 42; massa do topo benigno do
    stat4_uni e máximo benigno do RF na calibração.

Execução (da raiz): .venv/bin/python -I src/detection/pr_checks_extra.py
Saída: notebooks/output/pr_checks_extra.json
"""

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

from detection import ec_final as EC  # noqa: E402
from detection.baseline import (EXTENDED_FEATURES,  # noqa: E402
                                SCORE_FEATURES, build_profile, score)
from detection.ml import (FEAT, OUT_DIR, ROAD_ATTACK_TRAIN,  # noqa: E402
                          prepare_data)
from detection.reanalysis import ECDF as ECDF_LE  # noqa: E402
from detection.stat_cal import CalibratedMax  # noqa: E402

SEED = 42
DETS = ["stat4_uni", "stat4_rate_cal", "rf", "hyb_maxcal_uni4"]


def theta(sc, q):
    return float(np.quantile(sc[np.isfinite(sc)], q))


def mean_rate(items, alerts, g, sub=None):
    v = []
    for it, a in zip(items, alerts):
        m = getattr(it, g)
        if sub is not None:
            m = m & sub(it)
        if m.any():
            v.append(float(a[m].mean()))
    return float(np.mean(v)) if v else None


def pooled(items, alerts, sub):
    n = sum(int((it.pos & sub(it)).sum()) for it in items)
    k = sum(int(a[it.pos & sub(it)].sum()) for it, a in zip(items, alerts))
    return (k / n if n else None), n


def analyse(cal, units) -> dict:
    out = {}
    get = {d: EC.getter(d, "rf", cal) for d in DETS}
    th = {d: theta(get[d](cal), 0.999) for d in DETS}
    rf_c, st_c = cal.s["rf"], cal.s["stat4_uni"]
    # E3: fusão antiga (<=)
    e_rf = ECDF_LE(rf_c[np.isfinite(rf_c)])
    e_st = ECDF_LE(st_c[np.isfinite(st_c)])

    def old(it):
        a, b = e_rf(it.s["rf"]), e_st(it.s["stat4_uni"])
        return np.where(np.isinf(it.s["rf"]) | np.isinf(it.s["stat4_uni"]),
                        np.inf, np.maximum(a, b) + 1e-6 * np.minimum(a, b))
    th_old = theta(old(cal), 0.999)
    fin = st_c[np.isfinite(st_c)]
    out["calibration"] = {
        "stat4_uni_top_value": float(fin.max()),
        "stat4_uni_top_mass": float((fin == fin.max()).mean()),
        "rf_max_benign": float(rf_c[np.isfinite(rf_c)].max()),
        "theta_q0.999": th, "theta_old_fusion": th_old,
        "or_fpr_q0.999": float(((rf_c > th["rf"])
                                | (st_c > th["stat4_uni"])).mean()),
        "fusion_fpr_q0.999": float((get["hyb_maxcal_uni4"](cal)
                                    > th["hyb_maxcal_uni4"]).mean())}
    th5 = {d: theta(cal.s[d], 0.9995) for d in ("rf", "stat4_uni")}
    out["calibration"]["or_fpr_q0.9995"] = float(
        ((rf_c > th5["rf"]) | (st_c > th5["stat4_uni"])).mean())
    out["units"] = {}
    known = lambda it: ~it.unknown  # noqa: E731
    for un, its in units.items():
        e = {"n_pos": int(sum(it.pos.sum() for it in its)),
             "n_pos_unknown_id": int(sum((it.pos & it.unknown).sum()
                                         for it in its))}
        e["unknown_share"] = (e["n_pos_unknown_id"] / e["n_pos"]
                              if e["n_pos"] else None)
        al = {d: [get[d](it) > th[d] for it in its] for d in DETS}
        al["hyb_or_uni4_q0.999"] = [a | b for a, b in
                                    zip(al["rf"], al["stat4_uni"])]
        al["hyb_or_uni4_q0.9995"] = [
            (it.s["rf"] > th5["rf"]) | (it.s["stat4_uni"] > th5["stat4_uni"])
            for it in its]
        al["hyb_maxcal_uni4_old_ecdf"] = [old(it) > th_old for it in its]
        e["detectors"] = {}
        for d, a in al.items():
            rk, nk = pooled(its, a, known)
            e["detectors"][d] = {
                "recall": mean_rate(its, a, "pos"),
                "fp_other": mean_rate(its, a, "oth"),
                "fpr_out": mean_rate(its, a, "out"),
                "recall_known_id_mean": mean_rate(its, a, "pos", known),
                "recall_known_id_pooled": rk, "n_pos_known_id": nk}
        # pares que o RF pega e a fusão antiga perde
        e["rf_alerts_lost_by_old_fusion"] = int(sum(
            (a[it.pos] & ~o[it.pos]).sum() for it, a, o in
            zip(its, al["rf"], al["hyb_maxcal_uni4_old_ecdf"])))
        out["units"][un] = e
    return out


def main() -> None:
    t0 = time.time()
    rpt: dict = {"seed": SEED, "targets": {}}
    out = OUT_DIR / "pr_checks_extra.json"

    def save():
        rpt["elapsed_s"] = time.time() - t0
        out.write_text(json.dumps(rpt, indent=1, ensure_ascii=False))

    d = prepare_data(FEAT / "w1s_abs")
    rc = {"road": CalibratedMax(d.road_train_ben, SCORE_FEATURES,
                                "rate_upper"),
          "hcrl": CalibratedMax(d.hcrl_ben_train, SCORE_FEATURES,
                                "rate_upper")}
    road = {cn: EC.Item(df, bus, rc["road"])
            for cn, (df, bus) in d.road_atk_test.items()}
    hcrl = {cn: EC.Item(df, bus, rc["hcrl"])
            for cn, (df, bus) in d.hcrl_atk_test.items()}
    ru = {u: [road[c] for c in cs]
          for u, cs in EC.road_units(list(road)).items()
          if u in ("_fabricacao", "_masquerade", "fuzzing",
                   "max_engine_coolant_temp")}
    hu = {cn: [it] for cn, it in hcrl.items()}
    hu["_all"] = list(hcrl.values())
    T = {"road": dict(cal=EC.Item(d.road_ben_ind, None, rc["road"]),
                      units=ru),
         "hcrl": dict(cal=EC.Item(d.hcrl_ben_hold, None, rc["hcrl"]),
                      units=hu)}
    XY = {"road": EC.train_xy(pd.concat(
              [d.road_train_ben] + [d.road_atk[n][0]
                                    for n in ROAD_ATTACK_TRAIN],
              ignore_index=True)),
          "hcrl": EC.train_xy(pd.concat([d.hcrl_ben_train] + d.hcrl_tr_rows,
                                        ignore_index=True))}
    del d
    from detection import eval_mirgu as M
    prof_rows, _ = M.load(M.PROFILE)
    profile = build_profile([prof_rows], EXTENDED_FEATURES)
    rcm = CalibratedMax(score(prof_rows, profile, EXTENDED_FEATURES),
                        SCORE_FEATURES, "rate_upper")
    mu: dict = {"real": [], "masquerade": []}
    for rel in sorted(str(p.relative_to(M.WDIR).with_suffix(""))
                      for p in M.WDIR.glob("Attack/**/*.parquet")
                      if not p.stem.endswith("__bus")):
        if rel in M.EXCLUDE or rel.startswith("Attack/Suspension"):
            continue
        df, bus = M.load(rel)
        mu["masquerade" if "Masquerade" in rel else "real"].append(
            EC.Item(score(df, profile, EXTENDED_FEATURES), bus, rcm))
    T["mirgu"] = dict(cal=EC.Item(score(M.load(M.CALIB)[0], profile,
                                        EXTENDED_FEATURES), None, rcm),
                      units=mu)
    for src, tgts in {"road": ["road", "mirgu"], "hcrl": ["hcrl"]}.items():
        m = EC.fit_rf(*XY[src], SEED)
        for tn in tgts:
            seen = set()
            for it in [T[tn]["cal"]] + [i for its in T[tn]["units"].values()
                                        for i in its]:
                if id(it) not in seen:
                    seen.add(id(it))
                    it.add_rf("rf", m)
        del m
    for tn, t in T.items():
        rpt["targets"][tn] = analyse(t["cal"], t["units"])
        print(f"avaliado {tn} {time.time() - t0:.0f}s", flush=True)
    save()
    del T, road, hcrl

    from detection import eval_ctt as E
    man = pd.read_csv(E.MAN)
    man["kind"] = man["file"].map(E.kind)
    distinct = man.drop_duplicates("md5").set_index("md5")
    vehicles = [v[0] for v in E.VEHICLES.values()]
    P = {v: E.VehicleProfile(v, man) for v in vehicles}
    XY = {}
    for v in vehicles:
        tr = man[(man["set"] == E.KNOWN_SET[v]) & (man["subset"] == "train_01")
                 & (man["kind"] == "attack")]
        rows = [P[v].scored(m)[0] for m in tr["md5"]]
        XY[v] = EC.train_xy(pd.concat(rows + [P[v].prof_rows],
                                      ignore_index=True))
        del rows
    for h in vehicles:
        rc_h = CalibratedMax(P[h].prof_rows, SCORE_FEATURES, "rate_upper")
        cal = EC.Item(P[h].cal, None, rc_h)
        files = list(distinct[(distinct["vehicle"] == h)
                              & (distinct["kind"] == "attack")].index)
        items = {m: EC.Item(*P[h].scored(m), rc_h) for m in files}
        X = np.vstack([XY[v][0] for v in vehicles if v != h])
        y = np.concatenate([XY[v][1] for v in vehicles if v != h])
        mdl = EC.fit_rf(X, y, SEED)
        for it in [cal, *items.values()]:
            it.add_rf("rf", mdl)
        del mdl, X, y
        units = {"_all": list(items.values())}
        for m in files:
            t = E.attack_type(distinct.loc[m, "file"])
            if t in ("rpm-accessory", "DoS", "fuzzing"):
                units.setdefault("type:" + t, []).append(items[m])
        rpt["targets"][f"ctt_{h}"] = analyse(cal, units)
        print(f"avaliado ctt_{h} {time.time() - t0:.0f}s", flush=True)
        save()
        del items, cal
    print(f"Salvo em {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
