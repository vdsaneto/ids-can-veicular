#!/usr/bin/env python3
"""PR — Verificações pequenas da pré-revisão (docs/11, PR, passo 4; docs/19).

Não altera o `ec_final.json`. Reusa os itens e detectores do `ec_final.py`
(semente 42 do RF) e mede:

A. Calibração fora da amostra. O benigno de calibração é dividido em duas
   metades por blocos alternados de 10 janelas (A, B), nas duas ordens:
     `half`   θ (e ECDFs da fusão) só na metade A, como o protocolo da EC
              numa amostra menor; FPR medida na metade B (fora da amostra);
     `split`  só fusões: ECDFs na metade A e θ na metade B (como na E5).
   Para cada modo: θ, FPR fora da amostra, recall e FP_other das unidades
   agregadas, e o recall na injeção mínima. `full` repete a EC (controle).
B. ctt: arquivos de ataque cuja base benigna (D62) é um arquivo benigno do
   perfil/calibração do próprio veículo; `_all` com e sem eles.
C. Injeção mínima: pares atacados na faixa, separados por z_freq (1 ou 2
   quadros), e, no ctt, pares atacados com 1–2 quadros acima da mediana do
   perfil em IDs com MAD da frequência acima do piso (fora da faixa).
D. Tamanho do benigno de calibração (pares finitos) por conjunto.

Execução (da raiz): .venv/bin/python -I src/detection/pr_checks.py
Saída: notebooks/output/pr_checks.json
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
from detection.baseline import MAD_FLOOR, SCORE_FEATURES  # noqa: E402
from detection.fusion import MaxCalFusion  # noqa: E402
from detection.ml import (FEAT, OUT_DIR, ROAD_ATTACK_TRAIN,  # noqa: E402
                          prepare_data)
from detection.stat_cal import CalibratedMax  # noqa: E402

SEED = 42
QS = [0.99, 0.999]
BLOCK = 10


def halves(df: pd.DataFrame) -> np.ndarray:
    d = df[~df["label_unknown"].to_numpy()]
    return ((d["win"].to_numpy() // BLOCK) % 2).astype(bool)


def rates(items, ss, th) -> dict:
    out = {}
    for k, g in (("recall", "pos"), ("fp_other", "oth"), ("fpr_out", "out")):
        v = [float((s[getattr(it, g)] > th).mean())
             for it, s in zip(items, ss) if getattr(it, g).any()]
        out[k] = float(np.mean(v)) if v else None
    nb = int(sum(it.band.sum() for it in items))
    if nb:
        out["recall_min_injection"] = float(
            sum((s[it.band] > th).sum() for it, s in zip(items, ss)) / nb)
    npos = int(sum(it.pos.sum() for it in items))
    if npos:
        out["recall_pooled"] = float(
            sum((s[it.pos] > th).sum() for it, s in zip(items, ss)) / npos)
    return out


def theta(sc: np.ndarray, q: float) -> float:
    return float(np.quantile(sc[np.isfinite(sc)], q))


def split_eval(det, rf_key, cal, half, units) -> dict:
    """half: máscara booleana sobre os pares do benigno de calibração."""
    def comp(it):
        if det in EC.STATS:
            return (it.s[det],)
        if det == "rf":
            return (it.s[rf_key],)
        return it.s[rf_key], it.s[EC.FUSIONS[det]]

    fused = det in EC.FUSIONS
    res = {}
    modes = [("full", None, None)]
    for name, a in (("A", half), ("B", ~half)):
        modes.append((f"half_{name}", a, a))
        if fused:
            modes.append((f"split_{name}", a, ~a))
    for mode, ref, thm in modes:
        c = comp(cal)
        if fused:
            f = (MaxCalFusion(*c) if ref is None
                 else MaxCalFusion(*[x[ref] for x in c]))
            get = lambda it: f(*comp(it))  # noqa: E731
        else:
            get = lambda it: comp(it)[0]  # noqa: E731
        sc = get(cal)
        ent = {}
        cache = {}
        for q in QS:
            th = theta(sc if thm is None else sc[thm], q)
            e = {"theta": th, "fpr_all": float((sc > th).mean())}
            if thm is not None:
                used = thm | ref
                e["fpr_calibrated_part"] = float((sc[thm] > th).mean())
                e["fpr_out_of_sample"] = (
                    float((sc[~used] > th).mean()) if (~used).any() else None)
            e["units"] = {}
            for un, its in units.items():
                ss = []
                for it in its:
                    if id(it) not in cache:
                        cache[id(it)] = get(it)
                    ss.append(cache[id(it)])
                e["units"][un] = rates(its, ss, th)
            ent[f"q{q}"] = e
        res[mode] = ent
    return res


def band_breakdown(items, dets_scores: dict, ths: dict) -> dict:
    """Pares atacados na faixa, por valor de z_freq (1 ou 2 quadros)."""
    out = {}
    for lab, lo, hi in (("1_quadro", 0.5e6, 1.5e6), ("2_quadros", 1.5e6,
                                                     2.5e6)):
        n = 0
        k = {d: 0 for d in dets_scores}
        for i, it in enumerate(items):
            m = it.band & (it.zf > lo) & (it.zf <= hi)
            n += int(m.sum())
            for d, ss in dets_scores.items():
                k[d] += int((ss[i][m] > ths[d]).sum())
        out[lab] = {"n": n, "recall": {d: (k[d] / n if n else None)
                                       for d in k}}
    return out


class Item(EC.Item):
    """Item da EC que guarda z_freq (pares mantidos) para a análise C."""

    def __init__(self, df, bus, rate_cal):
        super().__init__(df, bus, rate_cal)
        self.zf = df[self.keep]["z_freq_hz"].to_numpy()


DETS = EC.ALL_DETS


def run_target(cal, half, units, rf_key) -> dict:
    return {det: split_eval(det, rf_key, cal, half, units) for det in DETS}


def det_scores(items, cal, rf_key):
    """Escores (calibração inteira) e θ q0,999 por detector, como na EC."""
    S, TH = {}, {}
    for det in DETS:
        get = EC.getter(det, rf_key, cal)
        S[det] = [get(it) for it in items]
        TH[det] = theta(get(cal), 0.999)
    return S, TH


def main() -> None:
    t0 = time.time()
    rpt: dict = {"seed": SEED, "block_windows": BLOCK, "q": QS,
                 "split_calibration": {}, "min_injection": {},
                 "ctt_profile_base_leak": {}, "calibration_size": {}}
    out = OUT_DIR / "pr_checks.json"

    def save():
        rpt["elapsed_s"] = time.time() - t0
        out.write_text(json.dumps(rpt, indent=1, ensure_ascii=False))

    def cal_size(name, cal):
        fin = int((~cal.unknown).sum())
        rpt["calibration_size"][name] = {
            "pairs": int(len(cal.unknown)), "finite": fin,
            "pairs_above_q0.999": fin * 0.001}

    # ---------------- ROAD / HCRL / MIRGU ----------------
    d = prepare_data(FEAT / "w1s_abs")
    rc = {"road": CalibratedMax(d.road_train_ben, SCORE_FEATURES,
                                "rate_upper"),
          "hcrl": CalibratedMax(d.hcrl_ben_train, SCORE_FEATURES,
                                "rate_upper")}
    road = {cn: Item(df, bus, rc["road"])
            for cn, (df, bus) in d.road_atk_test.items()}
    hcrl = {cn: Item(df, bus, rc["hcrl"])
            for cn, (df, bus) in d.hcrl_atk_test.items()}
    ru = {u: [road[c] for c in cs]
          for u, cs in EC.road_units(list(road)).items()
          if u in ("_fabricacao", "_masquerade", "max_engine_coolant_temp")}
    T = {"road": dict(cal=Item(d.road_ben_ind, None, rc["road"]),
                      half=halves(d.road_ben_ind), units=ru),
         "hcrl": dict(cal=Item(d.hcrl_ben_hold, None, rc["hcrl"]),
                      half=halves(d.hcrl_ben_hold),
                      units={"_all": list(hcrl.values())})}
    XY = {"road": EC.train_xy(pd.concat(
              [d.road_train_ben] + [d.road_atk[n][0]
                                    for n in ROAD_ATTACK_TRAIN],
              ignore_index=True)),
          "hcrl": EC.train_xy(pd.concat([d.hcrl_ben_train] + d.hcrl_tr_rows,
                                        ignore_index=True))}
    del d
    # CAN-MIRGU (RF do ROAD)
    from detection import eval_mirgu as M
    from detection.baseline import EXTENDED_FEATURES, build_profile, score
    prof_rows, _ = M.load(M.PROFILE)
    profile = build_profile([prof_rows], EXTENDED_FEATURES)
    rcm = CalibratedMax(score(prof_rows, profile, EXTENDED_FEATURES),
                        SCORE_FEATURES, "rate_upper")
    cal_df = score(M.load(M.CALIB)[0], profile, EXTENDED_FEATURES)
    mu: dict = {"real": [], "masquerade": []}
    for rel in sorted(str(p.relative_to(M.WDIR).with_suffix(""))
                      for p in M.WDIR.glob("Attack/**/*.parquet")
                      if not p.stem.endswith("__bus")):
        if rel in M.EXCLUDE or rel.startswith("Attack/Suspension"):
            continue
        df, bus = M.load(rel)
        mu["masquerade" if "Masquerade" in rel else "real"].append(
            Item(score(df, profile, EXTENDED_FEATURES), bus, rcm))
    T["mirgu"] = dict(cal=Item(cal_df, None, rcm), half=halves(cal_df),
                      units=mu)
    print(f"itens prontos {time.time() - t0:.0f}s", flush=True)

    for src, tgts in {"road": ["road", "mirgu"], "hcrl": ["hcrl"]}.items():
        m = EC.fit_rf(*XY[src], SEED)
        for tn in tgts:
            t = T[tn]
            seen = set()
            for it in [t["cal"]] + [i for its in t["units"].values()
                                    for i in its]:
                if id(it) not in seen:
                    seen.add(id(it))
                    it.add_rf("rf", m)
        del m
    for tn, t in T.items():
        cal_size(tn, t["cal"])
        rpt["split_calibration"][tn] = run_target(t["cal"], t["half"],
                                                  t["units"], "rf")
        main_unit = {"road": "_fabricacao", "hcrl": "_all",
                     "mirgu": "real"}[tn]
        its = t["units"][main_unit]
        S, TH = det_scores(its, t["cal"], "rf")
        rpt["min_injection"][tn] = {"unit": main_unit,
                                    "theta_q0.999": TH,
                                    "by_z_freq": band_breakdown(its, S, TH)}
        print(f"avaliado {tn} {time.time() - t0:.0f}s", flush=True)
        save()
    del T, road, hcrl

    # ---------------- ctt ----------------
    from detection import eval_ctt as E
    man = pd.read_csv(E.MAN)
    man["kind"] = man["file"].map(E.kind)
    distinct = man.drop_duplicates("md5").set_index("md5")
    pairs = json.load(open(E.PAIRS))["pairs"]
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
    print(f"ctt treino {time.time() - t0:.0f}s", flush=True)
    for h in vehicles:
        s = E.KNOWN_SET[h]
        ben_md5 = set(man[(man["set"] == s) & (man["subset"] == "train_01")
                          & (man["kind"] != "attack")]["md5"])
        leak = {}
        for p in pairs:
            for a, b in ((p["a_md5"], p["b_md5"]), (p["b_md5"], p["a_md5"])):
                if a in ben_md5 and b not in ben_md5:
                    leak[b] = distinct.loc[a, "file"]
        rc_h = CalibratedMax(P[h].prof_rows, SCORE_FEATURES, "rate_upper")
        cal = Item(P[h].cal, None, rc_h)
        files = list(distinct[(distinct["vehicle"] == h)
                              & (distinct["kind"] == "attack")].index)
        items, extra = {}, {}
        prof = P[h].profile
        for m in files:
            sc, bus = P[h].scored(m)
            it = Item(sc, bus, rc_h)
            items[m] = it
            # C: 1–2 quadros acima da mediana em ID com MAD acima do piso
            dd = sc[it.keep]
            aid = dd["arb_id"]
            med = prof["freq_hz_med"].reindex(aid).to_numpy()
            mad = prof["freq_hz_mad"].reindex(aid).to_numpy()
            ex = dd["freq_hz"].to_numpy() - med
            extra[m] = (it.pos & (ex > 0.5) & (ex <= 2.5)
                        & (mad > MAD_FLOOR * 1.0001))
        X = np.vstack([XY[v][0] for v in vehicles if v != h])
        y = np.concatenate([XY[v][1] for v in vehicles if v != h])
        mdl = EC.fit_rf(X, y, SEED)
        for it in [cal, *items.values()]:
            it.add_rf("rf", mdl)
        del mdl, X, y
        its = list(items.values())
        noleak = [items[m] for m in files if m not in leak]
        onlyleak = [items[m] for m in files if m in leak]
        units = {"_all": its, "_all_sem_base_no_perfil": noleak}
        if onlyleak:
            units["_so_base_no_perfil"] = onlyleak
        name = f"ctt_{h}"
        cal_size(name, cal)
        rpt["split_calibration"][name] = run_target(cal, halves(P[h].cal),
                                                    units, "rf")
        S, TH = det_scores(its, cal, "rf")
        mi = {"unit": "_all", "theta_q0.999": TH,
              "by_z_freq": band_breakdown(its, S, TH)}
        n = int(sum(extra[m].sum() for m in files))
        mi["extra_1_2_frames_mad_above_floor"] = {
            "n": n, "recall": {
                d: (float(sum((S[d][i][extra[m]] > TH[d]).sum()
                              for i, m in enumerate(files)) / n)
                    if n else None) for d in DETS}}
        rpt["min_injection"][name] = mi
        rpt["ctt_profile_base_leak"][name] = {
            "profile_benign_files": sorted(
                distinct.loc[list(ben_md5), "file"]),
            "attack_files_with_profile_base": {
                distinct.loc[m, "file"]: b for m, b in leak.items()
                if m in items},
            "n_files": len(files), "n_leak": len(onlyleak)}
        print(f"avaliado {name} {time.time() - t0:.0f}s", flush=True)
        save()
        del items, cal
    print(f"Salvo em {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
