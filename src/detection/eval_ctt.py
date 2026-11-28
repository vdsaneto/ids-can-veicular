#!/usr/bin/env python3
"""Etapa 11 / E3 — Avaliação no can-train-and-test (ctt v1).

Unidade de avaliação, métricas e detectores da E1 (`reanalysis.py`): pares
(janela de 1 s, ID); recall dos pares atacados, FP_other (outros pares da
janela de ataque), FPR fora do ataque, AUC_other; θ = quantil do escore no
benigno de calibração (q0,99 e q0,999).

Perfil de cada veículo V: arquivos benignos (attack-free-* e accessory-*) do
train_01 do conjunto em que V é o veículo conhecido. Primeiros 70 % das
janelas de cada arquivo = perfil (e regra de ausência, D57); últimos 30 % =
calibração de θ. Linhas de ausência acrescentadas com a regra do perfil em
uso.

Protocolos:
  official   — por conjunto e subconjunto de teste. test_01/test_03: perfil do
               veículo conhecido. test_02/test_04 (veículo desconhecido U) em
               duas versões: `literal` (perfil e θ do veículo conhecido, como
               o benchmark manda) e `adapted` (perfil e θ do próprio U, só
               com o benigno de U, sem rótulo de ataque de U).
  lovo       — deixa-um-veículo-fora: RF treinado nos train_01 dos outros 3
               veículos (z de cada um relativo ao próprio perfil); teste em
               todos os arquivos de ataque distintos do veículo deixado de
               fora, com perfil e θ dele. Os estatísticos não treinam com
               ataques: no lovo só mudam os arquivos avaliados.
Vazamento (D62): cada unidade também sem os 4 arquivos de teste com base
benigna no train_01 do mesmo conjunto (`*_noleak`).
IC 95 %: bootstrap por componente de base benigna (arquivos ligados por par
de cobertura >= 0,99, D62), média por arquivo dentro do componente.

Execução (da raiz): .venv/bin/python -I src/detection/eval_ctt.py
Saída: notebooks/output/e3_ctt.json
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from detection.baseline import (EXTENDED_FEATURES, build_profile,  # noqa: E402
                                score)
from detection.evaluate import compute_auc  # noqa: E402
from detection.ml import model_scores, zmatrix  # noqa: E402
from detection.reanalysis import (RANDOM_STATE, STAT_DETS,  # noqa: E402
                                  Capture, stat_score)
from features.absent import add_absent_rows, learn_expected  # noqa: E402
from preprocessing.ctt_build import VEHICLES  # noqa: E402

FEAT = ROOT / "data" / "processed" / "features" / "w1s" / "ctt"
MAN = ROOT / "data" / "processed" / "ctt" / "manifest.csv"
PAIRS = ROOT / "notebooks" / "output" / "ctt_diag_pares_timestamp.json"
OUT = ROOT / "notebooks" / "output" / "e3_ctt.json"
PROFILE_FRACTION = 0.7
Q_OPER = [0.99, 0.999]
N_BOOT = 1000
DETS = ["stat4_bi", "stat4_uni", "stat6_uni", "rf"]
TEST_SUBSETS = ["test_01_known_vehicle_known_attack",
                "test_02_unknown_vehicle_known_attack",
                "test_03_known_vehicle_unknown_attack",
                "test_04_unknown_vehicle_unknown_attack"]
KNOWN_SET = {v[0]: s for s, v in VEHICLES.items()}  # veículo -> conjunto


def kind(name: str) -> str:
    if name.startswith("attack-free"):
        return "attack-free"
    return "accessory" if name.startswith("accessory") else "attack"


def attack_type(name: str) -> str:
    return name.rsplit("-", 1)[0]


def load(md5: str):
    return (pd.read_parquet(FEAT / f"{md5}.parquet"),
            pd.read_parquet(FEAT / f"{md5}__bus.parquet"))


class VehicleProfile:
    def __init__(self, vehicle: str, man: pd.DataFrame):
        s = KNOWN_SET[vehicle]
        ben = man[(man["set"] == s) & (man["subset"] == "train_01")
                  & (man["file"].map(kind) != "attack")]
        self.files = sorted(ben["file"])
        prof_r, prof_b, cal_r = [], [], []
        for md5 in ben["md5"]:
            r, b = load(md5)
            cut = b["win"].quantile(PROFILE_FRACTION)
            prof_r.append(r[r["win"] <= cut])
            prof_b.append(b[b["win"] <= cut])
            cal_r.append((r[r["win"] > cut], b[b["win"] > cut]))
        self.spec = learn_expected(prof_r, prof_b)
        aug = [add_absent_rows(r, b, self.spec)
               for r, b in zip(prof_r, prof_b)]
        self.profile = build_profile(aug, EXTENDED_FEATURES)
        self.prof_rows = pd.concat([score(a, self.profile, EXTENDED_FEATURES)
                                    for a in aug], ignore_index=True)
        self.cal = pd.concat(
            [score(add_absent_rows(r, b, self.spec), self.profile,
                   EXTENDED_FEATURES) for r, b in cal_r], ignore_index=True)

    def scored(self, md5: str):
        r, b = load(md5)
        return score(add_absent_rows(r, b, self.spec), self.profile,
                     EXTENDED_FEATURES), b


def fit_rf(rows: pd.DataFrame) -> RandomForestClassifier:
    x = rows[~rows["unknown_id"] & ~rows["label_unknown"]]
    return RandomForestClassifier(
        n_estimators=200, class_weight="balanced_subsample",
        random_state=RANDOM_STATE, n_jobs=-1).fit(
        zmatrix(x), x["label_attack"].to_numpy())


def det_score(det: str, df: pd.DataFrame, rf=None) -> np.ndarray:
    if det == "rf":
        return model_scores(rf, df, "rf")["score"].to_numpy()
    return stat_score(df, *STAT_DETS[det])


def thetas(det: str, cal: pd.DataFrame, rf=None) -> dict:
    s = det_score(det, cal, rf)
    s = s[np.isfinite(s) & ~cal["label_unknown"].to_numpy()]
    return {q: float(np.quantile(s, q)) for q in Q_OPER}


class FileResult:
    """Escores e máscaras compactos de um arquivo sob um perfil."""

    def __init__(self, md5, scored, bus, dets, rf):
        c = Capture(md5, scored, bus)
        self.keep, self.pos, self.oth, self.out = c.keep, c.pos, c.oth, c.out
        self.scores = {d: det_score(d, scored, rf)[c.keep] for d in dets}
        self.n_absent_pos = int(scored["absent"].to_numpy()[c.keep][c.pos]
                                .sum())

    def rates(self, det, th):
        a = self.scores[det] > th
        f = (lambda m: float(a[m].mean()) if m.any() else None)
        return {"recall": f(self.pos), "fp_other": f(self.oth),
                "fpr_out": f(self.out)}


def components(md5s: list[str]) -> dict:
    """md5 -> componente de base benigna (união dos pares da D62)."""
    parent = {m: m for m in md5s}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for p in json.load(open(PAIRS))["pairs"]:
        if p["a_md5"] in parent and p["b_md5"] in parent:
            parent[find(p["a_md5"])] = find(p["b_md5"])
    return {m: find(m) for m in md5s}


def summarize(results: dict, files: list[str], det: str, th: dict,
              comp: dict, rng) -> dict:
    """Média por arquivo e IC por componente, em cada ponto de operação."""
    out = {"n_files": len(files),
           "n_components": len({comp[f] for f in files}),
           "n_pos": int(sum(results[f].pos.sum() for f in files)),
           "n_pos_absent": int(sum(results[f].n_absent_pos for f in files)),
           "operating": {}}
    for q in Q_OPER:
        per = {f: results[f].rates(det, th[f][q]) for f in files}
        ent = {}
        for k in ("recall", "fp_other", "fpr_out"):
            v = {f: r[k] for f, r in per.items() if r[k] is not None}
            if not v:
                ent[k] = None
                continue
            ent[k] = float(np.mean(list(v.values())))
            groups: dict = {}
            for f, x in v.items():
                groups.setdefault(comp[f], []).append(x)
            g = np.array([np.mean(x) for x in groups.values()])
            reps = g[rng.integers(0, len(g), size=(N_BOOT, len(g)))].mean(1)
            ent[f"{k}_ci"] = [float(np.percentile(reps, 2.5)),
                              float(np.percentile(reps, 97.5))]
        out["operating"][f"q{q}"] = ent
    pos = np.concatenate([results[f].scores[det][results[f].pos]
                          for f in files])
    oth = np.concatenate([results[f].scores[det][results[f].oth]
                          for f in files])
    out["auc_other"] = compute_auc(pos, oth)
    return out


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(RANDOM_STATE)
    man = pd.read_csv(MAN)
    man["kind"] = man["file"].map(kind)
    distinct = man.drop_duplicates("md5").set_index("md5")
    comp = components(list(distinct.index))
    leak = {(r["set"], r["subset"], r["file"]) for r in
            json.load(open(PAIRS))["leak_per_set"]}

    vehicles = [v[0] for v in VEHICLES.values()]
    P = {v: VehicleProfile(v, man) for v in vehicles}
    print(f"perfis {time.time() - t0:.0f}s", flush=True)

    # RF por conjunto: train_01 (ataques + benigno de perfil) do veículo
    # conhecido, z relativo ao perfil dele
    def train_rows(vehicle):
        s = KNOWN_SET[vehicle]
        tr = man[(man["set"] == s) & (man["subset"] == "train_01")
                 & (man["kind"] == "attack")]
        rows = [P[vehicle].scored(m)[0] for m in tr["md5"]]
        return pd.concat(rows + [P[vehicle].prof_rows], ignore_index=True)

    TR = {v: train_rows(v) for v in vehicles}
    RF = {v: fit_rf(TR[v]) for v in vehicles}
    RF_LOVO = {h: fit_rf(pd.concat([TR[v] for v in vehicles if v != h],
                                   ignore_index=True)) for h in vehicles}
    del TR
    print(f"RFs {time.time() - t0:.0f}s", flush=True)

    # θ por (perfil, modelo RF): estatísticos dependem só do perfil; o RF,
    # do par (o RF do veículo conhecido aplicado ao benigno de outro veículo
    # tem θ calibrado nesse benigno)
    TH: dict = {}

    def th_for(pv: str, rf_key: str) -> dict:
        if (pv, rf_key) not in TH:
            rf = RF_LOVO[pv] if rf_key == "lovo" else RF[rf_key]
            dets = ["rf"] if rf_key == "lovo" else DETS
            TH[(pv, rf_key)] = {d: thetas(d, P[pv].cal, rf) for d in dets}
        return TH[(pv, rf_key)]

    for v in vehicles:
        th_for(v, v)
        th_for(v, "lovo")

    rpt: dict = {
        "params": {"profile_fraction": PROFILE_FRACTION, "q_oper": Q_OPER,
                   "n_boot": N_BOOT, "random_state": RANDOM_STATE,
                   "detectors": DETS},
        "profiles": {v: {"files": P[v].files,
                         "n_ids_profile": int(len(P[v].profile)),
                         "absent_groups": [len(g["members"]) for g in
                                           P[v].spec["groups"]],
                         "calibration_rows": int(len(P[v].cal))}
                     for v in vehicles},
        "official": {}, "lovo": {}, "by_attack_type": {},
    }
    # FPR na calibração (benigno separado) por veículo — referência para a
    # fpr_out dentro dos arquivos de ataque (artefato de timestamp, D63)
    rpt["calibration_fpr"] = {
        v: {d: {f"q{q}": float((det_score(d, P[v].cal, RF[v])[
            ~P[v].cal["label_unknown"].to_numpy()] > th_for(v, v)[d][q]).mean())
            for q in Q_OPER} for d in DETS} for v in vehicles}

    # ---------------- protocolo oficial ----------------
    cache: dict = {}

    def result(md5, prof_v, rf_key):
        key = (md5, prof_v, rf_key)
        if key not in cache:
            sc, bus = P[prof_v].scored(md5)
            rf = RF[rf_key] if rf_key in RF else RF_LOVO[prof_v]
            dets = DETS if rf_key in RF else ["rf"]
            cache[key] = FileResult(md5, sc, bus, dets, rf)
        return cache[key]

    for s, (known, _) in VEHICLES.items():
        rpt["official"][s] = {}
        for sub in TEST_SUBSETS:
            rows = man[(man["set"] == s) & (man["subset"] == sub)]
            variants = {"": None}
            if "unknown_vehicle" in sub:
                variants = {"literal": "known", "adapted": "own"}
            for vname, mode in variants.items():
                res, th = {}, {}
                for r in rows.itertuples():
                    # perfil: o do próprio arquivo (conhecido, ou U adaptado)
                    # ou o do conhecido (literal); RF: sempre o do conjunto
                    pv = r.vehicle if mode in (None, "own") else known
                    res[r.md5] = result(r.md5, pv, known)
                    th[r.md5] = th_for(pv, known)
                unit = f"{sub}" + (f"|{vname}" if vname else "")
                ent = {}
                noleak = [r.md5 for r in rows.itertuples()
                          if (s, sub, r.file) not in leak]
                for d in DETS:
                    thd = {m: th[m][d] for m in res}
                    ent[d] = summarize(res, list(res), d, thd, comp, rng)
                    if len(noleak) < len(res):
                        ent[d]["noleak"] = summarize(res, noleak, d, thd,
                                                     comp, rng)
                rpt["official"][s][unit] = ent
                print(f"{s} {unit} {time.time() - t0:.0f}s", flush=True)

    # ---------------- deixa-um-veículo-fora ----------------
    for h in vehicles:
        atk = distinct[(distinct["vehicle"] == h)
                       & (distinct["file"].map(kind) == "attack")]
        files = list(atk.index)
        res_stat = {m: result(m, h, h) for m in files}
        res_lovo = {m: result(m, h, "lovo") for m in files}
        ent = {}
        for d in ["stat4_bi", "stat4_uni", "stat6_uni"]:
            ent[d] = summarize(res_stat, files, d,
                               {m: th_for(h, h)[d] for m in files}, comp, rng)
        ent["rf_lovo"] = summarize(res_lovo, files, "rf",
                                   {m: th_for(h, "lovo")["rf"] for m in files},
                                   comp, rng)
        # RF treinado no próprio veículo, nos mesmos arquivos (referência;
        # inclui os arquivos de treino dele)
        ent["rf_own_incl_train"] = summarize(
            res_stat, files, "rf", {m: th_for(h, h)["rf"] for m in files},
            comp, rng)
        rpt["lovo"][h] = ent
        # por tipo de ataque (estatísticos e rf_lovo, q0,999)
        bt = {}
        for t in sorted({attack_type(distinct.loc[m, "file"]) for m in files}):
            fs = [m for m in files if attack_type(distinct.loc[m, "file"]) == t]
            bt[t] = {d: summarize(res_stat, fs, d,
                                  {m: th_for(h, h)[d] for m in fs}, comp,
                                  rng)["operating"]
                     for d in ["stat4_bi", "stat4_uni"]}
            bt[t]["rf_lovo"] = summarize(
                res_lovo, fs, "rf", {m: th_for(h, "lovo")["rf"] for m in fs},
                comp, rng)["operating"]
        rpt["by_attack_type"][h] = bt
        print(f"lovo {h} {time.time() - t0:.0f}s", flush=True)

    rpt["thresholds"] = {f"{k[0]}|{k[1]}": {d: {f"q{q}": t
                                                 for q, t in x.items()}
                                             for d, x in th.items()}
                         for k, th in TH.items()}
    rpt["elapsed_s"] = time.time() - t0
    with open(OUT, "w") as f:
        json.dump(rpt, f, indent=1, ensure_ascii=False)
    print("salvo em", OUT)


if __name__ == "__main__":
    main()
