#!/usr/bin/env python3
"""D99 — Decomposição do recall de injeção de 1 quadro no CAN-MIRGU.

Pergunta (M4 da E8, reaberta na D99): o RF transferido (do ROAD e dos 4
veículos do can-train-and-test) fica abaixo do estatístico nos 219 pares de
1 quadro das injeções do CAN-MIRGU por causa do ataque (identificador e taxa
fora do treino) ou do veículo/conjunto? Os 219 pares vêm de 118 do 0x07F
(Break_and_fog_light_attack, 1 Hz), 97 do fuzzing (3 arquivos) e 4 de
outros. Este script repete o protocolo do `ec_final.py` (mesmos dados,
treino, sementes, calibração e limiar q = 0,999) e reporta o recall por
grupo de origem. Conferência: o agregado precisa reproduzir o
`ec_final_v2.json` (targets.mirgu.rf ... recall_min_injection_1f e
targets.mirgu_from_ctt.rf ...).

Execução (da raiz): .venv/bin/python -I scripts/d99_mirgu_1f.py
Saída: notebooks/output/d99_mirgu_1f.json
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from detection import ec_final as EC  # noqa: E402
from detection.baseline import (EXTENDED_FEATURES, build_profile,  # noqa
                                score)
from detection.e4_models import SEEDS  # noqa: E402
from detection.ml import FEAT, ROAD_ATTACK_TRAIN, prepare_data  # noqa: E402

OUT = ROOT / "notebooks" / "output" / "d99_mirgu_1f.json"
Q = 0.999
STATS = ["stat4_uni", "stat4_rate_cal_left", "stat4_rate_cal"]


def group_of(rel: str) -> str:
    stem = Path(rel).name
    if stem == "Break_and_fog_light_attack":
        return "0x07F"
    if stem.startswith("Fuzzing_"):
        return "fuzzing"
    return "outros"


def mirgu_real_items():
    """Como `ec_final.mirgu_target`, mas só as injeções reais e guardando o
    arquivo de origem de cada item."""
    from detection import eval_mirgu as M
    prof_rows, _ = M.load(M.PROFILE)
    profile = build_profile([prof_rows], EXTENDED_FEATURES)
    ref = score(prof_rows, profile, EXTENDED_FEATURES)
    rc = EC.rate_cals(ref)
    cal = EC.Item(score(M.load(M.CALIB)[0], profile, EXTENDED_FEATURES),
                  None, rc)
    items = {}
    for p in sorted(M.WDIR.glob("Attack/Real_attacks/*.parquet")):
        if p.stem.endswith("__bus"):
            continue
        rel = str(p.relative_to(M.WDIR).with_suffix(""))
        if rel in M.EXCLUDE:
            continue
        df, bus = M.load(rel)
        items[rel] = EC.Item(score(df, profile, EXTENDED_FEATURES), bus, rc)
    return cal, items


def recall_1f(cal, items, key):
    """Recall agregado (k/n) nos pares de 1 quadro, por grupo e total."""
    c = cal.s[key]
    th = float(np.quantile(c[np.isfinite(c)], Q))
    out = {}
    for g in ("0x07F", "fuzzing", "outros", "_all"):
        k = n = 0
        for rel, it in items.items():
            if g != "_all" and group_of(rel) != g:
                continue
            m = it.band1
            n += int(m.sum())
            k += int((it.s[key][m] > th).sum())
        out[g] = {"k": k, "n": n, "recall": k / n if n else None}
    return out


def summarize(per_seed: dict) -> dict:
    res = {}
    for g in ("0x07F", "fuzzing", "outros", "_all"):
        v = [per_seed[s][g]["recall"] for s in per_seed]
        ks = [per_seed[s][g]["k"] for s in per_seed]
        res[g] = {"n": per_seed[next(iter(per_seed))][g]["n"],
                  "recall": [float(np.min(v)), float(np.median(v)),
                             float(np.max(v))],
                  "k_per_seed": ks}
    return res


def ctt_xy():
    """Treino do RF dos 4 veículos do ctt, como em `ec_final.part_ctt`."""
    from detection import eval_ctt as E
    man = pd.read_csv(E.MAN)
    man["kind"] = man["file"].map(E.kind)
    vehicles = [v[0] for v in E.VEHICLES.values()]
    Xs, ys = [], []
    for v in vehicles:
        P = E.VehicleProfile(v, man)
        s = E.KNOWN_SET[v]
        tr = man[(man["set"] == s) & (man["subset"] == "train_01")
                 & (man["kind"] == "attack")]
        rows = [P.scored(m)[0] for m in tr["md5"]]
        X, y = EC.train_xy(pd.concat(rows + [P.prof_rows],
                                     ignore_index=True))
        Xs.append(X)
        ys.append(y)
        del rows, P
    return np.vstack(Xs), np.concatenate(ys)


def main() -> None:
    t0 = time.time()
    cal, items = mirgu_real_items()
    rpt = {"q": Q, "seeds": SEEDS,
           "groups": {g: sorted(Path(r).name for r in items
                                if group_of(r) == g)
                      for g in ("0x07F", "fuzzing", "outros")},
           "stat": {}, "rf_road": {}, "rf_ctt": {}}
    for det in STATS:
        rpt["stat"][det] = recall_1f(cal, items, det)
    print(f"MIRGU pronto {time.time() - t0:.0f}s", flush=True)

    d = prepare_data(FEAT / "w1s_abs")
    Xr, yr = EC.train_xy(pd.concat(
        [d.road_train_ben] + [d.road_atk[n][0] for n in ROAD_ATTACK_TRAIN],
        ignore_index=True))
    del d
    per = {}
    for s in SEEDS:
        m = EC.fit_rf(Xr, yr, s)
        for it in [cal, *items.values()]:
            it.add_rf(("rf", "road", s), m)
        per[s] = recall_1f(cal, items, ("rf", "road", s))
        del m
        print(f"  rf_road {s} {time.time() - t0:.0f}s", flush=True)
    rpt["rf_road"] = summarize(per)
    del Xr, yr

    Xc, yc = ctt_xy()
    print(f"treino ctt pronto {time.time() - t0:.0f}s", flush=True)
    per = {}
    for s in SEEDS:
        m = EC.fit_rf(Xc, yc, s)
        for it in [cal, *items.values()]:
            it.add_rf(("rf", "ctt4", s), m)
        per[s] = recall_1f(cal, items, ("rf", "ctt4", s))
        del m
        print(f"  rf_ctt {s} {time.time() - t0:.0f}s", flush=True)
    rpt["rf_ctt"] = summarize(per)

    # conferência com o JSON congelado
    ec = json.loads((ROOT / "notebooks/output/ec_final_v2.json").read_text())
    T = ec["targets"]
    rpt["check"] = {
        "rf_road_frozen": T["mirgu"]["rf"]["range"]["units"]["real"]
        ["operating"]["q0.999"]["recall_min_injection_1f"],
        "rf_ctt_frozen": T["mirgu_from_ctt"]["rf"]["range"]["units"]["real"]
        ["operating"]["q0.999"]["recall_min_injection_1f"],
        "rf_road_here": rpt["rf_road"]["_all"]["recall"],
        "rf_ctt_here": rpt["rf_ctt"]["_all"]["recall"],
    }
    OUT.write_text(json.dumps(rpt, indent=2, ensure_ascii=False))
    print(json.dumps(rpt["check"], indent=1))
    print(f"gravado {OUT} {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
