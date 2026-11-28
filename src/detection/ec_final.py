#!/usr/bin/env python3
"""Etapa 11 / EC — Avaliação consolidada (docs/11 §3.1, narrativa A, D79).

Fonte única das tabelas do artigo (com `e5_fase2.json` para o tempo real).
Features `w1s_abs` (com linhas de ausência, D57) em tudo; no ctt as linhas
de ausência entram com a regra do perfil do veículo (`eval_ctt`).

Detectores (cegos ao ID atacado; ID desconhecido = +inf):
  stat4_uni          max-|z| de 4 features, frequência só para cima (E1);
  stat4_bi           o mesmo, bilateral (achado dos 75–95 %, supressão);
  stat4_rate_cal     calibração por feature, intervalos só para baixo (D73);
                     ECDF no benigno de perfil;
  rf                 Random Forest, 6 sementes (D71);
  hyb_maxcal_uni4    máx. das ECDFs de rf e stat4_uni (`fusion.py`);
  hyb_maxcal_ratecal máx. das ECDFs de rf e stat4_rate_cal (variante).
As ECDFs da fusão e todos os θ vêm do benigno de calibração do próprio
conjunto (ou do veículo novo, no ctt); θ = q0,999 (q0,99 de
sensibilidade) e uma grade de q para a curva recall × FP_other.

Conjuntos (`targets`):
  road            test split do ROAD (Etapa 04), RF do ROAD; unidades por
                  variante e agregados de fabricação e masquerade;
  hcrl            50 % finais de cada captura do HCRL, RF do HCRL;
  road_from_hcrl  transferência: RF do HCRL no test split do ROAD, θ e
                  ECDF no benigno do ROAD;
  hcrl_from_road  o inverso;
  ctt_<veículo>   deixa-um-veículo-fora (4 veículos): RF nos train_01 dos
                  outros 3; perfil, θ e ECDF só com o benigno do veículo
                  novo; todos os arquivos de ataque distintos dele, e
                  unidades por tipo de ataque;
  mirgu           CAN-MIRGU (perfil Day_3, calibração Day_4): as 5
                  supressões, masquerade e ataques reais; RF do ROAD
                  (transferência, D80).
Métricas por unidade: recall, FP_other, FPR fora do ataque (média por
captura); recall nas injeções mínimas (pares atacados com 1–2 quadros a
mais, 0,5e6 < z_freq ≤ 2,5e6, como na D72); curva na grade de q;
FP_other a recall fixo 0,9 e 0,99 (oráculo); AUC_other. IC 95 %: bootstrap
em dois níveis (captura, blocos de janelas; E1) no ROAD/HCRL/MIRGU e por
componente de base benigna (D62) no ctt; Clopper-Pearson quando n_pos < 50.
Detectores com semente: IC só na semente 42; faixa [mín, mediana, máx]
entre as 6 sementes. O SVC entra copiado das faixas do
`e4_models_w1s_abs.json` (sem refazer).

Execução (da raiz): .venv/bin/python -I src/detection/ec_final.py
                    [--parts road,ctt,mirgu] [--seeds 42] [--out nome]
Saída: notebooks/output/ec_final.json
"""

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore", category=RuntimeWarning)

from detection.baseline import (EXTENDED_FEATURES, SCORE_FEATURES,  # noqa
                                build_profile, score)
from detection.e4_models import SEEDS  # noqa: E402
from detection.evaluate import compute_auc, road_variant  # noqa: E402
from detection.fusion import MaxCalFusion  # noqa: E402
from detection.ml import (FEAT, OUT_DIR, ROAD_ATTACK_TRAIN,  # noqa: E402
                          prepare_data, zmatrix)
from detection.reanalysis import (N_BOOT, Q_GRID, Q_OPER,  # noqa: E402
                                  SMALL_N, STAT_DETS, Capture,
                                  clopper_pearson, stat_score)
from detection.stat_cal import CalibratedMax  # noqa: E402

FIXED_RECALL = [0.9, 0.99]
BAND = (0.5e6, 2.5e6)          # 1–2 quadros a mais (piso do MAD 1e-6)
BAND_SPLIT = 1.5e6             # D84: 1 quadro (≤) × 2 quadros (>) (A2)
STATS = ["stat4_uni", "stat4_bi", "stat4_rate_cal", "stat4_rate_cal_left"]
FUSIONS = {"hyb_maxcal_uni4": "stat4_uni",
           "hyb_maxcal_ratecal": "stat4_rate_cal"}
# D84 (PR A3): OU rf | stat4_uni. "q": cada componente no quantil q
# (orçamento ~2x); "half": cada um em 1 − (1 − q)/2 (orçamento igual).
ORS = {"hyb_or_uni4": ("stat4_uni", False),
       "hyb_or_uni4_eq": ("stat4_uni", True)}
ALL_DETS = STATS + ["rf"] + list(FUSIONS) + list(ORS)
RF_DETS = ["rf"] + list(FUSIONS) + list(ORS)


def rate_cals(ref: pd.DataFrame) -> dict:
    """stat4_rate_cal (≤, D73) e a variante com < (PR, anexo ponto 3)."""
    return {"stat4_rate_cal": CalibratedMax(ref, SCORE_FEATURES,
                                            "rate_upper"),
            "stat4_rate_cal_left": CalibratedMax(ref, SCORE_FEATURES,
                                                 "rate_upper", side="left")}


# ------------------------------------------------------------ itens
class Item:
    """Pares avaliáveis (sem label_unknown) de uma captura de ataque (com
    bus) ou de um benigno (sem bus). Guarda as máscaras da E1, a matriz z
    das linhas de ID conhecido (para o RF) e os escores."""

    def __init__(self, df: pd.DataFrame, bus: pd.DataFrame | None,
                 rate_cal):
        if isinstance(rate_cal, CalibratedMax):   # compatível com a PR
            rate_cal = {"stat4_rate_cal": rate_cal}
        self.is_attack = bus is not None
        if self.is_attack:
            c = Capture("", df, bus)
            self.keep = c.keep
            self.pos, self.oth, self.out = c.pos, c.oth, c.out
            self.block, self.n_blocks = c.block, c.n_blocks
        else:
            self.keep = ~df["label_unknown"].to_numpy()
        d = df[self.keep]
        self.unknown = d["unknown_id"].to_numpy()
        self.X = zmatrix(d[~self.unknown]).astype(np.float32)
        # D84 (B9): linhas que repetem o benigno de outra captura (HCRL,
        # trecho final idêntico) — contadas uma vez em fpr_out_dedup.
        self.seg = (d["segment"].to_numpy() if "segment" in d
                    else np.zeros(len(d), dtype=int))
        self.dup = np.zeros(len(d), dtype=bool)
        if self.is_attack:
            zf = d["z_freq_hz"].to_numpy()
            self.band = self.pos & (zf > BAND[0]) & (zf <= BAND[1])
            self.band1 = self.band & (zf <= BAND_SPLIT)
            self.band2 = self.band & (zf > BAND_SPLIT)
        self.s = {det: stat_score(d, *STAT_DETS[det])
                  for det in ("stat4_uni", "stat4_bi")}
        for k, rc in rate_cal.items():
            self.s[k] = rc(d)
        self.comp = None

    def add_rf(self, key, model) -> None:
        s = np.full(len(self.unknown), np.inf)
        if len(self.X):
            s[~self.unknown] = model.predict_proba(self.X)[:, 1]
        self.s[key] = s


def train_xy(rows: pd.DataFrame):
    x = rows[~rows["unknown_id"] & ~rows["label_unknown"]]
    return (zmatrix(x).astype(np.float32),
            x["label_attack"].to_numpy().astype(np.int8))


def fit_rf(X, y, seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=200, class_weight="balanced_subsample",
        random_state=seed, n_jobs=-1).fit(X, y)


# ------------------------------------------------------------ IC
def ci_two_level(rng):
    """Bootstrap da E1: capturas com reposição; dentro de cada captura,
    blocos de janelas com reposição."""
    def boot(items, alerts, g):
        per = []
        for it, a in zip(items, alerts):
            m = getattr(it, g)
            if not m.any():
                continue
            n = np.bincount(it.block[m], minlength=it.n_blocks)
            k = np.bincount(it.block[m], weights=a[m], minlength=it.n_blocks)
            idx = rng.integers(0, it.n_blocks, size=(N_BOOT, it.n_blocks))
            nn, kk = n[idx].sum(1), k[idx].sum(1)
            with np.errstate(invalid="ignore", divide="ignore"):
                per.append(np.where(nn > 0, kk / nn, np.nan))
        if not per:
            return None
        mat = np.vstack(per)
        pick = rng.integers(0, len(mat), size=(N_BOOT, len(mat)))
        reps = np.nanmean(mat[pick, np.arange(N_BOOT)[:, None]], axis=1)
        return [float(x) for x in np.nanpercentile(reps, [2.5, 97.5])]

    def f(items, alerts):
        return {"recall_ci": boot(items, alerts, "pos"),
                "fp_other_ci": boot(items, alerts, "oth")}
    return f


def ci_component(rng):
    """ctt: média por arquivo dentro do componente de base benigna (D62),
    componentes com reposição."""
    def f(items, alerts):
        out = {}
        for k, g in (("recall", "pos"), ("fp_other", "oth"),
                     ("fpr_out", "out")):
            groups: dict = {}
            for it, a in zip(items, alerts):
                m = getattr(it, g)
                if m.any():
                    groups.setdefault(it.comp, []).append(a[m].mean())
            if not groups:
                out[f"{k}_ci"] = None
                continue
            gm = np.array([np.mean(v) for v in groups.values()])
            reps = gm[rng.integers(0, len(gm), size=(N_BOOT, len(gm)))].mean(1)
            out[f"{k}_ci"] = [float(np.percentile(reps, 2.5)),
                              float(np.percentile(reps, 97.5))]
        out["n_components"] = len({it.comp for it in items})
        return out
    return f


# ------------------------------------------------------------ métricas
def _mean_rates(items, alerts) -> dict:
    res = {}
    for k, g in (("recall", "pos"), ("fp_other", "oth"), ("fpr_out", "out")):
        v = [float(a[getattr(it, g)].mean()) for it, a in zip(items, alerts)
             if getattr(it, g).any()]
        res[k] = float(np.mean(v)) if v else None
    return res


def _pooled(items, al, mask):
    n = int(sum(mask(it).sum() for it in items))
    k = int(sum(a[mask(it)].sum() for it, a in zip(items, al)))
    return k, n


def unit_metrics(items, ss, fire, cal_fin, ci) -> dict:
    """`fire(s, q)` -> alertas; `ss` = escores por item (escalar ou tupla,
    nos OU). AUC e oráculo só para escore escalar (`cal_fin` não None)."""
    n_pos = int(sum(it.pos.sum() for it in items))
    n_band = int(sum(it.band.sum() for it in items))
    n_unk = int(sum((it.pos & it.unknown).sum() for it in items))
    out = {"n_captures": len(items), "n_pos": n_pos,
           "n_other": int(sum(it.oth.sum() for it in items)),
           "n_out": int(sum(it.out.sum() for it in items)),
           "n_out_dedup": int(sum((it.out & ~it.dup).sum() for it in items)),
           "n_pos_min_injection": n_band,
           "n_pos_min_injection_1f": int(sum(it.band1.sum() for it in items)),
           "n_pos_min_injection_2f": int(sum(it.band2.sum() for it in items)),
           "n_pos_unknown_id": n_unk,
           "unknown_share": n_unk / n_pos if n_pos else None,
           "operating": {}}
    known = lambda it: it.pos & ~it.unknown  # noqa: E731
    for q in Q_OPER:
        al = [fire(s, q) for s in ss]
        r = _mean_rates(items, al)
        k = int(sum(a[it.pos].sum() for it, a in zip(items, al)))
        r["recall_pooled"] = k / n_pos if n_pos else None
        if 0 < n_pos < SMALL_N:
            # C4: CP sobre o agregado (recall_pooled), não sobre a média
            r["recall_pooled_ci_clopper_pearson"] = clopper_pearson(k, n_pos)
        # D84 (A1): recall só nos pares atacados de ID conhecido
        v = [float(a[known(it)].mean()) for it, a in zip(items, al)
             if known(it).any()]
        r["recall_known_id"] = float(np.mean(v)) if v else None
        kk, nk = _pooled(items, al, known)
        r["recall_known_id_pooled"] = kk / nk if nk else None
        # D84 (B9): FPR fora do ataque agregada, benigno repetido uma vez
        ko, no = _pooled(items, al, lambda it: it.out & ~it.dup)
        r["fpr_out_pooled_dedup"] = ko / no if no else None
        if n_band:
            kb = int(sum(a[it.band].sum() for it, a in zip(items, al)))
            r["recall_min_injection"] = kb / n_band
            r["recall_min_injection_ci_cp"] = clopper_pearson(kb, n_band)
            for b in ("band1", "band2"):
                kb, nb = _pooled(items, al, lambda it, b=b: getattr(it, b))
                tag = "1f" if b == "band1" else "2f"
                if nb:
                    r[f"recall_min_injection_{tag}"] = kb / nb
                    r[f"recall_min_injection_{tag}_ci_cp"] = \
                        clopper_pearson(kb, nb)
        if ci is not None:
            r.update(ci(items, al))
        out["operating"][f"q{q}"] = r
    curve = {"q": [], "recall": [], "fp_other": [], "fpr_out": []}
    for q in Q_GRID:
        r = _mean_rates(items, [fire(s, q) for s in ss])
        curve["q"].append(q)
        for k in ("recall", "fp_other", "fpr_out"):
            curve[k].append(r[k])
    out["curve"] = curve
    if cal_fin is None:
        out["auc_other"] = None
        out["fixed_recall_oracle"] = None
        return out
    pos = np.concatenate([s[it.pos] for it, s in zip(items, ss)])
    oth = np.concatenate([s[it.oth] for it, s in zip(items, ss)])
    out["auc_other"] = (compute_auc(pos, oth)
                        if len(pos) and len(oth) else None)
    fr = {}
    sp = np.sort(pos)[::-1]
    for r in FIXED_RECALL:
        if len(sp) == 0 or len(oth) == 0:
            fr[str(r)] = None
            continue
        t = sp[int(np.ceil(r * len(sp))) - 1]
        fr[str(r)] = {"theta": float(t), "recall": float((pos >= t).mean()),
                      "fp_other": float((oth >= t).mean()),
                      "fpr_calibration": float((cal_fin >= t).mean())}
    out["fixed_recall_oracle"] = fr
    return out


def getter(det: str, rf_key, cal: Item):
    if det in STATS:
        return lambda it: it.s[det]
    if det == "rf":
        return lambda it: it.s[rf_key]
    st = FUSIONS[det]
    f = MaxCalFusion(cal.s[rf_key], cal.s[st])
    return lambda it: f(it.s[rf_key], it.s[st])


def evaluate(det, rf_key, cal: Item, units: dict, extra: dict, ci) -> dict:
    if det in ORS:
        st, half = ORS[det]

        def get(it):
            return (it.s[rf_key], it.s[st])
        c = get(cal)
        fins = [x[np.isfinite(x)] for x in c]
        qq = (lambda q: 1 - (1 - q) / 2) if half else (lambda q: q)
        th = {q: [float(np.quantile(f, qq(q))) for f in fins]
              for q in Q_GRID}

        def fire(s, q):
            return (s[0] > th[q][0]) | (s[1] > th[q][1])
        fin = None
    else:
        get = getter(det, rf_key, cal)
        c = get(cal)
        fin = c[np.isfinite(c)]
        th = {q: float(np.quantile(fin, q)) for q in Q_GRID}

        def fire(s, q):
            return s > th[q]
    out = {"theta": {f"q{q}": th[q] for q in Q_OPER},
           "calibration_fpr": {f"q{q}": float(fire(c, q).mean())
                               for q in Q_OPER},
           "benign_fpr": {bn: {f"q{q}": float(fire(get(b), q).mean())
                               for q in Q_OPER} for bn, b in extra.items()},
           "units": {}}
    cache: dict = {}
    for un, its in units.items():
        ss = []
        for it in its:
            if id(it) not in cache:
                cache[id(it)] = get(it)
            ss.append(cache[id(it)])
        out["units"][un] = unit_metrics(its, ss, fire, fin, ci)
    return out


def seed_range(evs: list):
    """Faixa entre sementes: escalares -> [mín, mediana, máx]; listas de
    números (curvas) -> mediana elemento a elemento; chaves ausentes em
    alguma semente (IC) ficam de fora."""
    first = evs[0]
    if isinstance(first, dict):
        out = {}
        for k in first:
            if all(isinstance(e, dict) and k in e for e in evs):
                v = seed_range([e[k] for e in evs])
                if v is not None:
                    out[k] = v
        return out
    if isinstance(first, (int, float)) and not isinstance(first, bool):
        if all(isinstance(e, (int, float)) for e in evs):
            x = np.array(evs, dtype=float)
            return [float(x.min()), float(np.median(x)), float(x.max())]
        return None
    if isinstance(first, list) and first and all(
            isinstance(e, list) and len(e) == len(first) for e in evs):
        if all(isinstance(v, (int, float)) for v in first):
            cols = list(zip(*evs))
            if any(any(v is None for v in c) for c in cols):
                return None
            return [float(np.median(c)) for c in cols]
    return None


def run_target(name, dets, rf_src, seeds, cal, units, extra, ci_fn, rng):
    res = {}
    for det in dets:
        if det in STATS:
            res[det] = evaluate(det, None, cal, units, extra, ci_fn(rng))
            continue
        by = {}
        for s in seeds:
            by[s] = evaluate(det, ("rf", rf_src, s), cal, units, extra,
                             ci_fn(rng) if s == 42 else None)
        res[det] = {"seed42": by.get(42, by[seeds[0]]),
                    "range": seed_range(list(by.values())),
                    "seeds": seeds}
    return res


def headline(name, res) -> None:
    for det, r in res.items():
        e = r["range"] if "range" in r else r
        for un, u in e["units"].items():
            if un.startswith("type:"):
                continue
            o = u["operating"]["q0.999"]

            def f(x):
                if x is None:
                    return "  -  "
                if isinstance(x, list):
                    return f"{x[0]:.3f}–{x[2]:.3f}"
                return f"{x:.3f}"
            print(f"  {name:15s} {det:19s} {un:34s} rec={f(o.get('recall'))}"
                  f" fpo={f(o.get('fp_other'))}"
                  f" mininj={f(o.get('recall_min_injection'))}", flush=True)


# ------------------------------------------------------------ ROAD/HCRL
def road_units(names):
    u: dict = {}
    for cn in names:
        var, masq = road_variant(cn)
        u.setdefault(var + ("_masquerade" if masq else ""), []).append(cn)
        u.setdefault("_masquerade" if masq else "_fabricacao", []).append(cn)
    return u


def part_road_hcrl(seeds, rng, rpt, mirgu: bool, t0) -> None:
    d = prepare_data(FEAT / "w1s_abs")
    rc = {"road": rate_cals(d.road_train_ben),
          "hcrl": rate_cals(d.hcrl_ben_train)}
    T: dict = {}
    road_caps = {cn: Item(df, bus, rc["road"])
                 for cn, (df, bus) in d.road_atk_test.items()}
    T["road"] = dict(cal=Item(d.road_ben_ind, None, rc["road"]),
                     extra={"road_ben_ood": Item(d.road_ben_ood, None,
                                                 rc["road"])},
                     units={u: [road_caps[c] for c in cs] for u, cs in
                            road_units(list(road_caps)).items()})
    hcrl_caps = {cn: Item(df, bus, rc["hcrl"])
                 for cn, (df, bus) in d.hcrl_atk_test.items()}
    # D84 (B9): o segmento 1 (481 s após o standby) é o mesmo registro nas
    # 4 capturas (docs/13 §4); conta uma vez (na primeira) em
    # fpr_out_pooled_dedup.
    for cn in sorted(hcrl_caps)[1:]:
        hcrl_caps[cn].dup = hcrl_caps[cn].seg == 1
    hu = {cn: [it] for cn, it in hcrl_caps.items()}
    hu["_all"] = list(hcrl_caps.values())
    T["hcrl"] = dict(cal=Item(d.hcrl_ben_hold, None, rc["hcrl"]), extra={},
                     units=hu)
    XY = {"road": train_xy(pd.concat(
              [d.road_train_ben] + [d.road_atk[n][0]
                                    for n in ROAD_ATTACK_TRAIN],
              ignore_index=True)),
          "hcrl": train_xy(pd.concat([d.hcrl_ben_train] + d.hcrl_tr_rows,
                                     ignore_index=True))}
    del d
    if mirgu:
        T["mirgu"] = mirgu_target()
    print(f"ROAD/HCRL/MIRGU prontos {time.time() - t0:.0f}s", flush=True)

    def all_items(t):
        yield t["cal"]
        yield from t["extra"].values()
        seen = set()
        for its in t["units"].values():
            for it in its:
                if id(it) not in seen:
                    seen.add(id(it))
                    yield it

    targets_of = {"road": ["road", "hcrl"] + (["mirgu"] if mirgu else []),
                  "hcrl": ["hcrl", "road"]}
    for s in seeds:
        for src, tgts in targets_of.items():
            m = fit_rf(*XY[src], s)
            for tn in tgts:
                for it in all_items(T[tn]):
                    it.add_rf(("rf", src, s), m)
            del m
            print(f"  rf_{src} semente {s} {time.time() - t0:.0f}s",
                  flush=True)

    jobs = [("road", ALL_DETS, "road", "road"),
            ("hcrl", ALL_DETS, "hcrl", "hcrl"),
            ("road_from_hcrl", RF_DETS, "hcrl", "road"),
            ("hcrl_from_road", RF_DETS, "road", "hcrl")]
    if mirgu:
        jobs.append(("mirgu", ALL_DETS, "road", "mirgu"))
    for name, dets, src, tn in jobs:
        t = T[tn]
        rpt["targets"][name] = run_target(
            name, dets, src, seeds, t["cal"], t["units"], t["extra"],
            ci_two_level, rng)
        headline(name, rpt["targets"][name])
        print(f"avaliado {name} {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------ CAN-MIRGU
def mirgu_target() -> dict:
    from detection import eval_mirgu as M
    prof_rows, _ = M.load(M.PROFILE)
    profile = build_profile([prof_rows], EXTENDED_FEATURES)
    ref = score(prof_rows, profile, EXTENDED_FEATURES)
    rc = rate_cals(ref)
    cal = Item(score(M.load(M.CALIB)[0], profile, EXTENDED_FEATURES), None,
               rc)
    rels = sorted(str(p.relative_to(M.WDIR).with_suffix(""))
                  for p in M.WDIR.glob("Attack/**/*.parquet")
                  if not p.stem.endswith("__bus"))
    units: dict = {"suspension": [], "masquerade": [], "real": []}
    for rel in rels:
        if rel in M.EXCLUDE:
            continue
        df, bus = M.load(rel)
        sc = score(df, profile, EXTENDED_FEATURES)
        if rel.startswith("Attack/Suspension"):
            main_df, b, _ = M.as_suppression(sc, bus)
            it = Item(main_df, b, rc)
            units["suspension"].append(it)
            units[rel] = [it]
        else:
            units["masquerade" if "Masquerade" in rel else "real"].append(
                Item(sc, bus, rc))
    return dict(cal=cal, extra={}, units=units)


# ------------------------------------------------------------ ctt
def part_ctt(seeds, rng, rpt, t0, mirgu: bool = False) -> None:
    from detection import eval_ctt as E
    man = pd.read_csv(E.MAN)
    man["kind"] = man["file"].map(E.kind)
    distinct = man.drop_duplicates("md5").set_index("md5")
    comp = E.components(list(distinct.index))
    pairs = json.load(open(E.PAIRS))["pairs"]
    vehicles = [v[0] for v in E.VEHICLES.values()]
    P = {v: E.VehicleProfile(v, man) for v in vehicles}
    print(f"perfis ctt {time.time() - t0:.0f}s", flush=True)
    XY = {}
    for v in vehicles:
        s = E.KNOWN_SET[v]
        tr = man[(man["set"] == s) & (man["subset"] == "train_01")
                 & (man["kind"] == "attack")]
        rows = [P[v].scored(m)[0] for m in tr["md5"]]
        XY[v] = train_xy(pd.concat(rows + [P[v].prof_rows],
                                   ignore_index=True))
        del rows
    print(f"treino ctt {time.time() - t0:.0f}s", flush=True)

    for h in vehicles:
        rc = rate_cals(P[h].prof_rows)
        cal = Item(P[h].cal, None, rc)
        files = list(distinct[(distinct["vehicle"] == h)
                              & (distinct["kind"] == "attack")].index)
        items = {}
        for m in files:
            items[m] = Item(*P[h].scored(m), rc)
            items[m].comp = comp[m]
        X = np.vstack([XY[v][0] for v in vehicles if v != h])
        y = np.concatenate([XY[v][1] for v in vehicles if v != h])
        for s in seeds:
            mdl = fit_rf(X, y, s)
            for it in [cal, *items.values()]:
                it.add_rf(("rf", "lovo", s), mdl)
            del mdl
            print(f"  ctt {h} semente {s} {time.time() - t0:.0f}s",
                  flush=True)
        del X, y
        units = {"_all": list(items.values())}
        # D84 (B8): sem os arquivos de ataque cuja base benigna está no
        # perfil do veículo (filtro de vazamento da E3, D62)
        leak = {m: b for m, b in leak_files(h, man, distinct, pairs).items()
                if m in items}
        if leak:
            units["_all_noleak"] = [items[m] for m in files if m not in leak]
        for m in files:
            units.setdefault("type:" + E.attack_type(distinct.loc[m, "file"]),
                             []).append(items[m])
        name = f"ctt_{h}"
        rpt["targets"][name] = run_target(name, ALL_DETS, "lovo", seeds, cal,
                                          units, {}, ci_component, rng)
        rpt["targets"][name]["_files"] = {
            m: distinct.loc[m, "file"] for m in files}
        rpt["targets"][name]["_leak_files"] = {
            distinct.loc[m, "file"]: b for m, b in leak.items()}
        headline(name, {k: v for k, v in rpt["targets"][name].items()
                        if not k.startswith("_")})
        print(f"avaliado {name} {time.time() - t0:.0f}s", flush=True)
        del items, cal

    if mirgu:
        # D84 (anexo, ponto 8): RF treinado nos 4 veículos do ctt, aplicado
        # ao CAN-MIRGU (alternativa ao RF do ROAD, D80)
        t = mirgu_target()
        X = np.vstack([XY[v][0] for v in vehicles])
        y = np.concatenate([XY[v][1] for v in vehicles])
        del XY
        seen = set()
        its = [t["cal"]] + [i for v in t["units"].values() for i in v
                            if not (id(i) in seen or seen.add(id(i)))]
        for s in seeds:
            mdl = fit_rf(X, y, s)
            for it in its:
                it.add_rf(("rf", "ctt4", s), mdl)
            del mdl
            print(f"  rf_ctt4 semente {s} {time.time() - t0:.0f}s",
                  flush=True)
        del X, y
        rpt["targets"]["mirgu_from_ctt"] = run_target(
            "mirgu_from_ctt", RF_DETS, "ctt4", seeds, t["cal"], t["units"],
            {}, ci_two_level, rng)
        headline("mirgu_from_ctt", rpt["targets"]["mirgu_from_ctt"])
        print(f"avaliado mirgu_from_ctt {time.time() - t0:.0f}s", flush=True)


def leak_files(h, man, distinct, pairs) -> dict:
    """md5 do ataque do veículo h -> arquivo benigno do perfil que é a base
    dele (pares de timestamp da D62), como em `pr_checks.py`."""
    from detection import eval_ctt as E
    ben = set(man[(man["set"] == E.KNOWN_SET[h])
                  & (man["subset"] == "train_01")
                  & (man["kind"] != "attack")]["md5"])
    out = {}
    for p in pairs:
        for a, b in ((p["a_md5"], p["b_md5"]), (p["b_md5"], p["a_md5"])):
            if a in ben and b not in ben and b in distinct.index:
                out[b] = distinct.loc[a, "file"]
    return out


# ------------------------------------------------------------ SVC (E4)
def svc_from_e4() -> dict:
    p = OUT_DIR / "e4_models_w1s_abs.json"
    if not p.exists():
        return {}
    r = json.loads(p.read_text())["ranges"]
    return {"source": p.name, "note": "faixa [mín, máx] entre as 6 sementes "
            "da E4 (D70); unidades e θ da E1",
            "svc_road": r.get("svc_road"), "svc_hcrl": r.get("svc_hcrl")}


def strict(x):
    """C6: JSON estrito (inf/NaN -> None)."""
    if isinstance(x, dict):
        return {k: strict(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [strict(v) for v in x]
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="road,ctt,mirgu",
                    help="road (ROAD, HCRL e transferências), ctt, mirgu")
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--out", default="ec_final")
    args = ap.parse_args()
    parts = set(args.parts.split(","))
    seeds = [int(s) for s in args.seeds.split(",")]
    t0 = time.time()
    rng = np.random.default_rng(42)
    rpt: dict = {
        "params": {"features": "w1s_abs", "seeds": seeds, "q_oper": Q_OPER,
                   "q_grid": Q_GRID, "fixed_recall": FIXED_RECALL,
                   "min_injection_band_z_freq": list(BAND),
                   "n_boot": N_BOOT, "small_n": SMALL_N,
                   "detectors": ALL_DETS,
                   "fusions": FUSIONS, "ors": {k: list(v) for k, v in
                                               ORS.items()},
                   "min_injection_band_split": BAND_SPLIT,
                   "hcrl_dedup": "segmento 1 contado só na 1a captura",
                   "parts": sorted(parts)},
        "targets": {}, "svc_e4": svc_from_e4()}
    out = OUT_DIR / f"{args.out}.json"

    def save():
        rpt["elapsed_s"] = time.time() - t0
        out.write_text(json.dumps(strict(rpt), indent=1, ensure_ascii=False,
                                  allow_nan=False))

    if "road" in parts:
        part_road_hcrl(seeds, rng, rpt, "mirgu" in parts, t0)
        save()
    elif "mirgu" in parts and "ctt" not in parts:
        raise SystemExit("mirgu usa o RF do ROAD: rode com --parts road,mirgu")
    if "ctt" in parts:
        part_ctt(seeds, rng, rpt, t0, "mirgu" in parts)
        save()
    print(f"Salvo em {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
