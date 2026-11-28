#!/usr/bin/env python3
"""Etapa 11 / E3 — Linhas de ausência para IDs periódicos esperados (D57).

Problema: a extração da Etapa 02 (`extract.py`) só gera linhas (janela, ID)
para IDs com >= 1 quadro na janela. Um ID que some por completo não gera
linha e fica invisível para qualquer detector, o que torna a comparação
unilateral × bilateral sem sentido num ataque de supressão.

Regra (cega: usa só o tráfego benigno de perfil, nunca rótulos):

1. ID periódico: CV mediano do IAT (mediana de std_iat / mediana de mean_iat
   nas janelas em que o ID aparece) <= CV_MAX no perfil. Se o ID nunca tem
   dois IATs na mesma janela (~1 Hz com W = 1 s; std_iat sempre NaN), usa-se
   o CV entre janelas do mean_iat (D65).
2. Modos: os IDs periódicos são agrupados pelo padrão de ausência nas
   janelas do perfil. O grupo "sempre" reúne os de presença >= PRES_MIN; os
   demais (presença em [PRES_GROUP_MIN, PRES_MIN)) formam grupos por
   semelhança de Jaccard >= JACCARD_MIN entre os conjuntos de janelas
   ausentes (no ROAD há um segundo modo, com ~52 em vez de ~105 IDs ativos,
   em que 25 IDs periódicos somem juntos).
3. Um grupo está ativo numa janela quando >= metade dos seus membros
   aparece. Assim, suprimir um ID não desativa o grupo dele.
4. Grupos com menos de MIN_GROUP membros não geram linhas: com 1–2 membros o
   voto da maioria não protege contra a supressão do próprio ID.
5. Membros esperados: com o grupo ativo, todo membro com presença
   condicional >= PRES_MIN no perfil e ausente na janela recebe uma linha com
   n_frames = 0, freq_hz = 0, n_unique_payloads = n_dlc_values = 0 e as
   demais features NaN (não há quadros para
   calcular IAT ou payload). Coluna `absent` = True.

Rótulos das linhas de ausência: label_attack = 0 e n_attack_frames = 0 (não
há quadro injetado); label_unknown herdado da janela. O rótulo de supressão
é atribuído depois, pelo intervalo documentado do ataque (D58), nunca pela
própria ausência.

Execução (da raiz): .venv/bin/python src/features/absent.py
Saída: data/processed/features/w1s_abs/ (mesma estrutura de w1s/) e
       notebooks/output/absent_rows_w1s.json
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

CV_MAX = 0.3
PRES_MIN = 0.99
PRES_GROUP_MIN = 0.5
JACCARD_MIN = 0.9
MIN_GROUP = 3

FEATURE_COLS_NAN = ["mean_iat", "std_iat", "min_iat", "payload_entropy_bits",
                    "unique_payload_ratio", "mean_ham_bits",
                    "frac_changing_bytes"]
# contagens que valem 0 (e não NaN) quando não há quadros
FEATURE_COLS_ZERO = ["n_unique_payloads", "n_dlc_values"]


def _presence(rows: list[pd.DataFrame], buses: list[pd.DataFrame]):
    """Matriz de presença (janelas do perfil × IDs) e estatísticas por ID."""
    keys, pres = [], []
    for k, (r, b) in enumerate(zip(rows, buses)):
        wkey = pd.MultiIndex.from_arrays(
            [np.full(len(b), k), b["segment"].to_numpy(), b["win"].to_numpy()])
        keys.append(wkey)
        rk = pd.MultiIndex.from_arrays(
            [np.full(len(r), k), r["segment"].to_numpy(), r["win"].to_numpy()])
        pres.append(pd.DataFrame({"w": rk, "arb_id": r["arb_id"].to_numpy()}))
    allw = keys[0].append(keys[1:]) if len(keys) > 1 else keys[0]
    p = pd.concat(pres, ignore_index=True)
    widx = pd.Index(allw).get_indexer(p["w"])
    ids = np.sort(p["arb_id"].unique())
    iidx = np.searchsorted(ids, p["arb_id"].to_numpy())
    mat = np.zeros((len(allw), len(ids)), dtype=bool)
    mat[widx, iidx] = True
    df = pd.concat(rows, ignore_index=True)
    g = df.groupby("arb_id")
    cv = g["std_iat"].median() / g["mean_iat"].median()
    # ID de ~1 Hz tem um IAT por janela: std_iat é NaN em todas e o CV
    # dentro da janela não existe. Nesse caso, CV entre janelas (desvio /
    # média do mean_iat), que mede a mesma regularidade do período.
    cv_between = g["mean_iat"].std() / g["mean_iat"].mean()
    cv = cv.fillna(cv_between).reindex(ids)
    return mat, ids, cv.to_numpy()


def learn_expected(rows: list[pd.DataFrame], buses: list[pd.DataFrame],
                   cv_max: float = CV_MAX, pres_min: float = PRES_MIN,
                   pres_group_min: float = PRES_GROUP_MIN,
                   jaccard_min: float = JACCARD_MIN,
                   min_group: int = MIN_GROUP) -> dict:
    """Aprende os grupos de IDs esperados a partir do benigno de perfil.

    Retorna {"groups": [{"members": [...], "expected": [...],
    "presence": float}], "discarded": {...}} (IDs como int)."""
    mat, ids, cv = _presence(rows, buses)
    pres = mat.mean(axis=0)
    periodic = np.isfinite(cv) & (cv <= cv_max)

    groups = []
    always = np.where(periodic & (pres >= pres_min))[0]
    if len(always):
        groups.append(list(always))
    cand = np.where(periodic & (pres >= pres_group_min) & (pres < pres_min))[0]
    absent_sets = {j: ~mat[:, j] for j in cand}
    pending = list(cand[np.argsort(pres[cand])])
    while pending:
        seed = pending.pop(0)
        grp = [seed]
        for j in list(pending):
            a, b = absent_sets[seed], absent_sets[j]
            inter = np.logical_and(a, b).sum()
            union = np.logical_or(a, b).sum()
            if union and inter / union >= jaccard_min:
                grp.append(j)
                pending.remove(j)
        groups.append(grp)

    out_groups, small = [], []
    for grp in groups:
        if len(grp) < min_group:
            small.extend(int(ids[j]) for j in grp)
            continue
        active = mat[:, grp].sum(axis=1) >= math.ceil(len(grp) / 2)
        cond = mat[active][:, grp].mean(axis=0) if active.any() else \
            np.zeros(len(grp))
        out_groups.append({
            "members": [int(ids[j]) for j in grp],
            "expected": [int(ids[j]) for j, c in zip(grp, cond)
                         if c >= pres_min],
            "presence_in_profile": float(active.mean()),
        })
    return {
        "params": {"cv_max": cv_max, "pres_min": pres_min,
                   "pres_group_min": pres_group_min,
                   "jaccard_min": jaccard_min, "min_group": min_group},
        "groups": out_groups,
        "discarded": {
            "small_groups": small,
            "not_periodic": [int(i) for i in ids[~periodic]],
            "low_presence": [int(i) for i in
                             ids[periodic & (pres < pres_group_min)]],
        },
    }


def add_absent_rows(per_id: pd.DataFrame, bus: pd.DataFrame,
                    spec: dict) -> pd.DataFrame:
    """Acrescenta linhas de ausência (absent=True) para IDs esperados que
    não aparecem em janelas onde o grupo deles está ativo."""
    base = per_id.assign(absent=False)
    present = pd.MultiIndex.from_frame(per_id[["segment", "win", "arb_id"]])
    wins = bus[["segment", "win", "window_start_ts", "label_unknown"]]
    new = []
    for grp in spec["groups"]:
        members = np.array(grp["members"])
        expected = np.array(grp["expected"])
        if len(expected) == 0:
            continue
        sub = per_id[per_id["arb_id"].isin(members)]
        cnt = sub.groupby(["segment", "win"])["arb_id"].nunique()
        k = pd.MultiIndex.from_frame(wins[["segment", "win"]])
        n_present = cnt.reindex(k).fillna(0).to_numpy()
        active = wins[n_present >= math.ceil(len(members) / 2)]
        if active.empty:
            continue
        cand = active.loc[active.index.repeat(len(expected))].copy()
        cand["arb_id"] = np.tile(expected, len(active))
        ck = pd.MultiIndex.from_frame(cand[["segment", "win", "arb_id"]])
        cand = cand[~ck.isin(present)]
        new.append(cand)
    if not new:
        return base
    add = pd.concat(new, ignore_index=True)
    add = add.drop_duplicates(["segment", "win", "arb_id"])
    add["n_frames"] = 0
    add["freq_hz"] = 0.0
    for c in FEATURE_COLS_NAN:
        add[c] = np.nan
    for c in FEATURE_COLS_ZERO:
        add[c] = 0
    add["n_attack_frames"] = 0
    add["label_attack"] = np.int8(0)
    add["label_unknown"] = add["label_unknown"].astype(bool)
    add["absent"] = True
    add = add[base.columns]
    out = pd.concat([base, add.astype(base.dtypes.to_dict())],
                    ignore_index=True)
    return out.sort_values(["segment", "win", "arb_id"]).reset_index(drop=True)


def window_grid_gaps(bus: pd.DataFrame) -> int:
    """Nº de janelas sem nenhum quadro (ausentes do arquivo __bus) dentro da
    grade de cada segmento. Essas janelas não recebem linhas."""
    gaps = 0
    for _, b in bus.groupby("segment"):
        gaps += int(b["win"].max() - b["win"].min() + 1 - b["win"].nunique())
    return gaps


def main() -> None:
    from detection.evaluate import (HCRL_PROFILE_FRACTION,
                                    ROAD_PROFILE_CAPTURES, load)
    src = ROOT / "data" / "processed" / "features" / "w1s"
    dst = ROOT / "data" / "processed" / "features" / "w1s_abs"
    rpt: dict = {"source": str(src.relative_to(ROOT)),
                 "dest": str(dst.relative_to(ROOT)), "datasets": {}}

    road_prof = [load(src, f"road/ambient/{c}") for c in ROAD_PROFILE_CAPTURES]
    normal, normal_bus = load(src, "hcrl/normal_run_data")
    cut = normal["win"].quantile(HCRL_PROFILE_FRACTION)
    specs = {
        "road": learn_expected([r for r, _ in road_prof],
                               [b for _, b in road_prof]),
        "hcrl": learn_expected([normal[normal["win"] <= cut]],
                               [normal_bus[normal_bus["win"] <= cut]]),
    }
    globs = {"road": ["road/*/*.parquet"], "hcrl": ["hcrl/*.parquet"]}
    for ds, spec in specs.items():
        caps = {}
        for pat in globs[ds]:
            for p in sorted(src.glob(pat)):
                if p.stem.endswith("__bus"):
                    continue
                rel = p.relative_to(src).with_suffix("")
                per_id, bus = load(src, str(rel))
                aug = add_absent_rows(per_id, bus, spec)
                (dst / rel.parent).mkdir(parents=True, exist_ok=True)
                aug.to_parquet(dst / f"{rel}.parquet", index=False)
                bus.to_parquet(dst / f"{rel}__bus.parquet", index=False)
                atk_win = pd.MultiIndex.from_frame(
                    bus.loc[bus["label_attack"] == 1, ["segment", "win"]])
                ab = aug[aug["absent"]]
                in_atk = pd.MultiIndex.from_frame(
                    ab[["segment", "win"]]).isin(atk_win)
                caps[str(rel)] = {
                    "n_rows": int(len(per_id)),
                    "n_absent_rows": int(len(ab)),
                    "n_absent_rows_in_attack_windows": int(in_atk.sum()),
                    "n_windows": int(len(bus)),
                    "n_empty_windows_in_grid": window_grid_gaps(bus),
                }
        rpt["datasets"][ds] = {"spec": spec, "captures": caps}
        print(ds, "grupos:", [(len(g["members"]), len(g["expected"]),
                               round(g["presence_in_profile"], 3))
                              for g in spec["groups"]])

    out = ROOT / "notebooks" / "output" / "absent_rows_w1s.json"
    with open(out, "w") as f:
        json.dump(rpt, f, indent=1, ensure_ascii=False)
    print("salvo em", out)


if __name__ == "__main__":
    main()
