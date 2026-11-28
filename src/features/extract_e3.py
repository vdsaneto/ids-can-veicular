#!/usr/bin/env python3
"""Etapa 11 / E3 — Features por janela (extract.py) do can-train-and-test e do
CAN-MIRGU, com os rótulos de supressão por intervalo (D58).

ctt: uma extração por CSV distinto (md5), em
    data/processed/features/w1s/ctt/<md5>.parquet (+ __bus). Sem linhas de
    ausência aqui: os IDs esperados dependem do perfil de cada protocolo
    (veículo conhecido, deixa-um-veículo-fora), então elas são acrescentadas
    na avaliação, com `features.absent` e o perfil daquele protocolo.

CAN-MIRGU: data/processed/features/w1s/mirgu/<caminho>.parquet e, com linhas
    de ausência aprendidas só no Day_3 (perfil; o Day_4 fica para calibrar
    θ; a D64 mostrou que nenhum arquivo de ataque vem desses dias),
    data/processed/features/w1s_abs/mirgu/...
    Suspensões: o rótulo por quadro do arquivo (1 em todos os quadros do
    intervalo) é zerado antes da extração, para não marcar como atacados
    todos os pares da janela. O rótulo de supressão é por intervalo (D58):
        label_suppr = 1 no par (janela, ID-alvo) cuja janela [t, t+W)
                      intersecta o intervalo do JSON;
        edge        = True quando a janela intersecta sem estar contida
                      (contagem parcial; fora das métricas principais);
        attack_window (no __bus) = janela que intersecta algum intervalo.
    Injeções e masquerades mantêm o rótulo por quadro (quadros injetados) e
    recebem as mesmas colunas de intervalo, para a FP_other.

Execução (da raiz): .venv/bin/python -I src/features/extract_e3.py [--only mirgu|ctt]
(as features base já gravadas são reaproveitadas; o relatório é atualizado
na parte rodada)
Saída: notebooks/output/features_e3_w1s.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from features.absent import add_absent_rows, learn_expected  # noqa: E402
from features.extract import extract_capture  # noqa: E402

W = 1.0
PROC = ROOT / "data" / "processed"
FEAT = PROC / "features" / "w1s"
FEAT_ABS = PROC / "features" / "w1s_abs"
REPORT = ROOT / "notebooks" / "output" / "features_e3_w1s.json"
PROFILE_PREFIX = "Benign/Day_3/"


def interval_labels(per_id: pd.DataFrame, bus: pd.DataFrame,
                    intervals: list[dict], window_s: float = W):
    """Colunas de intervalo (D58). Intervalo sem ID-alvo definido (fuzzing,
    'XXX') marca só a janela de ataque."""
    ws = per_id["window_start_ts"].to_numpy()
    we = ws + window_s
    sup = np.zeros(len(per_id), dtype=np.int8)
    edge = np.zeros(len(per_id), dtype=bool)
    tgt = np.zeros(len(per_id), dtype=bool)
    bws = bus["window_start_ts"].to_numpy()
    b_att = np.zeros(len(bus), dtype=bool)
    b_edge = np.zeros(len(bus), dtype=bool)
    for iv in intervals:
        s, e = iv["start"], iv["end"]
        b_hit = (bws < e) & (bws + window_s > s)
        b_att |= b_hit
        b_edge |= b_hit & ~((bws >= s) & (bws + window_s <= e))
        if iv["target_id"] is None:
            continue
        hit = (ws < e) & (we > s) & (per_id["arb_id"].to_numpy()
                                     == iv["target_id"])
        tgt |= hit
        edge |= hit & ~((ws >= s) & (we <= e))
        if iv["kind"] == "suspension":
            sup |= hit.astype(np.int8)
    per_id = per_id.assign(label_suppr=sup, target_pair=tgt, edge=edge)
    bus = bus.assign(attack_window=b_att, edge_window=b_edge)
    return per_id, bus


def run_ctt(rpt: dict) -> None:
    man = pd.read_csv(PROC / "ctt" / "manifest.csv")
    dst = FEAT / "ctt"
    dst.mkdir(parents=True, exist_ok=True)
    caps = {}
    for md5 in man["md5"].drop_duplicates():
        out = dst / f"{md5}.parquet"
        if out.exists() and (dst / f"{md5}__bus.parquet").exists():
            per_id = pd.read_parquet(out, columns=["label_attack"])
            caps[md5] = {"n_rows": int(len(per_id)), "cached": True}
            continue
        df = pd.read_parquet(PROC / "ctt" / "files" / f"{md5}.parquet")
        per_id, bus, nd = extract_capture(df, W)
        per_id.to_parquet(out, index=False)
        bus.to_parquet(dst / f"{md5}__bus.parquet", index=False)
        caps[md5] = {"n_rows": int(len(per_id)), "n_windows": int(len(bus)),
                     "n_windows_attack": int(bus["label_attack"].sum()),
                     "n_pairs_attack": int(per_id["label_attack"].sum()),
                     "n_frames_dropped_partial_window": nd}
        print("ctt", md5, caps[md5], flush=True)
    rpt["ctt"] = {"n_files": len(caps), "captures": caps}


def run_mirgu(rpt: dict) -> None:
    src = PROC / "mirgu"
    intervals = json.load(open(src / "intervals.json"))
    rels = sorted(str(p.relative_to(src).with_suffix(""))
                  for p in src.glob("*/**/*.parquet"))
    feats = {}
    extra = ["absent", "label_suppr", "target_pair", "edge",
             "attack_window", "edge_window"]
    for rel in rels:
        base = FEAT / "mirgu" / f"{rel}.parquet"
        if base.exists():  # features base não dependem da regra de ausência
            per_id = pd.read_parquet(base).drop(columns=extra,
                                                errors="ignore")
            bus = pd.read_parquet(FEAT / "mirgu" / f"{rel}__bus.parquet"
                                  ).drop(columns=extra, errors="ignore")
            feats[rel] = (per_id, bus, None)
            continue
        df = pd.read_parquet(src / f"{rel}.parquet")
        if rel.startswith("Attack/Suspension"):
            df["label"] = np.int8(0)  # rótulo vem do intervalo (D58)
        per_id, bus, nd = extract_capture(df, W)
        feats[rel] = (per_id, bus, nd)
        print("mirgu", rel, len(per_id), flush=True)

    # perfil = Day_3; Day_4 fica para calibrar θ (benigno separado do perfil,
    # como os 30 % finais do HCRL na E1); a regra de ausência (D57) é
    # aprendida só no perfil
    prof = [r for r in rels if r.startswith(PROFILE_PREFIX)]
    spec = learn_expected([feats[r][0] for r in prof],
                          [feats[r][1] for r in prof])
    caps = {}
    for rel, (per_id, bus, nd) in feats.items():
        aug = add_absent_rows(per_id, bus, spec)
        ivs = intervals.get(rel, {}).get("intervals", [])
        per_id2, bus2 = interval_labels(per_id.assign(absent=False), bus, ivs)
        aug2, _ = interval_labels(aug, bus, ivs)
        for base, p in ((FEAT, per_id2), (FEAT_ABS, aug2)):
            d = base / "mirgu" / Path(rel).parent
            d.mkdir(parents=True, exist_ok=True)
            p.to_parquet(base / "mirgu" / f"{rel}.parquet", index=False)
            bus2.to_parquet(base / "mirgu" / f"{rel}__bus.parquet",
                            index=False)
        ab = aug2[aug2["absent"]]
        caps[rel] = {
            "n_rows": int(len(per_id)), "n_windows": int(len(bus)),
            "n_frames_dropped_partial_window": nd,
            "n_absent_rows": int(len(ab)),
            "n_absent_rows_in_attack_windows": int(
                ab.merge(bus2.loc[bus2["attack_window"],
                                  ["segment", "win"]]).shape[0]),
            "n_attack_windows": int(bus2["attack_window"].sum()),
            "n_target_pairs": int(aug2["target_pair"].sum()),
            "n_target_pairs_edge": int((aug2["target_pair"]
                                        & aug2["edge"]).sum()),
            "n_suppr_pairs": int(aug2["label_suppr"].sum()),
            "n_suppr_pairs_absent": int((aug2["label_suppr"] == 1).where(
                aug2["absent"], False).sum()),
            "n_pairs_label_attack": int(aug2["label_attack"].sum()),
        }
        print(rel, caps[rel], flush=True)
    rpt["mirgu"] = {"absent_spec": spec, "profile": prof, "captures": caps}


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["mirgu", "ctt"])
    args = ap.parse_args()
    rpt: dict = json.load(open(REPORT)) if REPORT.exists() else {}
    rpt["window_s"] = W
    if args.only in (None, "mirgu"):
        run_mirgu(rpt)
    if args.only in (None, "ctt"):
        run_ctt(rpt)
    with open(REPORT, "w") as f:
        json.dump(rpt, f, indent=1)
    print("salvo em", REPORT)


if __name__ == "__main__":
    main()
