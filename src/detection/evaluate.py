#!/usr/bin/env python3
"""Etapa 03 — Avaliação do baseline estatístico com a métrica central do TCC.

DEFINIÇÕES (usadas em docs/03 e no texto do TCC):

- Linha de avaliação: um par (janela, ID) com suas features (Etapa 02).
- Janela sob ataque: janela cujo agregado de barramento contém >= 1 frame
  injetado (label_attack do arquivo __bus).
- Alerta: score > θ (θ = limiar único e universal, sem nada específico de ID).
- Recall do ID atacado (métrica tradicional): fração das linhas com
  label_attack = 1 que geram alerta.
- **FP_other (métrica central do TCC)**: fração das linhas com
  label_attack = 0 DENTRO de janelas sob ataque que geram alerta — i.e., a
  taxa de falso positivo entre os demais CAN IDs simultâneos enquanto o
  ataque ocorre. É a lacuna identificada no Argos-Car (CONTEXTO_PROJETO.md,
  seção 5): AUC ~1,0 avaliada no ID certo diz pouco se o detector também
  dispara nos outros ~105 IDs da mesma janela.
- FPR benigno: fração de linhas que geram alerta em tráfego benigno (por
  origem: capturas benignas de teste; e janelas fora de ataque das capturas
  de ataque).
- AUC cega da captura: AUC (Mann-Whitney, empates por rank médio) do score
  separando linhas atacadas (label 1) das não atacadas (label 0) da captura
  inteira — ranking global entre todos os IDs, sem conhecer o ID alvo.

SPLITS (decisão D15; justificativa em docs/03):
- ROAD perfil: 8 capturas ambient dyno. Benigno de teste in-distribution:
  basic_short e benign_anomaly (dyno). Benigno out-of-distribution: as 2
  capturas highway (condição de condução diferente — reportadas em separado).
  Ataques ROAD foram coletados em dyno (CAN-MIRGU, seção III-G), logo o
  perfil dyno é o par correto para a avaliação de ataque.
- HCRL perfil: primeiros 70% das janelas do normal_run_data; 30% finais =
  benigno de teste. Janelas sem frame T dos arquivos de ataque = benigno
  adicional (categoria própria). Ressalva estrutural: benigno coletado em
  movimento, ataques com veículo parado (docs/01, 4.2).
- Calibração de θ: quantis {99%, 99,9%} do score no benigno de teste
  in-distribution do próprio dataset; transferência cruzada: aplicar o θ
  calibrado no outro dataset sem recalibrar (ROAD→HCRL e HCRL→ROAD).

Capturas accelerator (rótulo -1): excluídas das métricas supervisionadas;
reporta-se apenas a taxa de alerta exploratória (P2).

Execução: .venv/bin/python src/detection/evaluate.py [--window 1.0]
Saída:   notebooks/output/baseline_eval_w{W}.json
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from detection.baseline import build_profile, score  # noqa: E402

FEAT = ROOT / "data" / "processed" / "features"
OUT_DIR = ROOT / "notebooks" / "output"

ROAD_PROFILE_CAPTURES = [
    "ambient_dyno_drive_basic_long", "ambient_dyno_drive_extended_long",
    "ambient_dyno_drive_extended_short", "ambient_dyno_drive_radio_infotainment",
    "ambient_dyno_drive_winter", "ambient_dyno_exercise_all_bits",
    "ambient_dyno_idle_radio_infotainment", "ambient_dyno_reverse",
]
ROAD_BENIGN_TEST_IND = ["ambient_dyno_drive_basic_short",
                        "ambient_dyno_drive_benign_anomaly"]
ROAD_BENIGN_TEST_OOD = ["ambient_highway_street_driving_diagnostics",
                        "ambient_highway_street_driving_long"]
HCRL_PROFILE_FRACTION = 0.7
THETA_QUANTILES = [0.99, 0.999]

_VARIANT_RE = re.compile(
    r"^(correlated_signal|fuzzing|max_engine_coolant_temp|max_speedometer|"
    r"reverse_light_off|reverse_light_on|accelerator)")


def road_variant(name: str) -> tuple[str, bool]:
    m = _VARIANT_RE.match(name)
    return (m.group(1) if m else "outro"), name.endswith("_masquerade")


def compute_auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """AUC via estatística de Mann-Whitney com empates por rank médio."""
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    s = pd.Series(np.concatenate([pos, neg]))
    r = s.rank(method="average").to_numpy()
    u = r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2
    return float(u / (len(pos) * len(neg)))


def attack_windows_index(bus: pd.DataFrame) -> pd.MultiIndex:
    atk = bus[bus["label_attack"] == 1]
    return pd.MultiIndex.from_frame(atk[["segment", "win"]])


def evaluate_attack_capture(scored: pd.DataFrame, bus: pd.DataFrame,
                            thetas: dict[str, float]) -> dict:
    """Métricas de uma captura de ataque, por limiar."""
    known = ~scored["label_unknown"]
    d = scored[known]
    in_atk_win = pd.MultiIndex.from_frame(d[["segment", "win"]]).isin(
        attack_windows_index(bus))
    attacked = d["label_attack"] == 1
    res = {
        "n_rows": int(len(d)),
        "n_rows_attacked": int(attacked.sum()),
        "n_rows_other_in_attack_windows": int((in_atk_win & ~attacked).sum()),
        "n_rows_benign_windows": int((~in_atk_win).sum()),
        "auc_blind": compute_auc(d.loc[attacked, "score"].to_numpy(),
                                 d.loc[~attacked, "score"].to_numpy()),
        "recall_attacked_unknown_id_share": (
            float(d.loc[attacked, "unknown_id"].mean())
            if attacked.any() else None),
        "at_theta": {},
    }
    for name, th in thetas.items():
        alert = d["score"] > th
        res["at_theta"][name] = {
            "recall_attacked": (float(alert[attacked].mean())
                                if attacked.any() else None),
            "fp_other_in_attack_windows": (
                float(alert[in_atk_win & ~attacked].mean())
                if (in_atk_win & ~attacked).any() else None),
            "fpr_benign_windows": (float(alert[~in_atk_win].mean())
                                   if (~in_atk_win).any() else None),
        }
    return res


def benign_fpr(scored: pd.DataFrame, thetas: dict[str, float]) -> dict:
    d = scored[~scored["label_unknown"]]
    out = {"n_rows": int(len(d)),
           "n_unknown_id_rows": int(d["unknown_id"].sum())}
    for name, th in thetas.items():
        out[f"fpr@{name}"] = float((d["score"] > th).mean())
    return out


def load(wdir: Path, rel: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    return (pd.read_parquet(wdir / f"{rel}.parquet"),
            pd.read_parquet(wdir / f"{rel}__bus.parquet"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=float, default=1.0)
    args = ap.parse_args()
    wdir = FEAT / f"w{args.window:g}s"
    rpt: dict = {"window_s": args.window}

    # ---------------- ROAD ----------------
    prof_road = build_profile(
        [load(wdir, f"road/ambient/{c}")[0] for c in ROAD_PROFILE_CAPTURES])
    rpt["road_profile"] = {"n_ids": int(len(prof_road)),
                           "captures": ROAD_PROFILE_CAPTURES}

    ben_ind = pd.concat(
        [score(load(wdir, f"road/ambient/{c}")[0], prof_road)
         for c in ROAD_BENIGN_TEST_IND], ignore_index=True)
    ben_ood = pd.concat(
        [score(load(wdir, f"road/ambient/{c}")[0], prof_road)
         for c in ROAD_BENIGN_TEST_OOD], ignore_index=True)

    finite = ben_ind.loc[np.isfinite(ben_ind["score"]), "score"]
    thetas_road = {f"q{q}": float(finite.quantile(q)) for q in THETA_QUANTILES}
    rpt["road_theta"] = thetas_road

    # ---------------- HCRL ----------------
    normal, _ = load(wdir, "hcrl/normal_run_data")
    cut = normal["win"].quantile(HCRL_PROFILE_FRACTION)
    prof_hcrl = build_profile([normal[normal["win"] <= cut]])
    hcrl_ben_hold = score(normal[normal["win"] > cut], prof_hcrl)
    finite_h = hcrl_ben_hold.loc[np.isfinite(hcrl_ben_hold["score"]), "score"]
    thetas_hcrl = {f"q{q}": float(finite_h.quantile(q))
                   for q in THETA_QUANTILES}
    rpt["hcrl_profile"] = {"n_ids": int(len(prof_hcrl)),
                           "n_windows_train": int((normal["win"] <= cut).sum())}
    rpt["hcrl_theta"] = thetas_hcrl

    # limiares avaliados: nativos + transferidos do outro dataset
    th_road_all = dict(thetas_road,
                       **{f"hcrl_{k}": v for k, v in thetas_hcrl.items()})
    th_hcrl_all = dict(thetas_hcrl,
                       **{f"road_{k}": v for k, v in thetas_road.items()})

    rpt["road_benign"] = {
        "in_distribution": benign_fpr(ben_ind, th_road_all),
        "out_of_distribution_highway": benign_fpr(ben_ood, th_road_all),
        "per_capture_ind": {
            c: benign_fpr(score(load(wdir, f"road/ambient/{c}")[0], prof_road),
                          th_road_all)
            for c in ROAD_BENIGN_TEST_IND},
    }
    rpt["hcrl_benign"] = {"normal_holdout_30pct":
                          benign_fpr(hcrl_ben_hold, th_hcrl_all)}

    # ---------------- capturas de ataque ----------------
    rpt["road_attacks"] = {}
    rpt["road_accelerator_exploratory"] = {}
    for p in sorted((wdir / "road" / "attacks").glob("*.parquet")):
        if p.stem.endswith("__bus"):
            continue
        per_id, bus = load(wdir, f"road/attacks/{p.stem}")
        scored = score(per_id, prof_road)
        if per_id["label_unknown"].any():  # accelerator
            d = scored
            rpt["road_accelerator_exploratory"][p.stem] = {
                "n_rows": int(len(d)),
                **{f"alert_rate@{k}": float((d['score'] > v).mean())
                   for k, v in thetas_road.items()},
            }
            continue
        rpt["road_attacks"][p.stem] = evaluate_attack_capture(
            scored, bus, th_road_all)

    rpt["hcrl_attacks"] = {}
    for stem in ["DoS_dataset", "Fuzzy_dataset", "gear_dataset", "RPM_dataset"]:
        per_id, bus = load(wdir, f"hcrl/{stem}")
        scored = score(per_id, prof_hcrl)
        rpt["hcrl_attacks"][stem] = evaluate_attack_capture(
            scored, bus, th_hcrl_all)

    # ---------------- agregação por variante (ROAD) ----------------
    agg: dict = {}
    for name, m in rpt["road_attacks"].items():
        var, is_masq = road_variant(name)
        key = f"{var}{'_masquerade' if is_masq else ''}"
        agg.setdefault(key, []).append(m)
    rpt["road_by_variant"] = {}
    for key, ms in agg.items():
        entry = {"n_captures": len(ms),
                 "auc_blind_mean": float(np.mean([m["auc_blind"] for m in ms]))}
        for th in next(iter(ms))["at_theta"]:
            rec = [m["at_theta"][th]["recall_attacked"] for m in ms
                   if m["at_theta"][th]["recall_attacked"] is not None]
            fpo = [m["at_theta"][th]["fp_other_in_attack_windows"] for m in ms
                   if m["at_theta"][th]["fp_other_in_attack_windows"] is not None]
            entry[f"recall_mean@{th}"] = float(np.mean(rec)) if rec else None
            entry[f"fp_other_mean@{th}"] = float(np.mean(fpo)) if fpo else None
        rpt["road_by_variant"][key] = entry

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"baseline_eval_w{args.window:g}s.json"
    with open(out, "w") as f:
        json.dump(rpt, f, indent=2, ensure_ascii=False)
    print(f"Avaliação salva em {out}")

    print("\n=== ROAD por variante (θ=q0.999 nativo) ===")
    for k, v in sorted(rpt["road_by_variant"].items()):
        print(f"  {k}: AUC_cega={v['auc_blind_mean']:.3f} "
              f"recall={v.get('recall_mean@q0.999')} "
              f"FP_other={v.get('fp_other_mean@q0.999')}")
    print("\n=== HCRL (θ=q0.999 nativo) ===")
    for k, v in rpt["hcrl_attacks"].items():
        t = v["at_theta"]["q0.999"]
        print(f"  {k}: AUC_cega={v['auc_blind']:.3f} "
              f"recall={t['recall_attacked']:.3f} "
              f"FP_other={t['fp_other_in_attack_windows']}")


if __name__ == "__main__":
    main()
