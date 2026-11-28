#!/usr/bin/env python3
"""Fase 2 / Etapa 05 — Treina e persiste o detector da Fase 1 como artefato.

Persiste o detector HÍBRIDO recomendado na Etapa 04 (D22): perfil robusto por
ID (mediana/MAD, 6 features) + Random Forest treinado no ROAD (melhor
generalização cross-dataset: recall ~1,0 e FP_other <=1,1 % no HCRL — docs/04,
4.3). O IDS ao vivo (Fase 2) carrega este artefato; assim, o modelo avaliado
em tempo real é exatamente o calibrado na Fase 1, sem re-treino.

Regra de decisão do artefato (idêntica à Fase 1):
- ID desconhecido (sem perfil) -> alerta imediato.
- Caso contrário: alerta se score_híbrido > theta, onde
    score_híbrido = max(rf_proba, baseline_flag_scaled)
  Na prática o IDS ao vivo (live_ids.py) usa o RF como score primário e o
  baseline por anomalia como rede de segurança para ataques desconhecidos
  (coolant no ROAD; D22). theta padrão = quantil 99,9 % do score no benigno.

Artefato salvo em models/detector_road.joblib com:
  profile (DataFrame), rf (RandomForestClassifier), features (list),
  zcols (list), theta (dict), metadata (dict com versões e proveniência).

Determinístico (RANDOM_STATE=42). Depende das features já extraídas
(data/processed/features/w1s). Execução:
  .venv/bin/python src/detection/train_artifact.py
"""

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from detection.baseline import EXTENDED_FEATURES, build_profile, score  # noqa: E402
from detection.evaluate import (  # noqa: E402
    ROAD_BENIGN_TEST_IND, ROAD_PROFILE_CAPTURES, THETA_QUANTILES, load)
from detection.ml import (  # noqa: E402
    RANDOM_STATE, ROAD_ATTACK_TRAIN, ZCOLS, zmatrix)

FEAT = ROOT / "data" / "processed" / "features" / "w1s"
MODELS = ROOT / "models"


def main() -> None:
    prof = build_profile(
        [load(FEAT, f"road/ambient/{c}")[0] for c in ROAD_PROFILE_CAPTURES],
        EXTENDED_FEATURES)

    def sc(df):
        return score(df, prof, EXTENDED_FEATURES)

    ben_train = pd.concat(
        [sc(load(FEAT, f"road/ambient/{c}")[0]) for c in ROAD_PROFILE_CAPTURES],
        ignore_index=True)
    atk_train = pd.concat(
        [sc(load(FEAT, f"road/attacks/{n}")[0]) for n in ROAD_ATTACK_TRAIN],
        ignore_index=True)
    train = pd.concat([ben_train, atk_train], ignore_index=True)
    d = train[~train["unknown_id"] & ~train["label_unknown"]]

    rf = RandomForestClassifier(
        n_estimators=200, class_weight="balanced_subsample",
        random_state=RANDOM_STATE, n_jobs=-1)
    rf.fit(zmatrix(d), d["label_attack"].to_numpy())

    # theta do RF no benigno in-distribution de teste
    ben_test = pd.concat(
        [sc(load(FEAT, f"road/ambient/{c}")[0]) for c in ROAD_BENIGN_TEST_IND],
        ignore_index=True)
    bt = ben_test[~ben_test["unknown_id"] & ~ben_test["label_unknown"]]
    proba = rf.predict_proba(zmatrix(bt))[:, 1]
    theta = {f"q{q}": float(np.quantile(proba, q)) for q in THETA_QUANTILES}

    # theta do baseline (rede de segurança) no mesmo benigno
    bl = bt["score"].to_numpy()
    theta_baseline = {f"q{q}": float(np.quantile(bl[np.isfinite(bl)], q))
                      for q in THETA_QUANTILES}

    MODELS.mkdir(exist_ok=True)
    artifact = {
        "profile": prof,
        "rf": rf,
        "features": EXTENDED_FEATURES,
        "zcols": ZCOLS,
        "theta_rf": theta,
        "theta_baseline": theta_baseline,
        "metadata": {
            "trained_utc": datetime.now(timezone.utc).isoformat(),
            "random_state": RANDOM_STATE,
            "train_source": "ROAD (ambient dyno perfil + capturas *_1)",
            "n_train_rows": int(len(d)),
            "n_train_pos": int((d["label_attack"] == 1).sum()),
            "window_s": 1.0,
            "python": platform.python_version(),
            "sklearn": __import__("sklearn").__version__,
            "feature_importances": dict(
                zip(ZCOLS, map(float, rf.feature_importances_))),
        },
    }
    out = MODELS / "detector_road.joblib"
    joblib.dump(artifact, out)
    print(f"Artefato salvo em {out}")
    print(json.dumps({"theta_rf": theta, "theta_baseline": theta_baseline,
                      **artifact["metadata"]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
