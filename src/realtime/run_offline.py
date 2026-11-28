#!/usr/bin/env python3
"""Fase 2 — Execução end-to-end em barramento SIMULADO (sem root/vcan).

Valida todo o pipeline de tempo real — replay benigno + injeção sintética +
IDS ao vivo + latência — em processo, usando SimSource. Serve para (a)
verificar a corretude do IDS ao vivo antes da execução real em vcan0 e (b)
dar um número indicativo de latência/FP quando vcan não está disponível.

Ressalva: em processo, IDS e "barramento" compartilham a mesma thread; se o
consumo não acompanhar o tempo real, os offsets esticam. A latência daqui é
INDICATIVA; o número oficial da Fase 2 vem da execução em vcan0
(live_ids.py + canplayer + injector em processos separados). Ver docs/05.

Determinístico (seeds fixas). Execução:
  .venv/bin/python src/realtime/run_offline.py [--attack dos|fuzzing|spoofing]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from attacks.injector import build_attack_schedule  # noqa: E402
from realtime.calibrate import streaming_thetas  # noqa: E402
from realtime.framesource import SimSource  # noqa: E402
from realtime.phase2_eval import score_run  # noqa: E402
from realtime.replay import benign_schedule  # noqa: E402
from realtime.streaming import LiveDetector, SlidingWindowIDS  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
OUT = ROOT / "notebooks" / "output"

BENIGN_CAP = "road/ambient/ambient_dyno_drive_basic_short"
# captura benigna HELD-OUT usada só para calibrar o limiar de streaming
# (disjunta do fundo do cenário de ataque, para não haver vazamento)
CALIB_CAP = "road/ambient/ambient_dyno_drive_extended_short"
BENIGN_DUR = 30.0
ATTACK_START = 12.0
ATTACK_DUR = 6.0
TARGET_ID = 0xD0  # ID legítimo presente no ROAD, usado no spoofing


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--attack", choices=["dos", "fuzzing", "spoofing"],
                    default="spoofing")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--theta", default="q0.999")
    args = ap.parse_args()

    artifact = joblib.load(MODELS / "detector_road.joblib")
    detector = LiveDetector(artifact, theta_rf_key=args.theta,
                            theta_baseline_key=args.theta)

    # calibração do limiar NO REGIME DE STREAMING (benigno held-out)
    calib = benign_schedule(PROCESSED / f"{CALIB_CAP}.parquet",
                            duration_s=BENIGN_DUR)
    q = float(args.theta.lstrip("q"))
    st = streaming_thetas(detector, calib, quantiles=(q,), speed=20.0)
    # aplica os limiares recalibrados ao detector ao vivo
    detector.theta_rf = st[f"theta_rf@q{q}"]
    detector.theta_baseline = st[f"theta_baseline@q{q}"]
    ids = SlidingWindowIDS(detector, window_s=1.0, stride_s=0.1)

    benign = benign_schedule(PROCESSED / f"{BENIGN_CAP}.parquet",
                             duration_s=BENIGN_DUR)
    attack = build_attack_schedule(args.attack, ATTACK_START, ATTACK_DUR,
                                   target_id=TARGET_ID)
    source = SimSource(benign + attack, speed=args.speed)

    alerts = []
    attack_start_mono = None
    attack_end_mono = None
    n_frames = 0
    for frame in source:
        n_frames += 1
        if frame.meta.get("injected"):
            if attack_start_mono is None:
                attack_start_mono = frame.t_mono
            attack_end_mono = frame.t_mono
        alerts.extend(ids.push(frame))

    tid = attack[0][1] if args.attack != "fuzzing" else None
    result = score_run(alerts, attack_start_mono, attack_end_mono, tid,
                       args.attack)
    result.update({
        "mode": "offline_sim", "speed": args.speed, "theta_quantile": args.theta,
        "benign_capture": BENIGN_CAP, "calib_capture": CALIB_CAP,
        "streaming_theta_rf": detector.theta_rf,
        "streaming_theta_baseline": detector.theta_baseline,
        "artifact_theta_rf": artifact["theta_rf"][args.theta],
        "n_frames": n_frames,
        "n_benign_frames": len(benign), "n_attack_frames": len(attack),
        "attack_window_s": [ATTACK_START, ATTACK_START + ATTACK_DUR],
    })
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"phase2_offline_{args.attack}.json"
    with open(out, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"\nSalvo em {out}")


if __name__ == "__main__":
    main()
