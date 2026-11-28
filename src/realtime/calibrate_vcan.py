#!/usr/bin/env python3
"""Fase 2 — Calibração do limiar NO BARRAMENTO REAL (vcan0), com benigno.

Motivação (docs/05, 4.x): o limiar calibrado em barramento simulado
(SimSource) não bate exatamente com o regime real (jitter de agendamento de
thread nos timestamps de recepção, captura de fundo diferente), deixando a
taxa de falso positivo benigno alta e contaminando a medição de latência.
Calibrar no próprio vcan0, com tráfego benigno, elimina esse descasamento.

Reproduz o log benigno em vcan0, roda a IDS ao vivo (leitora + pontuadora)
por `--seconds`, coleta o score de TODAS as avaliações de IDs conhecidos e
salva os limiares (quantis) em models/streaming_theta_vcan.json. O run_vcan
usa esses limiares se o arquivo existir.

Requer vcan0 ativa. Execução:
  .venv/bin/python src/realtime/calibrate_vcan.py [--seconds 40]
"""

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from realtime.replay import benign_schedule, write_candump_log  # noqa: E402
from realtime.run_vcan import reader_loop  # noqa: E402
from realtime.streaming import LiveDetector, SlidingWindowIDS  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
SCRATCH = ROOT / "notebooks" / "output" / "phase2_tmp"
CALIB_CAP = "road/ambient/ambient_dyno_drive_extended_short"


def scorer_collect_loop(ids, collect, stop, stride_s):
    next_eval = time.monotonic() + stride_s
    while not stop.is_set():
        now = time.monotonic()
        if now >= next_eval:
            ids.evaluate(now, collect=collect)
            next_eval = now + stride_s
        else:
            time.sleep(min(stride_s / 4, next_eval - now))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--channel", default="vcan0")
    ap.add_argument("--seconds", type=float, default=40.0)
    ap.add_argument("--theta", default="q0.999")
    args = ap.parse_args()

    artifact = joblib.load(MODELS / "detector_road.joblib")
    detector = LiveDetector(artifact, args.theta, args.theta)
    ids = SlidingWindowIDS(detector, window_s=1.0, stride_s=0.1)

    SCRATCH.mkdir(parents=True, exist_ok=True)
    benign = benign_schedule(PROCESSED / f"{CALIB_CAP}.parquet",
                             duration_s=args.seconds + 5)
    log = write_candump_log(benign, SCRATCH / "calib_benign.log",
                            iface=args.channel)

    collect, stop, counter = [], threading.Event(), [0]
    reader = threading.Thread(target=reader_loop,
                              args=(args.channel, ids, stop, counter),
                              daemon=True)
    scorer = threading.Thread(target=scorer_collect_loop,
                              args=(ids, collect, stop, 0.1), daemon=True)
    player = None
    try:
        reader.start()
        scorer.start()
        time.sleep(1.2)
        player = subprocess.Popen(
            ["canplayer", "-I", str(log), f"{args.channel}={args.channel}"])
        time.sleep(args.seconds)
    finally:
        stop.set()
        reader.join(timeout=5)
        scorer.join(timeout=5)
        if player is not None and player.poll() is None:
            player.terminate()
            try:
                player.wait(timeout=5)
            except subprocess.TimeoutExpired:
                player.kill()

    rf = np.array([c[0] for c in collect])
    bl = np.array([c[1] for c in collect])
    out = {
        "channel": args.channel, "calib_capture": CALIB_CAP,
        "seconds": args.seconds, "n_evals": int(len(rf)),
        "n_frames_received": counter[0],
    }
    for q in (0.99, 0.999, 0.9999):
        out[f"theta_rf@q{q}"] = float(np.quantile(rf, q)) if len(rf) else None
        out[f"theta_baseline@q{q}"] = (float(np.quantile(bl, q))
                                       if len(bl) else None)
    dest = MODELS / "streaming_theta_vcan.json"
    with open(dest, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\nSalvo em {dest}")


if __name__ == "__main__":
    main()
