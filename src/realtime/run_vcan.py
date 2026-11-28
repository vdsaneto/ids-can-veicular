#!/usr/bin/env python3
"""Fase 2 — Execução REAL em SocketCAN (vcan0). Requer vcan0 ativa
(ver scripts/setup_vcan.sh; precisa de sudo uma única vez).

Arquitetura de processo único para um relógio de latência limpo:
- thread leitora: consome vcan0 via python-can, carimba cada frame com
  time.monotonic() e alimenta a IDS deslizante; guarda os alertas.
- thread principal: (a) sobe `canplayer` como subprocesso reproduzindo o
  log benigno (tráfego de fundo real dos datasets, sem ataques originais);
  (b) no instante agendado, injeta o ataque sintético DIRETAMENTE via
  python-can, registrando attack_start no MESMO relógio monotônico da
  leitora — eliminando skew entre processos na medição de latência.

O limiar de operação é recalibrado no regime de streaming (benigno held-out),
como na validação offline (docs/05, 4.1).

Execução (após setup do vcan0):
  .venv/bin/python src/realtime/run_vcan.py --attack spoofing [--channel vcan0]
Saída: notebooks/output/phase2_vcan_<attack>.json
"""

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from attacks.injector import build_attack_schedule  # noqa: E402
from realtime.calibrate import streaming_thetas  # noqa: E402
from realtime.phase2_eval import score_run  # noqa: E402
from realtime.replay import benign_schedule, write_candump_log  # noqa: E402
from realtime.streaming import LiveDetector, SlidingWindowIDS  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
OUT = ROOT / "notebooks" / "output"
SCRATCH = ROOT / "notebooks" / "output" / "phase2_tmp"

BENIGN_CAP = "road/ambient/ambient_dyno_drive_basic_short"
CALIB_CAP = "road/ambient/ambient_dyno_drive_extended_short"
BENIGN_DUR = 30.0
ATTACK_START = 12.0
ATTACK_DUR = 6.0
TARGET_ID = 0xD0


def reader_loop(channel, ids, stop, counter):
    """Thread leitora — caminho quente: só recebe e registra (ingest).
    Nunca pontua, para não bloquear o recv() e descartar frames."""
    import socket as _socket

    import can
    from realtime.framesource import CanFrame
    bus = can.interface.Bus(channel=channel, interface="socketcan")
    # aumenta o buffer de RX do socket (best-effort; limitado por rmem_max)
    try:
        bus.socket.setsockopt(_socket.SOL_SOCKET, _socket.SO_RCVBUF,
                              16 * 1024 * 1024)
    except (AttributeError, OSError):
        pass
    try:
        while not stop.is_set():
            msg = bus.recv(timeout=0.2)
            if msg is None:
                continue
            counter[0] += 1
            ids.ingest(CanFrame(time.monotonic(), msg.arbitration_id,
                                msg.dlc, msg.data.hex().upper()))
    finally:
        bus.shutdown()


def scorer_loop(ids, alerts, stop, stride_s):
    """Thread pontuadora — fecha uma avaliação a cada `stride_s`."""
    next_eval = time.monotonic() + stride_s
    while not stop.is_set():
        now = time.monotonic()
        if now >= next_eval:
            alerts.extend(ids.evaluate(now))
            next_eval = now + stride_s
        else:
            time.sleep(min(stride_s / 4, next_eval - now))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--attack", choices=["dos", "fuzzing", "spoofing"],
                    default="spoofing")
    ap.add_argument("--channel", default="vcan0")
    ap.add_argument("--theta", default="q0.999")
    args = ap.parse_args()

    artifact = joblib.load(MODELS / "detector_road.joblib")
    detector = LiveDetector(artifact, args.theta, args.theta)
    q = float(args.theta.lstrip("q"))
    # Preferir o limiar calibrado NO BARRAMENTO REAL (calibrate_vcan.py);
    # se ausente, cai para a calibração offline (SimSource) como aproximação.
    vcan_theta = MODELS / "streaming_theta_vcan.json"
    if vcan_theta.exists():
        st = json.loads(vcan_theta.read_text())
        theta_source = f"vcan_real:{vcan_theta.name}"
    else:
        st = streaming_thetas(
            detector, benign_schedule(PROCESSED / f"{CALIB_CAP}.parquet",
                                      duration_s=BENIGN_DUR),
            quantiles=(q,), speed=20.0)
        theta_source = "offline_sim"
    detector.theta_rf = st[f"theta_rf@q{q}"]
    detector.theta_baseline = st[f"theta_baseline@q{q}"]
    ids = SlidingWindowIDS(detector, window_s=1.0, stride_s=0.1)

    # log benigno para canplayer
    SCRATCH.mkdir(parents=True, exist_ok=True)
    benign = benign_schedule(PROCESSED / f"{BENIGN_CAP}.parquet",
                             duration_s=BENIGN_DUR)
    log = write_candump_log(benign, SCRATCH / "benign.log", iface=args.channel)

    import can
    alerts, stop, counter = [], threading.Event(), [0]
    reader = threading.Thread(target=reader_loop,
                              args=(args.channel, ids, stop, counter),
                              daemon=True)
    scorer = threading.Thread(target=scorer_loop,
                              args=(ids, alerts, stop, 0.1), daemon=True)
    player = None
    inj = None
    attack_start_mono = None
    attack_end_mono = None
    schedule = build_attack_schedule(args.attack, 0.0, ATTACK_DUR,
                                     target_id=TARGET_ID)
    try:
        reader.start()
        scorer.start()
        time.sleep(1.2)  # aquece a IDS (guard de warm-up)
        player = subprocess.Popen(
            ["canplayer", "-I", str(log), f"{args.channel}={args.channel}"])
        inj = can.interface.Bus(channel=args.channel, interface="socketcan")
        base = schedule[0][0]
        time.sleep(ATTACK_START)          # espera dentro da janela benigna
        t0 = time.monotonic()
        for offset, arb_id, payload, meta in schedule:
            target = t0 + (offset - base)
            now = time.monotonic()
            if target > now:
                time.sleep(target - now)
            if attack_start_mono is None:
                attack_start_mono = time.monotonic()
            inj.send(can.Message(arbitration_id=arb_id,
                                 data=bytes.fromhex(payload),
                                 is_extended_id=False))
            attack_end_mono = time.monotonic()
        time.sleep(2.0)                   # coleta alertas remanescentes
    finally:
        stop.set()
        reader.join(timeout=5)
        scorer.join(timeout=5)
        if inj is not None:
            inj.shutdown()
        if player is not None and player.poll() is None:
            player.terminate()          # não esperamos o replay benigno acabar
            try:
                player.wait(timeout=5)
            except subprocess.TimeoutExpired:
                player.kill()

    tid = schedule[0][1] if args.attack != "fuzzing" else None
    result = score_run(alerts, attack_start_mono, attack_end_mono, tid,
                       args.attack)
    result.update({
        "mode": "vcan_real", "channel": args.channel, "attack": args.attack,
        "theta_quantile": args.theta, "theta_source": theta_source,
        "streaming_theta_rf": detector.theta_rf,
        "streaming_theta_baseline": detector.theta_baseline,
        "n_total_alerts": len(alerts),
        "n_frames_received": counter[0],
        "n_benign_frames_replayed": len(benign),
        "attack_duration_s": ATTACK_DUR,
    })
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"phase2_vcan_{args.attack}.json"
    with open(out, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"\nSalvo em {out}")


if __name__ == "__main__":
    main()
