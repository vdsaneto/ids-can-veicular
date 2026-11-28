#!/usr/bin/env python3
"""E5 (docs/11 §3.1) — Fase 2 com repetições e registro de escores.

Diferenças em relação a `run_vcan.py` (execução única, regra em OU com o
bilateral, quebrada pela C3):

1. Nenhuma decisão é tomada ao vivo. A cada avaliação (passo de 0,1 s, janela
   de 1 s) a pontuadora registra, para cada ID na janela, as 6 features, os 6
   z com sinal (NaN preservado) e a probabilidade do RF do artefato. As regras
   de detecção (RF, stat4_uni, stat4_bi, stat6_bi, estatístico calibrado por
   feature e as fusões) são aplicadas depois, sobre o registro, em
   `e5_analyze.py`. Assim a E5 não depende da escolha do detector.
2. Execuções de calibração (só benigno) e de ataque são separadas e
   gravadas em `data/processed/e5_live/` (parquet por execução + JSON de
   metadados). Os limiares saem das execuções de calibração.
3. Repetições: o trecho de fundo e o atraso até o ataque são sorteados por
   repetição (semente registrada); a fase do início do ataque em relação ao
   relógio da pontuadora fica, portanto, aleatória.
4. Spoofing em IDs fora do treino supervisionado (o RF do artefato treinou
   com ataques em 0x0D0 e 0x6E0) e uma injeção de baixa taxa (1–2 quadros a
   mais por janela, o caso da D72).

Fundo dos ataques: `ambient_dyno_drive_basic_short` a partir de 150 s (fora
do treino do RF e do perfil; está no benigno de teste da Fase 1).
Calibração: `basic_short` [0, 150) s (mesma captura, trecho anterior,
disjunto do fundo) e, para comparar com a Fase 2 original,
`ambient_dyno_drive_extended_short` (que está no treino do RF e no perfil).

Requer vcan0 ativa (scripts/setup_vcan.sh). Execução:
  .venv/bin/python -I src/realtime/e5_live.py calib --name basic_short_0_150
  .venv/bin/python -I src/realtime/e5_live.py calib --name extended_short_0_60
  .venv/bin/python -I src/realtime/e5_live.py attacks --reps 10
"""

import argparse
import json
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from realtime.framesource import CanFrame  # noqa: E402
from realtime.replay import benign_schedule, write_candump_log  # noqa: E402
from realtime.streaming import (LiveDetector, SlidingWindowIDS,  # noqa: E402
                                window_features_for_id)

PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
LIVE = PROCESSED / "e5_live"

WINDOW_S = 1.0
STRIDE_S = 0.1
BG_CAP = "road/ambient/ambient_dyno_drive_basic_short"
BG_MIN_OFFSET = 150.0
CALIBS = {
    "basic_short_0_150": ("road/ambient/ambient_dyno_drive_basic_short",
                          0.0, 150.0),
    "extended_short_0_60": ("road/ambient/ambient_dyno_drive_extended_short",
                            0.0, 60.0),
}
PRE_MIN, PRE_MAX = 6.0, 8.0     # atraso sorteado até o ataque (s)
ATTACK_DUR = 6.0
POST_S = 2.5

# ID de 12 bits do ROAD (0xFFF) chega ao SocketCAN mascarado em 11 bits
ALIAS = {0x7FF: 0xFFF}

# condição -> parâmetros do injetor
CONDITIONS = {
    "dos": dict(kind="dos", target=0x000, rate=1000.0),
    "fuzzing": dict(kind="fuzzing", target=None, rate=500.0),
    # condição da Fase 2 original: 0x0D0 é alvo de ataques do treino do RF
    "spoof_0d0": dict(kind="spoof_fixed", target=0x0D0, rate=100.0,
                      payload="0000000000FF0000"),
    # fora do treino supervisionado, taxa nativa (dobra a frequência)
    "spoof_354": dict(kind="spoof_copy", target=0x354, rate=100.0),
    "spoof_2a3": dict(kind="spoof_copy", target=0x2A3, rate=10.0),
    # baixa taxa: 2 quadros/s a mais num ID de 100 Hz (1–2 por janela)
    "spoof_354_low": dict(kind="spoof_copy", target=0x354, rate=2.0),
}


# ---------------------------------------------------------------- pontuação
class LogScorer:
    """Fecha avaliações sobre a SlidingWindowIDS e registra tudo."""

    def __init__(self, ids: SlidingWindowIDS, det: LiveDetector):
        self.ids = ids
        self.det = det
        self.rows: list[tuple] = []
        self.ticks: list[tuple] = []   # (t, n_ids, duração da avaliação)
        self.feats = det.features

    def evaluate(self, now: float) -> None:
        ids = self.ids
        if ids._t_start is None or (now - ids._t_start) < ids.warmup_s:
            return
        t0 = time.monotonic()
        with ids._lock:
            ids._evict(now)
            snap = [(aid, list(dq)) for aid, dq in ids._buf.items() if dq]
        known_rows, known_idx, out = [], [], []
        for aid, frames in snap:
            if aid not in self.det._known and aid in ALIAS:
                aid = ALIAS[aid]       # 0xFFF do ROAD chega como 0x7FF
            f = window_features_for_id(frames, ids.window_s)
            x = [f[k] for k in self.feats]
            if aid in self.det._known:
                z = [(v - self.det._med[k][aid]) / self.det._mad[k][aid]
                     if v is not None and not np.isnan(v) else np.nan
                     for k, v in zip(self.feats, x)]
                known_rows.append(np.nan_to_num(z, nan=0.0))
                known_idx.append(len(out))
            else:
                z = [np.nan] * len(self.feats)
            out.append([now, aid, len(frames), *x, *z, np.nan])
        if known_rows:
            p = self.det.rf.predict_proba(np.vstack(known_rows))[:, 1]
            for k, i in enumerate(known_idx):
                out[i][-1] = float(p[k])
        self.rows.extend(tuple(r) for r in out)
        self.ticks.append((now, len(snap), time.monotonic() - t0))

    def frame(self) -> pd.DataFrame:
        cols = (["t", "arb_id", "n"] + self.feats
                + [f"z_{f}" for f in self.feats] + ["rf_proba"])
        df = pd.DataFrame(self.rows, columns=cols)
        df["unknown_id"] = ~df["arb_id"].isin(self.det._known)
        return df


def reader_loop(channel, ids, stop, counter, injected_log):
    """Thread leitora: só recebe e registra. `injected_log` guarda o instante
    de recepção dos quadros cujo payload/ID foi marcado como injetado (pelo
    conjunto de assinaturas em injected_log['sigs'])."""
    import socket as _socket

    import can
    bus = can.interface.Bus(channel=channel, interface="socketcan",
                            receive_own_messages=False)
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


def scorer_loop(scorer, stop):
    next_eval = time.monotonic() + STRIDE_S
    while not stop.is_set():
        now = time.monotonic()
        if now >= next_eval:
            scorer.evaluate(now)
            next_eval += STRIDE_S
            if next_eval < now:          # atrasou mais de um passo
                next_eval = now + STRIDE_S
        else:
            time.sleep(min(STRIDE_S / 4, next_eval - now))


def kernel_counters(channel: str) -> dict:
    base = Path("/sys/class/net") / channel / "statistics"
    out = {}
    for k in ("rx_packets", "rx_dropped", "tx_packets", "tx_dropped"):
        try:
            out[k] = int((base / k).read_text())
        except OSError:
            out[k] = None
    return out


# ---------------------------------------------------------------- injeção
def forged_byte(bg: list, target: int) -> int:
    """Byte de maior variedade do ID no fundo: o 'sinal' que o atacante
    sobrescreve."""
    pays = [p for _o, a, p, _m in bg if a == target]
    arr = np.array([list(bytes.fromhex(p)) for p in pays])
    return int(np.argmax([len(set(arr[:, j])) for j in range(arr.shape[1])]))


def build_schedule(cond: dict, bg: list, t_att: float, rng: random.Random):
    """Lista de (offset no fundo, arb_id, payload). Para spoof_copy o
    payload copia o último quadro legítimo do alvo no fundo e força 0xFF no
    byte de maior variedade (fabricação plausível nos demais bytes)."""
    kind, rate, tgt = cond["kind"], cond["rate"], cond["target"]
    n = int(round(ATTACK_DUR * rate))
    offs = [t_att + i / rate for i in range(n)]
    if kind == "dos":
        return [(o, 0x000, "FF" * 8) for o in offs]
    if kind == "fuzzing":
        return [(o, rng.randint(0, 0x7FF),
                 "".join(f"{rng.randint(0, 255):02X}" for _ in range(8)))
                for o in offs]
    if kind == "spoof_fixed":
        return [(o, tgt, cond["payload"]) for o in offs]
    # spoof_copy
    j = forged_byte(bg, tgt)
    legit = [(o, p) for o, a, p, _m in bg if a == tgt]
    lo = np.array([o for o, _ in legit])
    out = []
    for o in offs:
        k = max(int(np.searchsorted(lo, o, side="right")) - 1, 0)
        b = bytearray(bytes.fromhex(legit[k][1]))
        b[j] = 0xFF
        out.append((o, tgt, b.hex().upper()))
    return out


# ---------------------------------------------------------------- execução
def run_once(channel, det, bg, attack, log_path):
    """Reproduz `bg` (lista do benign_schedule) no canal; se `attack` for
    dado, injeta (offset, id, payload) no relógio do fundo. Retorna
    (DataFrame do registro, metadados)."""
    import can

    ids = SlidingWindowIDS(det, window_s=WINDOW_S, stride_s=STRIDE_S)
    scorer = LogScorer(ids, det)
    write_candump_log(bg, log_path, iface=channel)
    stop, counter = threading.Event(), [0]
    reader = threading.Thread(target=reader_loop,
                              args=(channel, ids, stop, counter, None),
                              daemon=True)
    sc = threading.Thread(target=scorer_loop, args=(scorer, stop),
                          daemon=True)
    k0 = kernel_counters(channel)
    player = inj = None
    t_play = att_first = att_last = None
    late = []
    dur = bg[-1][0]
    try:
        reader.start()
        sc.start()
        time.sleep(0.3)
        t_play = time.monotonic()
        player = subprocess.Popen(
            ["canplayer", "-I", str(log_path), f"{channel}={channel}"])
        if attack:
            inj = can.interface.Bus(channel=channel, interface="socketcan")
            for off, aid, pay in attack:
                target = t_play + off
                now = time.monotonic()
                if target > now:
                    time.sleep(target - now)
                t = time.monotonic()
                late.append(t - target)
                if att_first is None:
                    att_first = t
                inj.send(can.Message(arbitration_id=aid,
                                     data=bytes.fromhex(pay),
                                     is_extended_id=False))
                att_last = t
        rest = t_play + dur + 0.2 - time.monotonic()
        if rest > 0:
            time.sleep(rest)
    finally:
        stop.set()
        reader.join(timeout=5)
        sc.join(timeout=5)
        if inj is not None:
            inj.shutdown()
        if player is not None and player.poll() is None:
            player.terminate()
            try:
                player.wait(timeout=5)
            except subprocess.TimeoutExpired:
                player.kill()
    k1 = kernel_counters(channel)
    df = scorer.frame()
    tk = np.array(scorer.ticks) if scorer.ticks else np.zeros((0, 3))
    meta = {
        "t_play_mono": t_play, "attack_first_mono": att_first,
        "attack_last_mono": att_last,
        "n_injected": len(attack) if attack else 0,
        "inject_late_ms_p50": (float(np.median(late)) * 1e3 if late else None),
        "inject_late_ms_p99": (float(np.quantile(late, 0.99)) * 1e3
                               if late else None),
        "n_frames_expected": len(bg) + (len(attack) if attack else 0),
        "n_frames_received": counter[0],
        "kernel_delta": {k: (k1[k] - k0[k]) if k0[k] is not None else None
                         for k in k0},
        "n_ticks": int(len(tk)),
        "tick_times": tk[:, 0].tolist(),
        "eval_ms_p50": float(np.median(tk[:, 2]) * 1e3) if len(tk) else None,
        "eval_ms_p99": (float(np.quantile(tk[:, 2], 0.99) * 1e3)
                        if len(tk) else None),
        "tick_gap_ms_max": (float(np.diff(tk[:, 0]).max() * 1e3)
                            if len(tk) > 1 else None),
    }
    return df, meta


def load_detector() -> LiveDetector:
    art = joblib.load(MODELS / "detector_road.joblib")
    return LiveDetector(art, "q0.999", "q0.999")


def cmd_calib(args) -> None:
    det = load_detector()
    cap, off, dur = CALIBS[args.name]
    bg = benign_schedule(PROCESSED / f"{cap}.parquet", duration_s=dur,
                         start_offset_s=off)
    LIVE.mkdir(parents=True, exist_ok=True)
    df, meta = run_once(args.channel, det, bg, None,
                        LIVE / f"calib_{args.name}.log")
    meta.update({"kind": "calib", "name": args.name, "capture": cap,
                 "offset_s": off, "duration_s": dur})
    df.to_parquet(LIVE / f"calib_{args.name}.parquet")
    (LIVE / f"calib_{args.name}.json").write_text(json.dumps(meta, indent=1))
    print({k: v for k, v in meta.items() if k != "tick_times"})


def cmd_attacks(args) -> None:
    det = load_detector()
    full = benign_schedule(PROCESSED / f"{BG_CAP}.parquet")
    cap_dur = full[-1][0]
    conds = args.conditions or list(CONDITIONS)
    LIVE.mkdir(parents=True, exist_ok=True)
    plan = [(c, r) for r in range(args.reps) for c in conds]
    for i, (cname, rep) in enumerate(plan):
        stem = f"att_{cname}_r{rep:02d}"
        if (LIVE / f"{stem}.json").exists() and not args.overwrite:
            continue
        seed = args.seed * 1000 + rep * 37 + sorted(CONDITIONS).index(cname)
        rng = random.Random(seed)
        pre = rng.uniform(PRE_MIN, PRE_MAX)
        total = 1.0 + pre + ATTACK_DUR + POST_S
        start = rng.uniform(BG_MIN_OFFSET, cap_dur - total - 1.0)
        bg = benign_schedule(PROCESSED / f"{BG_CAP}.parquet",
                             duration_s=total, start_offset_s=start)
        t_att = 1.0 + pre
        attack = build_schedule(CONDITIONS[cname], bg, t_att, rng)
        df, meta = run_once(args.channel, det, bg, attack,
                            LIVE / "att_tmp.log")
        cond = CONDITIONS[cname]
        meta.update({
            "kind": "attack", "condition": cname, "rep": rep, "seed": seed,
            "bg_capture": BG_CAP, "bg_offset_s": start, "bg_duration_s": total,
            "attack_offset_s": t_att, "attack_duration_s": ATTACK_DUR,
            "target_id": cond["target"], "attack_kind": cond["kind"],
            "rate_hz": cond["rate"],
            "forged_byte": (forged_byte(bg, cond["target"])
                            if cond["kind"] == "spoof_copy" else None),
            "injected_ids": sorted({a for _o, a, _p in attack}),
        })
        df.to_parquet(LIVE / f"{stem}.parquet")
        (LIVE / f"{stem}.json").write_text(json.dumps(meta, indent=1))
        print(f"[{i + 1}/{len(plan)}] {stem} recv={meta['n_frames_received']}"
              f"/{meta['n_frames_expected']} drop={meta['kernel_delta']}"
              f" eval_p99={meta['eval_ms_p99']:.1f}ms"
              f" gap_max={meta['tick_gap_ms_max']:.0f}ms", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--channel", default="vcan0")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calib")
    c.add_argument("--name", choices=list(CALIBS), required=True)
    a = sub.add_parser("attacks")
    a.add_argument("--reps", type=int, default=10)
    a.add_argument("--seed", type=int, default=2026)
    a.add_argument("--conditions", nargs="*", choices=list(CONDITIONS))
    a.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    {"calib": cmd_calib, "attacks": cmd_attacks}[args.cmd](args)


if __name__ == "__main__":
    main()
