"""Fase 2 — Preparação do tráfego benigno de replay.

Lê uma captura benigna já normalizada (data/processed/.../<cap>.parquet,
por frame) e produz:
- um agendamento (offset_s, arb_id, payload_hex, meta) para o SimSource, e/ou
- um arquivo de log candump remapeado para a interface desejada, consumível
  por `canplayer -I <log> <iface>=<iface_original>` (Fase 2 real).

Usa APENAS tráfego benigno (label == 0); os ataques originais dos datasets
não entram no replay (seção 4, Fase 2 do CONTEXTO_PROJETO.md). Uma fatia
temporal [t_ini, t_ini+dur] pode ser selecionada; os timestamps são
transladados para iniciar em 0 (offsets), preservando os intervalos reais.
"""

from pathlib import Path

import pandas as pd


def benign_schedule(parquet_path, duration_s: float = None,
                    start_offset_s: float = 0.0) -> list:
    df = pd.read_parquet(parquet_path)
    if (df["label"] != 0).any():
        df = df[df["label"] == 0]
    df = df.sort_values("timestamp").reset_index(drop=True)
    t0 = df["timestamp"].iloc[0]
    off = df["timestamp"] - t0
    mask = off >= start_offset_s
    if duration_s is not None:
        mask &= off < start_offset_s + duration_s
    df = df[mask]
    off = off[mask] - start_offset_s
    return [(float(o), int(a), str(p), {})
            for o, a, p in zip(off, df["arb_id"], df["payload"])]


def write_candump_log(schedule: list, out_path, iface: str = "vcan0",
                      t0: float = 0.0) -> Path:
    """Escreve schedule como log candump para canplayer (formato
    `(<ts>) <iface> <ID>#<PAYLOAD>`)."""
    out_path = Path(out_path)
    with open(out_path, "w") as f:
        for offset, arb_id, payload, _meta in sorted(schedule):
            f.write(f"({t0 + offset:.6f}) {iface} {arb_id:03X}#{payload}\n")
    return out_path
