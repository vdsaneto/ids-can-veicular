"""Rotulagem por frame das capturas de ataque do ROAD (pendência P1).

O ROAD não traz rótulo por mensagem; o ground truth vem do
capture_metadata.json (`injection_id`, `injection_data_str`,
`injection_interval`) — ver readme do dataset (Verma et al., arXiv:2012.14600).

Regras (justificadas em docs/02):
- Fabricação (modified=False, injection_id definido): frame injetado se
  (a) timestamp dentro do intervalo de injeção, (b) arb_id == injection_id e
  (c) payload casa com injection_data_str, em que 'X' é wildcard de nibble.
- Masquerade (modified=True): frame injetado se (a) e (b) — os frames
  legítimos conflitantes do ID alvo foram removidos do log pelo próprio
  dataset, logo todo frame do ID alvo dentro do intervalo é injetado.
- Fuzzing (injection_id == "XXX"): frame injetado se (a) e payload ==
  FFFFFFFFFFFFFFFF (payload máximo usado pelo dataset para evitar bus-off;
  cf. Rajapaksha et al., CAN-MIRGU, seção V) — em qualquer ID.
- Accelerator (sem injection_interval): a captura registra o veículo em modo
  comprometido, sem frames injetados; rótulo -1 (não supervisionável por
  frame; pendência P2).

IMPORTANTE (achado do Argos-Car, CONTEXTO_PROJETO.md seção 5): estes rótulos
são exclusivamente para AVALIAÇÃO. Nenhum detector pode usá-los como entrada.
"""

import numpy as np
import pandas as pd

FUZZING_PAYLOAD = "FFFFFFFFFFFFFFFF"


def payload_matches(payload: pd.Series, pattern: str) -> pd.Series:
    """Casamento vetorizado de payload hex contra padrão com wildcards 'X'
    por nibble (ex.: 'XXXXXXXXXXFFXXXX')."""
    pattern = pattern.upper()
    mask = payload.str.len() == len(pattern)
    for i, ch in enumerate(pattern):
        if ch != "X":
            mask &= payload.str[i] == ch
    return mask


def label_road_attack(df: pd.DataFrame, meta: dict) -> pd.Series:
    """Retorna a série de rótulos (int8) para uma captura de ataque do ROAD.

    `df` deve estar no esquema normalizado; `meta` é a entrada do
    capture_metadata.json da captura (a mesma para a variante _masquerade).
    """
    interval = meta.get("injection_interval")
    inj_id = meta.get("injection_id")
    if interval is None:
        # accelerator: modo comprometido sem injeção na captura (P2)
        return pd.Series(np.int8(-1), index=df.index)

    t0 = df["timestamp"].iloc[0]
    in_window = df["timestamp"].between(t0 + interval[0], t0 + interval[1])

    if str(inj_id).upper() == "XXX":  # fuzzing: sem ID único alvo
        injected = in_window & (df["payload"] == FUZZING_PAYLOAD)
    else:
        target = df["arb_id"] == int(str(inj_id), 16)
        injected = in_window & target
        if not meta.get("modified", False):
            # fabricação: frames legítimos do ID alvo coexistem na janela;
            # separa pelo padrão de payload injetado
            injected &= payload_matches(df["payload"], meta["injection_data_str"])
    return injected.astype(np.int8)
