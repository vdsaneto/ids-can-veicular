"""Fase 2 — Fontes de frames CAN para o IDS ao vivo.

Uma fonte entrega tuplas CanFrame(t_mono, arb_id, dlc, payload_hex, meta),
onde t_mono é o instante de RECEPÇÃO em relógio monotônico (time.monotonic),
que é o relógio usado para medir latência de detecção (independente dos
timestamps embutidos no dataset).

Duas implementações:
- VcanSource: lê uma interface SocketCAN real (ex.: vcan0) via python-can.
  É a fonte da validação em tempo real definida na seção 4 (Fase 2) do
  CONTEXTO_PROJETO.md.
- SimSource: barramento simulado em processo — mescla, em ordem temporal,
  frames de replay benigno e frames de ataque agendados, dormindo os
  intervalos reais (ou acelerado por `speed`). Permite validar todo o
  pipeline de detecção e a contabilidade de latência SEM privilégios de
  root (vcan exige sudo modprobe), antes/along­side da execução real.
"""

import time
from dataclasses import dataclass, field


@dataclass
class CanFrame:
    t_mono: float          # instante de recepção (relógio monotônico)
    arb_id: int
    dlc: int
    payload: str           # hex maiúsculo, 2*dlc chars
    meta: dict = field(default_factory=dict)  # ex.: {"attack": "dos"} p/ GT


def parse_candump_log_line(line: str):
    """Parse de uma linha candump `(<ts>) <iface> <ID>#<PAYLOAD>`.

    Retorna (ts_float, arb_id_int, payload_hex_upper) ou None.
    """
    line = line.strip()
    if not line or not line.startswith("("):
        return None
    try:
        ts_part, rest = line[1:].split(")", 1)
        _iface, frame = rest.split()
        can_id, payload = frame.split("#", 1)
        return float(ts_part), int(can_id, 16), payload.upper()
    except ValueError:
        return None


class VcanSource:
    """Fonte a partir de uma interface SocketCAN real (python-can)."""

    def __init__(self, channel: str = "vcan0"):
        import can  # import tardio: só necessário na execução real
        self._bus = can.interface.Bus(channel=channel, interface="socketcan")

    def __iter__(self):
        for msg in self._bus:
            payload = msg.data.hex().upper()
            yield CanFrame(time.monotonic(), msg.arbitration_id,
                           msg.dlc, payload)

    def close(self):
        self._bus.shutdown()


class SimSource:
    """Barramento simulado em processo.

    `scheduled`: lista de (offset_s, arb_id, payload_hex, meta) já ordenada
    ou não; offset_s é o tempo relativo ao início da execução. `speed`
    comprime o tempo (speed=10 -> 10x mais rápido) para testes; speed=1
    reproduz em tempo real.
    """

    def __init__(self, scheduled, speed: float = 1.0):
        self._events = sorted(scheduled, key=lambda e: e[0])
        self._speed = speed

    def __iter__(self):
        t0 = time.monotonic()
        for offset, arb_id, payload, meta in self._events:
            target = t0 + offset / self._speed
            now = time.monotonic()
            if target > now:
                time.sleep(target - now)
            yield CanFrame(time.monotonic(), arb_id,
                           len(payload) // 2, payload, meta or {})

    def close(self):
        pass
