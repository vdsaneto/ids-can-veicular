#!/usr/bin/env python3
"""Investigação — de que depende a latência de detecção na Fase 2 (Ponto 1).

Pergunta: por que DoS (~94 ms) e Fuzzing (~0,1 ms) — detectados pela MESMA
regra de "ID desconhecido" — apresentaram latências tão diferentes numa
execução única em vcan0?

Hipótese a testar: a latência de uma detecção limitada pela janela deslizante
é o *offset de fase* entre o início do ataque e o próximo tick de avaliação
(a cada `stride` = 100 ms), e NÃO uma propriedade do tipo de ataque. Se for
isso, variando só a fase, DoS e Fuzzing produzem a MESMA função latência↔fase,
e os valores de execução única (94 ms, 0,1 ms) são apenas amostras de uma
distribuição ~uniforme em (0, stride].

Método (determinístico, sem vcan): alimenta a `SlidingWindowIDS` com
timestamps sintéticos controlados — tráfego benigno de IDs conhecidos +
injeção de IDs desconhecidos começando em `attack_start`. Varre a fase de
`attack_start` dentro de um passo de avaliação e mede a latência.
"""

import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from realtime.framesource import CanFrame  # noqa: E402
from realtime.streaming import LiveDetector, SlidingWindowIDS  # noqa: E402

STRIDE = 0.1
WINDOW = 1.0
WARMUP = 1.0


def run_scenario(detector, attack_type, attack_start, known_id=0x0D0,
                 duration=0.5):
    """Simula um cenário e retorna a latência (s) da 1ª detecção por
    ID desconhecido. Timestamps sintéticos (relógio lógico)."""
    ids = SlidingWindowIDS(detector, window_s=WINDOW, stride_s=STRIDE)
    # tráfego benigno de fundo: um ID conhecido a 100 Hz de t=0 até o fim
    events = []
    t = 0.0
    end = attack_start + duration
    while t < end:
        events.append((t, known_id, "0011223344556677"))
        t += 0.01
    # injeção de IDs desconhecidos a partir de attack_start
    t = attack_start
    rng = np.random.RandomState(0)
    if attack_type == "dos":              # 1 ID desconhecido (0x000) a 1000 Hz
        while t < end:
            events.append((t, 0x000, "FFFFFFFFFFFFFFFF"))
            t += 0.001
    elif attack_type == "fuzzing":        # muitos IDs aleatórios a 500 Hz
        while t < end:
            events.append((t, int(rng.randint(0x100, 0x7FF)),
                           "".join(f"{rng.randint(0,255):02X}" for _ in range(8))))
            t += 0.002
    events.sort(key=lambda e: e[0])

    first_detect = None
    for ts, aid, payload in events:
        fr = CanFrame(ts, aid, len(payload) // 2, payload)
        for al in ids.push(fr):
            if al["reason"] == "unknown_id" and al["t_mono"] >= attack_start:
                if first_detect is None:
                    first_detect = al["t_mono"]
    return (first_detect - attack_start) if first_detect is not None else None


def main():
    art = joblib.load(ROOT / "models" / "detector_road.joblib")
    det = LiveDetector(art)
    # 0x0D0 é conhecido (está no perfil ROAD); 0x000 e aleatórios não são.
    assert 0x0D0 in det._known and 0x000 not in det._known

    # varre a fase de início do ataque dentro de um passo de avaliação
    base = 3.0  # bem depois do warm-up
    phases = np.linspace(0.0, STRIDE, 21, endpoint=False)
    print(f"stride={STRIDE*1000:.0f} ms  |  varrendo a fase de início do "
          f"ataque em {len(phases)} pontos\n")
    print(f"{'fase (ms)':>10} | {'lat DoS (ms)':>12} | {'lat Fuzzing (ms)':>16}")
    print("-" * 44)
    lat_dos, lat_fuz = [], []
    for ph in phases:
        ld = run_scenario(det, "dos", base + ph)
        lf = run_scenario(det, "fuzzing", base + ph)
        lat_dos.append(ld * 1000)
        lat_fuz.append(lf * 1000)
        print(f"{ph*1000:10.1f} | {ld*1000:12.1f} | {lf*1000:16.1f}")

    lat_dos, lat_fuz = np.array(lat_dos), np.array(lat_fuz)
    print("\n=== Síntese ===")
    print(f"DoS:     latência min={lat_dos.min():.1f} max={lat_dos.max():.1f} "
          f"média={lat_dos.mean():.1f} ms")
    print(f"Fuzzing: latência min={lat_fuz.min():.1f} max={lat_fuz.max():.1f} "
          f"média={lat_fuz.mean():.1f} ms")
    print(f"Diferença máxima DoS vs Fuzzing na MESMA fase: "
          f"{np.abs(lat_dos - lat_fuz).max():.3f} ms")
    print(f"Correlação com (stride - fase): "
          f"DoS={np.corrcoef(lat_dos, (STRIDE-phases)*1000)[0,1]:.4f}")


if __name__ == "__main__":
    main()
