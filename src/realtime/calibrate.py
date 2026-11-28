"""Fase 2 — Calibração do limiar de operação NO REGIME DE STREAMING.

Achado da Etapa 05 (docs/05, 4.1): o detector calibrado na Fase 1 sobre
janelas tumbling (1 por segundo) super-alerta quando aplicado a janelas
deslizantes em tempo real (avaliações a cada 0,1 s), porque a janela
deslizante amostra a variância dos IDs — sobretudo os de baixa frequência —
com frequência ~10× maior e em posições arbitrárias. É um distribution shift
entre o regime de treino e o de implantação.

A correção padrão é selecionar o limiar de operação em tráfego BENIGNO
observado no MESMO regime de streaming (held-out do cenário de ataque). Esta
função roda uma captura benigna pela IDS e devolve os limiares nos quantis
pedidos, para rf_proba e para o score do baseline, considerando apenas IDs
conhecidos (IDs desconhecidos alertam por regra e não entram no limiar).
"""

import numpy as np

from realtime.framesource import SimSource
from realtime.streaming import SlidingWindowIDS


def collect_benign_scores(detector, schedule, window_s=1.0, stride_s=0.1,
                          speed=20.0):
    """Retorna arrays (rf_proba, baseline_score) de todas as avaliações de
    IDs conhecidos sobre a captura benigna (barramento simulado acelerado —
    a distribuição de features não depende de `speed`, só o nº de
    avaliações; speed alto acelera a calibração)."""
    ids = SlidingWindowIDS(detector, window_s, stride_s)
    rf, bl = [], []
    # instrumenta a IDS: reimplementa o laço de avaliação capturando scores
    # de todos os IDs (não só os que alertam)
    for frame in SimSource(schedule, speed=speed):
        t = frame.t_mono
        if ids._t_start is None:
            ids._t_start = t
            ids._next_eval = t + ids.warmup_s
        ids._buf[frame.arb_id].append((t, frame.payload, frame.dlc))
        if t >= ids._next_eval and (t - ids._t_start) >= ids.warmup_s:
            ids._evict(t)
            for aid, dq in ids._buf.items():
                if not dq or aid not in detector._known:
                    continue
                from realtime.streaming import window_features_for_id
                feats = window_features_for_id(list(dq), window_s)
                z, zmax = detector.zvector(aid, feats)
                proba = float(detector.rf.predict_proba(
                    z.reshape(1, -1))[0, 1])
                rf.append(proba)
                bl.append(zmax)
            ids._next_eval = t + stride_s
    return np.asarray(rf), np.asarray(bl)


def streaming_thetas(detector, schedule, quantiles=(0.99, 0.999),
                     window_s=1.0, stride_s=0.1, speed=20.0) -> dict:
    rf, bl = collect_benign_scores(detector, schedule, window_s, stride_s,
                                   speed)
    out = {"n_evals": int(len(rf))}
    for q in quantiles:
        out[f"theta_rf@q{q}"] = float(np.quantile(rf, q))
        out[f"theta_baseline@q{q}"] = float(np.quantile(bl, q))
    return out
