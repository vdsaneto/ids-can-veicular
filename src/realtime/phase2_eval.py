"""Fase 2 — Contabilidade de latência de detecção e FP entre IDs ao vivo.

Dado o fluxo de alertas (com t_mono e arb_id) e o ground-truth do ataque
injetado (tipo, instante de início em relógio monotônico, ID alvo, janela),
computa:
- latency_s: tempo entre o início do ataque e o PRIMEIRO alerta que
  identifica o ataque (no ID alvo; ou qualquer alerta de ID desconhecido no
  caso de fuzzing/DoS, cujos IDs injetados não têm perfil).
- detected: se houve tal alerta durante a janela de ataque (+ folga).
- fp_other_ids: nº de IDs benignos distintos (conhecidos, != alvo) que
  alertaram durante a janela de ataque — a métrica central do TCC medida ao
  vivo (seção 9 do CONTEXTO_PROJETO.md).
- fp_before: alertas antes do início do ataque (falsos positivos de fundo).
"""


def score_run(alerts: list, attack_start_mono: float, attack_end_mono: float,
              target_id, attack_type: str, grace_s: float = 1.0) -> dict:
    detect_alerts = []
    fp_ids = set()
    fp_before = 0
    for a in alerts:
        t, aid = a["t_mono"], a["arb_id"]
        if t < attack_start_mono:
            fp_before += 1
            continue
        if t > attack_end_mono + grace_s:
            continue
        is_target = (
            (target_id is not None and aid == target_id) or
            (attack_type in ("fuzzing", "dos") and a["reason"] == "unknown_id")
        )
        if is_target:
            detect_alerts.append(a)
        elif target_id is None or aid != target_id:
            fp_ids.add(aid)

    first = min(detect_alerts, key=lambda a: a["t_mono"]) if detect_alerts \
        else None
    return {
        "attack_type": attack_type,
        "target_id": (f"0x{target_id:03X}" if target_id is not None else None),
        "detected": first is not None,
        "latency_s": (first["t_mono"] - attack_start_mono) if first else None,
        "detection_reason": first["reason"] if first else None,
        "fp_other_ids_during_attack": sorted(f"0x{i:03X}" for i in fp_ids),
        "n_fp_other_ids": len(fp_ids),
        "n_alerts_before_attack": fp_before,
        "n_target_alerts": len(detect_alerts),
    }
