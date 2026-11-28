"""Testes unitários do núcleo de tempo real (Fase 2)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from attacks.injector import build_attack_schedule
from realtime.framesource import CanFrame, parse_candump_log_line
from realtime.phase2_eval import score_run
from realtime.streaming import window_features_for_id


def test_parse_candump_line():
    r = parse_candump_log_line("(1110000000.000001) can0 0F4#960C010204B10240")
    assert r == (1110000000.000001, 0x0F4, "960C010204B10240")
    assert parse_candump_log_line("lixo") is None
    assert parse_candump_log_line("") is None


def test_window_features_freq_e_entropia():
    # 3 frames em janela de 1s -> freq 3; payloads 00->01->03: hamming 1,1
    frames = [(0.0, "00", 1), (0.4, "01", 1), (0.8, "03", 1)]
    f = window_features_for_id(frames, 1.0)
    assert f["freq_hz"] == pytest.approx(3.0)
    assert f["mean_iat"] == pytest.approx(0.4)
    assert f["min_iat"] == pytest.approx(0.4)
    assert f["mean_ham_bits"] == pytest.approx(1.0)
    # entropia dos bytes {0x00,0x01,0x03}: 3 símbolos equiprováveis
    assert f["payload_entropy_bits"] == pytest.approx(np.log2(3))


def test_window_features_frame_unico():
    f = window_features_for_id([(0.0, "ABCD", 2)], 1.0)
    assert f["freq_hz"] == pytest.approx(1.0)
    assert np.isnan(f["mean_iat"])
    assert np.isnan(f["mean_ham_bits"])


def test_injector_dos_ground_truth():
    ev = build_attack_schedule("dos", start_s=5.0, duration_s=1.0,
                               rate_hz=1000.0)
    assert len(ev) == 1000
    assert all(e[1] == 0x000 for e in ev)              # ID de prioridade máxima
    assert all(e[3]["attack"] == "dos" for e in ev)
    assert ev[0][0] == 5.0 and ev[-1][0] < 6.0


def test_injector_fuzzing_reprodutivel():
    a = build_attack_schedule("fuzzing", 0.0, 0.1, rate_hz=100.0, seed=7)
    b = build_attack_schedule("fuzzing", 0.0, 0.1, rate_hz=100.0, seed=7)
    assert [e[1] for e in a] == [e[1] for e in b]      # seed fixa -> igual
    assert len({e[1] for e in a}) > 1                  # IDs variados


def test_injector_spoofing_alvo():
    ev = build_attack_schedule("spoofing", 0.0, 1.0, rate_hz=100.0,
                               target_id=0x0D0)
    assert all(e[1] == 0x0D0 for e in ev)
    assert all(e[3]["target_id"] == 0x0D0 for e in ev)


def test_score_run_latencia_e_fp():
    # ataque em [10, 12]; alerta no alvo em 10.3 -> latência 0.3; um FP em
    # ID benigno diferente; um alerta antes do ataque
    alerts = [
        {"t_mono": 9.5, "arb_id": 0x111, "reason": "rf"},        # fp_before
        {"t_mono": 10.3, "arb_id": 0x0D0, "reason": "rf"},       # detecção
        {"t_mono": 10.5, "arb_id": 0x222, "reason": "rf"},       # fp_other
        {"t_mono": 10.9, "arb_id": 0x0D0, "reason": "rf"},       # alvo de novo
    ]
    r = score_run(alerts, 10.0, 12.0, target_id=0x0D0,
                  attack_type="spoofing")
    assert r["detected"] is True
    assert r["latency_s"] == pytest.approx(0.3)
    assert r["n_fp_other_ids"] == 1
    assert r["fp_other_ids_during_attack"] == ["0x222"]
    assert r["n_alerts_before_attack"] == 1


def test_score_run_dos_por_id_desconhecido():
    alerts = [{"t_mono": 5.2, "arb_id": 0x000, "reason": "unknown_id"}]
    r = score_run(alerts, 5.0, 6.0, target_id=0x000, attack_type="dos")
    assert r["detected"] and r["latency_s"] == pytest.approx(0.2)
