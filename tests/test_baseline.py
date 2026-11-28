"""Testes unitários do baseline estatístico e das métricas (Etapa 03)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from detection.baseline import MAD_FLOOR, build_profile, score
from detection.evaluate import compute_auc, evaluate_attack_capture


def _feat(rows):
    cols = ["segment", "win", "arb_id", "freq_hz", "mean_iat", "min_iat",
            "payload_entropy_bits", "label_attack", "label_unknown"]
    df = pd.DataFrame(rows, columns=cols)
    df["label_attack"] = df["label_attack"].astype(np.int8)
    df["label_unknown"] = df["label_unknown"].astype(bool)
    return df


BEN = _feat([
    (0, 0, 0x100, 100.0, 0.010, 0.009, 4.0, 0, False),
    (0, 1, 0x100, 100.0, 0.010, 0.009, 4.0, 0, False),
    (0, 2, 0x100, 102.0, 0.010, 0.009, 4.2, 0, False),
    (0, 3, 0x100, 98.0, 0.010, 0.009, 3.8, 0, False),
    (0, 0, 0x200, 10.0, 0.100, 0.090, 1.0, 0, False),
    (0, 1, 0x200, 10.0, 0.100, 0.090, 1.0, 0, False),
])


def test_perfil_mediana_e_mad():
    prof = build_profile([BEN])
    assert prof.loc[0x100, "freq_hz_med"] == pytest.approx(100.0)
    # MAD bruto de [100,100,102,98] = mediana(|x-100|) = 1.0 -> *1.4826
    assert prof.loc[0x100, "freq_hz_mad"] == pytest.approx(1.4826)
    # feature constante -> MAD com piso
    assert prof.loc[0x200, "freq_hz_mad"] == pytest.approx(MAD_FLOOR)


def test_perfil_recusa_traffego_nao_benigno():
    bad = BEN.copy()
    bad.loc[0, "label_attack"] = 1
    with pytest.raises(ValueError):
        build_profile([bad])


def test_score_bilateral():
    prof = build_profile([BEN])
    # entropia BAIXA (2.0 vs mediana 4.0) deve pontuar alto (desvio bilateral)
    t = _feat([(0, 9, 0x100, 100.0, 0.010, 0.009, 2.0, 0, False)])
    s = score(t, prof)
    assert s.loc[0, "score"] > 3.0
    assert s.loc[0, "z_payload_entropy_bits"] < 0  # direção preservada no z


def test_score_id_desconhecido_inf():
    prof = build_profile([BEN])
    t = _feat([(0, 9, 0x7FF, 1.0, np.nan, np.nan, 0.0, 1, False)])
    s = score(t, prof)
    assert np.isinf(s.loc[0, "score"]) and bool(s.loc[0, "unknown_id"])


def test_score_sem_features_disponiveis_vira_zero():
    prof = build_profile([BEN])
    t = _feat([(0, 9, 0x100, np.nan, np.nan, np.nan, np.nan, 0, False)])
    s = score(t, prof)
    assert s.loc[0, "score"] == 0.0


def test_auc_conhecida():
    assert compute_auc(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == 1.0
    assert compute_auc(np.array([1.0, 2.0]), np.array([3.0, 4.0])) == 0.0
    assert compute_auc(np.array([1.0]), np.array([1.0])) == 0.5  # empate
    auc = compute_auc(np.array([2.0, 0.5]), np.array([1.0, 1.5]))
    assert auc == pytest.approx(0.5)


def test_fp_other_conta_apenas_janelas_sob_ataque():
    prof = build_profile([BEN])
    # janela 0 sob ataque: ID 0x100 atacado (freq 2x), ID 0x200 normal
    # janela 1 benigna: ID 0x200 com desvio (deve contar em fpr_benign,
    # não em fp_other)
    t = _feat([
        (0, 0, 0x100, 200.0, 0.005, 0.004, 4.0, 1, False),
        (0, 0, 0x200, 10.0, 0.100, 0.090, 1.0, 0, False),
        (0, 1, 0x200, 20.0, 0.050, 0.045, 1.0, 0, False),
    ])
    bus = pd.DataFrame({"segment": [0, 0], "win": [0, 1],
                        "label_attack": np.array([1, 0], dtype=np.int8)})
    scored = score(t, prof)
    res = evaluate_attack_capture(scored, bus, {"t5": 5.0})
    assert res["n_rows_attacked"] == 1
    assert res["n_rows_other_in_attack_windows"] == 1
    assert res["at_theta"]["t5"]["recall_attacked"] == 1.0
    # ID 0x200 na janela de ataque estava normal -> FP_other = 0
    assert res["at_theta"]["t5"]["fp_other_in_attack_windows"] == 0.0
    # desvio na janela benigna aparece só em fpr_benign_windows
    assert res["at_theta"]["t5"]["fpr_benign_windows"] == 1.0
    # AUC cega olha a captura inteira: o FP plantado na janela benigna
    # (score enorme via MAD-piso) supera o score do ataque -> um par
    # concordante e um discordante -> AUC 0.5. É a propriedade desejada:
    # diferentemente da AUC restrita ao ID atacado (Argos-Car), a AUC cega
    # é penalizada por falsos positivos em qualquer ID/janela.
    assert res["auc_blind"] == 0.5


def test_score_freq_unilateral_ignora_queda():
    prof = build_profile([BEN])
    # 0x200 tem freq constante (MAD no piso): queda e aumento de 1 quadro
    t = _feat([(0, 9, 0x200, 9.0, 0.100, 0.090, 1.0, 0, False),
               (0, 9, 0x200, 11.0, 0.100, 0.090, 1.0, 0, False)])
    bi = score(t, prof)
    uni = score(t, prof, direction="freq_upper")
    assert bi.loc[0, "score"] > 1e5 and bi.loc[1, "score"] > 1e5
    assert uni.loc[0, "score"] == pytest.approx(0.0)   # queda não conta
    assert uni.loc[1, "score"] == pytest.approx(bi.loc[1, "score"])
    assert uni.loc[0, "z_freq_hz"] < 0                  # z mantém o sinal


def test_score_rate_upper_iat_so_para_baixo():
    prof = build_profile([BEN])
    t = _feat([(0, 9, 0x200, 10.0, 0.200, 0.090, 1.0, 0, False),
               (0, 9, 0x200, 10.0, 0.050, 0.090, 1.0, 0, False)])
    r = score(t, prof, direction="rate_upper")
    assert r.loc[0, "score"] == pytest.approx(0.0)      # IAT maior: ignora
    assert r.loc[1, "score"] > 1e3                      # IAT menor: alerta


def test_score_direcao_invalida():
    with pytest.raises(ValueError):
        score(BEN, build_profile([BEN]), direction="xyz")
