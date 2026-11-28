"""Testes unitários da extração de features (Etapa 02)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from features.extract import extract_capture


def _df(rows):
    df = pd.DataFrame(rows, columns=["timestamp", "arb_id", "dlc", "payload",
                                     "label", "segment"])
    df["timestamp"] = df["timestamp"].astype(np.float64)
    df["arb_id"] = df["arb_id"].astype(np.uint16)
    df["dlc"] = df["dlc"].astype(np.uint8)
    df["label"] = df["label"].astype(np.int8)
    df["segment"] = df["segment"].astype(np.int32)
    return df


def test_entropia_payload_conhecida():
    # 2 frames de 1 byte: valores 0x00 e 0x01 -> distribuição uniforme em 2
    # símbolos sobre 2 bytes -> H = 1 bit. Duração do segmento: 2.5s -> 2
    # janelas completas de 1s; frames em [0,1) para cair na janela 0.
    df = _df([
        (0.10, 0x100, 1, "00", 0, 0),
        (0.20, 0x100, 1, "01", 0, 0),
        (2.50, 0x100, 1, "00", 0, 0),  # estende o span p/ 2 janelas completas
    ])
    per_id, bus, dropped = extract_capture(df, 1.0)
    row = per_id[(per_id["win"] == 0)].iloc[0]
    assert row["n_frames"] == 2
    assert row["payload_entropy_bits"] == pytest.approx(1.0)
    # payload constante -> H = 0
    df2 = _df([
        (0.10, 0x100, 2, "AAAA", 0, 0),
        (0.20, 0x100, 2, "AAAA", 0, 0),
        (2.50, 0x100, 2, "AAAA", 0, 0),
    ])
    per_id2, _, _ = extract_capture(df2, 1.0)
    assert per_id2.iloc[0]["payload_entropy_bits"] == pytest.approx(0.0)


def test_janela_parcial_final_descartada():
    # span = 1.5s -> 1 janela completa; frames após 1.0s descartados
    df = _df([
        (0.10, 0x100, 1, "00", 0, 0),
        (0.90, 0x100, 1, "00", 0, 0),
        (1.40, 0x100, 1, "00", 0, 0),
        (1.60, 0x100, 1, "00", 0, 0),
    ])
    per_id, bus, dropped = extract_capture(df, 1.0)
    assert dropped == 2
    assert len(bus) == 1
    assert bus.iloc[0]["n_frames"] == 2


def test_iat_por_id_e_freq():
    df = _df([
        (0.00, 0x100, 1, "00", 0, 0),
        (0.10, 0x200, 1, "00", 0, 0),  # ID diferente não afeta IAT do 0x100
        (0.40, 0x100, 1, "00", 0, 0),
        (0.80, 0x100, 1, "00", 0, 0),
        (2.10, 0x100, 1, "00", 0, 0),
    ])
    per_id, _, _ = extract_capture(df, 1.0)
    r = per_id[(per_id["arb_id"] == 0x100) & (per_id["win"] == 0)].iloc[0]
    assert r["n_frames"] == 3
    assert r["freq_hz"] == pytest.approx(3.0)
    # IATs do 0x100 na janela 0: NaN (primeiro), 0.4, 0.4
    assert r["mean_iat"] == pytest.approx(0.4)
    assert r["min_iat"] == pytest.approx(0.4)


def test_janelas_nao_atravessam_segmentos():
    df = _df([
        (0.10, 0x100, 1, "00", 0, 0),
        (0.90, 0x100, 1, "00", 0, 0),
        (1.15, 0x100, 1, "00", 0, 0),   # span 1.05s -> 1 janela completa
        (100.00, 0x100, 1, "00", 0, 1),  # novo segmento re-ancora janela
        (100.90, 0x100, 1, "00", 0, 1),
        (101.15, 0x100, 1, "00", 0, 1),
    ])
    per_id, bus, _ = extract_capture(df, 1.0)
    assert set(bus["segment"]) == {0, 1}
    # IAT não propaga entre segmentos: primeiro frame do seg 1 tem IAT NaN
    r = per_id[(per_id["segment"] == 1) & (per_id["win"] == 0)].iloc[0]
    assert r["n_frames"] == 2
    assert r["mean_iat"] == pytest.approx(0.9)


def test_rotulos_janela():
    df = _df([
        (0.10, 0x100, 1, "00", 0, 0),
        (0.20, 0x100, 1, "FF", 1, 0),
        (0.30, 0x200, 1, "00", 0, 0),
        (1.50, 0x100, 1, "00", 0, 0),
    ])
    per_id, bus, _ = extract_capture(df, 1.0)
    r_atk = per_id[(per_id["arb_id"] == 0x100)].iloc[0]
    r_ben = per_id[(per_id["arb_id"] == 0x200)].iloc[0]
    assert r_atk["label_attack"] == 1 and r_atk["n_attack_frames"] == 1
    assert r_ben["label_attack"] == 0  # ID benigno na mesma janela sob ataque
    assert bus.iloc[0]["label_attack"] == 1


def test_rotulo_unknown_propaga():
    df = _df([
        (0.10, 0x100, 1, "00", -1, 0),
        (0.20, 0x100, 1, "00", -1, 0),
        (1.50, 0x100, 1, "00", -1, 0),
    ])
    per_id, bus, _ = extract_capture(df, 1.0)
    assert bool(per_id.iloc[0]["label_unknown"]) is True
    assert per_id.iloc[0]["label_attack"] == 0


def test_hamming_payload_consecutivo():
    # ID 0x100: payloads 00 -> 01 (1 bit), 01 -> 03 (1 bit); frames na
    # janela 0; último frame estende o span p/ fechar a janela
    df = _df([
        (0.10, 0x100, 1, "00", 0, 0),
        (0.20, 0x100, 1, "01", 0, 0),
        (0.30, 0x100, 1, "03", 0, 0),
        (2.50, 0x100, 1, "03", 0, 0),
    ])
    per_id, _, _ = extract_capture(df, 1.0)
    r = per_id[(per_id["win"] == 0)].iloc[0]
    assert r["mean_ham_bits"] == pytest.approx(1.0)
    assert r["frac_changing_bytes"] == pytest.approx(1.0)


def test_hamming_payload_constante_e_sem_pares():
    df = _df([
        (0.10, 0x100, 2, "AB12", 0, 0),
        (0.20, 0x100, 2, "AB12", 0, 0),
        (0.30, 0x200, 2, "FFFF", 0, 0),  # 1 frame só -> sem pares -> NaN
        (2.50, 0x100, 2, "AB12", 0, 0),
    ])
    per_id, _, _ = extract_capture(df, 1.0)
    r100 = per_id[(per_id["arb_id"] == 0x100) & (per_id["win"] == 0)].iloc[0]
    r200 = per_id[(per_id["arb_id"] == 0x200) & (per_id["win"] == 0)].iloc[0]
    assert r100["mean_ham_bits"] == pytest.approx(0.0)
    assert r100["frac_changing_bytes"] == pytest.approx(0.0)
    assert np.isnan(r200["mean_ham_bits"])
    assert np.isnan(r200["frac_changing_bytes"])


def test_hamming_nao_cruza_segmento():
    # payloads diferentes entre segmentos não geram par
    df = _df([
        (0.10, 0x100, 1, "00", 0, 0),
        (0.90, 0x100, 1, "00", 0, 0),
        (1.15, 0x100, 1, "00", 0, 0),
        (100.00, 0x100, 1, "FF", 0, 1),
        (100.90, 0x100, 1, "FF", 0, 1),
        (101.15, 0x100, 1, "FF", 0, 1),
    ])
    per_id, _, _ = extract_capture(df, 1.0)
    r = per_id[(per_id["segment"] == 1)].iloc[0]
    # se cruzasse, o par 00->FF daria 8 bits; dentro do seg 1 é constante
    assert r["mean_ham_bits"] == pytest.approx(0.0)
