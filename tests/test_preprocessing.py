"""Testes unitários da Etapa 02 (parsing, rotulagem ROAD, segmentação).

Execução: .venv/bin/python -m pytest tests/ -q
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from preprocessing.parsers import (
    assign_segments,
    parse_hcrl_attack_csv,
    parse_road_log,
)
from preprocessing.road_labels import label_road_attack, payload_matches


# ---------- payload_matches ----------

def test_payload_match_exato():
    s = pd.Series(["595945450000FFFF", "595945450000FFFE"])
    m = payload_matches(s, "595945450000FFFF")
    assert m.tolist() == [True, False]


def test_payload_match_wildcards_nibble():
    s = pd.Series(["AABB04CCDDEEFF00", "AABB05CCDDEEFF00", "AABB04CC"])
    m = payload_matches(s, "XXXX04XXXXXXXXXX")
    # o terceiro tem tamanho errado (DLC 4) e não pode casar
    assert m.tolist() == [True, False, False]


def test_payload_match_caso_insensitivo_no_padrao():
    s = pd.Series(["ABCDEF0011223344"])
    assert payload_matches(s, "abcdefXXXXXXXXXX").tolist() == [True]


# ---------- label_road_attack ----------

def _df(ts, ids, payloads):
    return pd.DataFrame({
        "timestamp": np.array(ts, dtype=np.float64),
        "arb_id": np.array(ids, dtype=np.uint16),
        "dlc": np.uint8(8),
        "payload": payloads,
        "label": np.int8(0),
    })


def test_label_fabricacao_exige_janela_id_e_payload():
    # t0=100; janela [2,4] -> [102,104]
    df = _df(
        [100.0, 102.5, 102.6, 103.0, 105.0],
        [0x0D0, 0x0D0, 0x0D0, 0x111, 0x0D0],
        ["XX", "AABB04CCDDEEFF00", "AABB05CCDDEEFF00",
         "AABB04CCDDEEFF00", "AABB04CCDDEEFF00"],
    )
    meta = {"injection_id": "0xd0", "injection_data_str": "XXXX04XXXXXXXXXX",
            "injection_interval": [2.0, 4.0], "modified": False}
    # só o frame 1 (na janela, ID alvo, payload casa); frame 0 fora da janela,
    # frame 2 payload não casa, frame 3 ID errado, frame 4 fora da janela
    assert label_road_attack(df, meta).tolist() == [0, 1, 0, 0, 0]


def test_label_masquerade_ignora_payload():
    df = _df([100.0, 102.5, 103.0], [0x0D0, 0x0D0, 0x0D0],
             ["0000000000000000", "1111111111111111", "2222222222222222"])
    meta = {"injection_id": "0xd0", "injection_data_str": "XXXX04XXXXXXXXXX",
            "injection_interval": [2.0, 4.0], "modified": True}
    assert label_road_attack(df, meta).tolist() == [0, 1, 1]


def test_label_fuzzing_por_payload_ff():
    df = _df([100.0, 101.0, 101.5, 102.0],
             [0x0AA, 0x7FF, 0x0AA, 0x0AA],
             ["FFFFFFFFFFFFFFFF", "FFFFFFFFFFFFFFFF",
              "FFFFFFFFFFFFFF00", "FFFFFFFFFFFFFFFF"])
    meta = {"injection_id": "XXX", "injection_data_str": "FFFFFFFFFFFFFFFF",
            "injection_interval": [0.5, 1.6], "modified": False}
    # frame 0 fora da janela; 1 FF na janela; 2 payload != FF; 3 fora
    assert label_road_attack(df, meta).tolist() == [0, 1, 0, 0]


def test_label_accelerator_sem_injecao_vira_desconhecido():
    df = _df([100.0, 101.0], [0x0AA, 0x0BB],
             ["0000000000000000", "0000000000000000"])
    meta = {"injection_id": None, "injection_data_str": None,
            "injection_interval": None, "modified": False}
    assert label_road_attack(df, meta).tolist() == [-1, -1]


# ---------- segmentação ----------

def test_assign_segments_quebra_no_gap():
    ts = pd.Series([0.0, 0.001, 0.002, 5.0, 5.001, 200.0])
    seg = assign_segments(ts, gap_threshold=1.0)
    assert seg.tolist() == [0, 0, 0, 1, 1, 2]


# ---------- parsers (arquivos sintéticos) ----------

def test_parse_road_log(tmp_path):
    p = tmp_path / "x.log"
    p.write_text("(100.000001) can0 0F4#960C010204B10240\n"
                 "(100.000002) can0 7FF#DEAD\n")
    df = parse_road_log(p)
    assert df["arb_id"].tolist() == [0x0F4, 0x7FF]
    assert df["dlc"].tolist() == [8, 2]
    assert df["payload"].tolist() == ["960C010204B10240", "DEAD"]
    assert (df["label"] == 0).all()


def test_parse_road_log_linha_invalida(tmp_path):
    p = tmp_path / "x.log"
    p.write_text("(100.000001) can0 0F4#960C010204B10240\nlixo\n")
    with pytest.raises(ValueError):
        parse_road_log(p)


def test_parse_hcrl_attack_csv_dlc_variavel(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text(
        "1478198376.389427,0316,8,05,21,68,09,21,21,00,6f,R\n"
        "1478198376.389636,05f0,2,01,00,T\n"
    )
    df = parse_hcrl_attack_csv(p)
    assert df["arb_id"].tolist() == [0x316, 0x5F0]
    assert df["dlc"].tolist() == [8, 2]
    assert df["payload"].tolist() == ["05216809212100 6F".replace(" ", ""), "0100"]
    assert df["label"].tolist() == [0, 1]


def test_parse_hcrl_attack_csv_flag_invalida(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("1478198376.389427,0316,8,05,21,68,09,21,21,00,6f,Z\n")
    with pytest.raises(ValueError):
        parse_hcrl_attack_csv(p)
