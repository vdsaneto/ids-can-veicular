"""Testes das linhas de ausência para IDs periódicos esperados (D57)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from detection.baseline import SCORE_FEATURES, build_profile, score  # noqa: E402
from features.absent import add_absent_rows, learn_expected  # noqa: E402
from features.extract import extract_capture  # noqa: E402

PERIOD = 0.01  # 100 Hz


def _capture(n_s, ids_on, mode_ids=(), mode_off=(), drop=None, t0=0.0):
    """Captura sintética: IDs periódicos a 100 Hz. `mode_ids` somem nas
    janelas [a, b) de `mode_off`; `drop` = (id, a, b) suprime um ID."""
    rows = []
    for arb in list(ids_on) + list(mode_ids):
        for k in range(int(n_s / PERIOD)):
            t = t0 + k * PERIOD + 0.0003 * (arb % 7)
            sec = int(t - t0)
            if arb in mode_ids and any(a <= sec < b for a, b in mode_off):
                continue
            if drop and arb == drop[0] and drop[1] <= sec < drop[2]:
                continue
            rows.append((t, arb, 1, f"{k % 256:02X}", 0, 0))
    rows.append((t0 + n_s + 0.5, ids_on[0], 1, "00", 0, 0))
    df = pd.DataFrame(rows, columns=["timestamp", "arb_id", "dlc", "payload",
                                     "label", "segment"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df.astype({"timestamp": np.float64, "arb_id": np.uint16,
                      "dlc": np.uint8, "label": np.int8, "segment": np.int32})


def test_supressao_completa_gera_linha_com_contagem_zero():
    ids = [0x100, 0x110, 0x120, 0x130]
    prof_rows, prof_bus, _ = extract_capture(_capture(30, ids), 1.0)
    spec = learn_expected([prof_rows], [prof_bus])
    assert sorted(spec["groups"][0]["expected"]) == ids

    atk_rows, atk_bus, _ = extract_capture(
        _capture(20, ids, drop=(0x120, 5, 10)), 1.0)
    assert not ((atk_rows["arb_id"] == 0x120) & atk_rows["win"].between(5, 9)).any()
    aug = add_absent_rows(atk_rows, atk_bus, spec)
    ab = aug[aug["absent"]]
    assert set(ab["arb_id"]) == {0x120}
    assert sorted(ab["win"]) == [5, 6, 7, 8, 9]
    assert (ab["n_frames"] == 0).all() and (ab["freq_hz"] == 0).all()
    assert ab["mean_iat"].isna().all() and (ab["label_attack"] == 0).all()
    # nenhuma linha original foi perdida ou alterada
    pd.testing.assert_frame_equal(
        aug[~aug["absent"]].drop(columns="absent").reset_index(drop=True),
        atk_rows.sort_values(["segment", "win", "arb_id"]).reset_index(drop=True),
        check_dtype=False)


def test_bilateral_ve_ausencia_unilateral_nao():
    ids = [0x100, 0x110, 0x120, 0x130]
    prof_rows, prof_bus, _ = extract_capture(_capture(30, ids), 1.0)
    spec = learn_expected([prof_rows], [prof_bus])
    prof = build_profile([add_absent_rows(prof_rows, prof_bus, spec)])
    atk_rows, atk_bus, _ = extract_capture(
        _capture(20, ids, drop=(0x120, 5, 10)), 1.0)
    aug = add_absent_rows(atk_rows, atk_bus, spec)
    bi = score(aug, prof, SCORE_FEATURES, "bilateral")
    uni = score(aug, prof, SCORE_FEATURES, "freq_upper")
    m = bi["absent"].to_numpy()
    assert (bi["score"].to_numpy()[m] > 1e6).all()
    assert (uni["score"].to_numpy()[m] == 0).all()


def test_modo_com_grupo_ausente_nao_gera_linhas():
    """Grupo de 3 IDs que some junto em blocos (segundo modo do veículo):
    a ausência do grupo inteiro é o modo, não supressão."""
    base = [0x100, 0x110, 0x120]
    mode = [0x200, 0x210, 0x220]
    prof_rows, prof_bus, _ = extract_capture(
        _capture(60, base, mode, mode_off=[(10, 25)]), 1.0)
    spec = learn_expected([prof_rows], [prof_bus])
    groups = {tuple(sorted(g["members"])) for g in spec["groups"]}
    assert tuple(base) in groups and tuple(mode) in groups
    test_rows, test_bus, _ = extract_capture(
        _capture(30, base, mode, mode_off=[(5, 15)]), 1.0)
    assert not add_absent_rows(test_rows, test_bus, spec)["absent"].any()
    # suprimir 1 ID do grupo de modo ativo continua visível
    s_rows, s_bus, _ = extract_capture(
        _capture(30, base, mode, drop=(0x210, 20, 25)), 1.0)
    ab = add_absent_rows(s_rows, s_bus, spec)
    assert sorted(ab.loc[ab["absent"], "win"]) == [20, 21, 22, 23, 24]


def test_grupo_pequeno_nao_gera_linhas():
    base = [0x100, 0x110, 0x120]
    mode = [0x200, 0x210]  # 2 membros: voto da maioria não protege
    prof_rows, prof_bus, _ = extract_capture(
        _capture(60, base, mode, mode_off=[(10, 25)]), 1.0)
    spec = learn_expected([prof_rows], [prof_bus])
    assert sorted(spec["discarded"]["small_groups"]) == mode


def test_id_de_1hz_e_periodico_e_supressao_visivel():
    """ID de 1 Hz tem um IAT por janela (std_iat sempre NaN); antes da D65
    caía em 'não periódico' e a supressão dele ficava invisível."""
    ids = [0x100, 0x110, 0x120]
    rows = []
    for n_s, drop in ((40, None), (30, (12, 18))):
        df = _capture(n_s, ids)
        slow = [(k + 0.5 + 0.0002 * (k % 3), 0x07F, 1, "00", 0, 0)
                for k in range(n_s)
                if not (drop and drop[0] <= k < drop[1])]
        df = pd.concat([df, pd.DataFrame(slow, columns=df.columns)])
        df = df.sort_values("timestamp").reset_index(drop=True).astype(
            {"arb_id": np.uint16, "dlc": np.uint8, "label": np.int8,
             "segment": np.int32})
        rows.append(extract_capture(df, 1.0))
    (prof_rows, prof_bus, _), (atk_rows, atk_bus, _) = rows
    assert prof_rows.loc[prof_rows["arb_id"] == 0x07F, "std_iat"].isna().all()
    spec = learn_expected([prof_rows], [prof_bus])
    assert 0x07F in spec["groups"][0]["expected"]
    ab = add_absent_rows(atk_rows, atk_bus, spec)
    got = ab.loc[ab["absent"] & (ab["arb_id"] == 0x07F), "win"]
    assert sorted(got) == list(range(12, 18))


def test_extracao_aceita_payload_vazio():
    """DLC 0 (fuzzing do ctt) não pode quebrar a dinâmica de payload."""
    df = _capture(5, [0x100, 0x110, 0x120])
    vaz = pd.DataFrame([(k * 0.1 + 0.05, 0x300, 0, "", 1, 0)
                        for k in range(40)], columns=df.columns)
    df = pd.concat([df, vaz]).sort_values("timestamp").reset_index(drop=True)
    df = df.astype({"arb_id": np.uint16, "dlc": np.uint8, "label": np.int8,
                    "segment": np.int32})
    rows, _, _ = extract_capture(df, 1.0)
    r = rows[rows["arb_id"] == 0x300]
    assert len(r) == 4 and r["mean_ham_bits"].isna().all()
    assert (r["n_frames"] == 10).all()
