"""Testes da regra de rótulo por intervalo para supressão (D58)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from features.extract_e3 import interval_labels  # noqa: E402


def _grid(n_win=10, ids=(0x100, 0x200), t0=100.0):
    per_id = pd.DataFrame([(0, w, i, t0 + w) for w in range(n_win) for i in ids],
                          columns=["segment", "win", "arb_id",
                                   "window_start_ts"])
    bus = pd.DataFrame([(0, w, t0 + w) for w in range(n_win)],
                       columns=["segment", "win", "window_start_ts"])
    return per_id, bus


def test_supressao_marca_so_o_alvo_e_separa_bordas():
    per_id, bus = _grid()
    iv = [{"kind": "suspension", "target_id": 0x100,
           "start": 102.5, "end": 106.0}]
    p, b = interval_labels(per_id, bus, iv)
    sup = p[p["label_suppr"] == 1]
    assert set(sup["arb_id"]) == {0x100}
    # janelas [102,103) .. [105,106) intersectam; [106,107) não (fim aberto)
    assert sorted(sup["win"]) == [2, 3, 4, 5]
    # [102,103) intersecta sem estar contida -> borda; [105,106) contida
    assert sorted(sup.loc[sup["edge"], "win"]) == [2]
    assert sorted(b.loc[b["attack_window"], "win"]) == [2, 3, 4, 5]
    assert sorted(b.loc[b["edge_window"], "win"]) == [2]
    # o outro ID da janela de ataque não é atacado (entra na FP_other)
    assert (p.loc[p["arb_id"] == 0x200, "label_suppr"] == 0).all()


def test_injecao_marca_janela_e_alvo_mas_nao_supressao():
    per_id, bus = _grid()
    iv = [{"kind": "injection", "target_id": 0x200,
           "start": 103.0, "end": 104.0}]
    p, b = interval_labels(per_id, bus, iv)
    assert (p["label_suppr"] == 0).all()
    assert sorted(p.loc[p["target_pair"], "win"]) == [3]
    assert not p.loc[p["target_pair"], "edge"].any()


def test_alvo_indefinido_marca_so_a_janela():
    per_id, bus = _grid()
    iv = [{"kind": "injection", "target_id": None,
           "start": 101.0, "end": 103.0}]
    p, b = interval_labels(per_id, bus, iv)
    assert not p["target_pair"].any()
    assert sorted(b.loc[b["attack_window"], "win"]) == [1, 2]
    assert np.all(p["label_suppr"] == 0)
