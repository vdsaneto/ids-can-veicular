"""Testes unitários dos utilitários de ML (Etapa 04)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from detection.ml import ZCOLS, model_scores, split_hcrl_windows, zmatrix


def _scored(n, unknown=None):
    df = pd.DataFrame({c: np.random.RandomState(0).normal(size=n)
                       for c in ZCOLS})
    df["unknown_id"] = [False] * n if unknown is None else unknown
    df["label_unknown"] = False
    return df


def test_zmatrix_imputa_nan_com_zero():
    df = _scored(3)
    df.loc[1, ZCOLS[0]] = np.nan
    x = zmatrix(df)
    assert x.shape == (3, len(ZCOLS))
    assert x[1, 0] == 0.0


def test_model_scores_preserva_regra_id_desconhecido():
    class Fake:
        def score_samples(self, x):
            return np.zeros(len(x))
    df = _scored(3, unknown=[False, True, False])
    out = model_scores(Fake(), df, "iforest")
    assert np.isinf(out.loc[1, "score"])
    assert np.isfinite(out.loc[0, "score"])


def test_split_hcrl_temporal():
    per_id = pd.DataFrame({
        "segment": [0, 0, 0, 0, 1, 1],
        "win": [0, 0, 1, 2, 0, 1],
        "arb_id": [1, 2, 1, 1, 1, 1],
    })
    bus = pd.DataFrame({"segment": [0, 0, 0, 1, 1],
                        "win": [0, 1, 2, 0, 1]})
    tr, te, bus_tr, bus_te = split_hcrl_windows(per_id, bus, 0.6)
    # 60% de 5 janelas -> 3 primeiras janelas (0,0),(0,1),(0,2) no treino
    assert len(bus_tr) == 3 and len(bus_te) == 2
    assert set(map(tuple, tr[["segment", "win"]].values)) == {
        (0, 0), (0, 1), (0, 2)}
    assert set(map(tuple, te[["segment", "win"]].values)) == {(1, 0), (1, 1)}
