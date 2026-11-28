"""Testes do estatístico com calibração por feature (D72)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from detection.stat_cal import CalibratedMax  # noqa: E402


def frame(zf, zm, unknown=None):
    n = len(zf)
    return pd.DataFrame({
        "z_freq_hz": zf, "z_mean_iat": zm,
        "unknown_id": unknown if unknown is not None else [False] * n,
        "label_unknown": [False] * n})


def test_scale_of_one_feature_does_not_mask_the_other():
    rng = np.random.default_rng(0)
    # freq: piso do MAD (0 ou 1e6); intervalo: z ~ N(0, 1)
    ref = frame(rng.choice([0.0, 1e6], 5000, p=[0.97, 0.03]),
                rng.normal(0, 1, 5000))
    cm = CalibratedMax(ref, ["freq_hz", "mean_iat"], "freq_upper")
    s = cm(frame([0.0, 0.0, 1e6], [0.5, -50.0, 0.0]))
    # desvio de 50 MADs no intervalo supera o quadro a mais, comum no benigno
    assert s[1] > s[2] > s[0]
    assert s[1] > 1.0


def test_direction_and_unknown_id():
    ref = frame(np.zeros(100), np.linspace(-3, 3, 100))
    cm = CalibratedMax(ref, ["freq_hz", "mean_iat"], "rate_upper")
    s = cm(frame([0.0, 0.0, 0.0], [10.0, -10.0, 0.0],
                 unknown=[False, False, True]))
    # rate_upper: só intervalo para baixo conta
    assert s[1] > s[0]
    assert np.isinf(s[2])
