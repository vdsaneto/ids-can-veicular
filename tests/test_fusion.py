"""Testes da fusão por máximo calibrado (EC)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from detection.fusion import ECDF, MaxCalFusion  # noqa: E402


def test_scale_of_components_does_not_matter():
    rng = np.random.default_rng(0)
    rf_ref = rng.uniform(0, 0.1, 10_000)          # probabilidades baixas
    st_ref = rng.choice([0.0, 1e6], 10_000, p=[0.98, 0.02])  # piso do MAD
    f = MaxCalFusion(rf_ref, st_ref)
    # RF no topo da referência vence um estatístico com 1 quadro a mais
    s = f(np.array([0.5, 0.05, 0.05]), np.array([0.0, 1e6, 0.0]))
    assert s[0] > s[1] > s[2]
    assert s[0] >= 1.0


def test_unknown_id_propagates_and_ref_ignores_inf():
    f = MaxCalFusion(np.array([0.1, 0.2, np.inf]), np.array([1.0, 2.0]))
    assert len(f.ecdfs[0].ref) == 2
    s = f(np.array([np.inf, 0.0]), np.array([0.0, np.inf]))
    assert np.isinf(s).all()


def test_theta_from_reference_gives_nominal_fpr():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=50_000), rng.exponential(size=50_000)
    f = MaxCalFusion(a, b)
    ref = f(a, b)
    th = np.quantile(ref, 0.999)
    a2, b2 = rng.normal(size=200_000), rng.exponential(size=200_000)
    fpr = (f(a2, b2) > th).mean()
    assert 0.0005 < fpr < 0.002


def test_tie_break_by_minimum():
    f = MaxCalFusion(np.arange(10.0), np.arange(10.0))
    s = f(np.array([9.0, 9.0]), np.array([9.0, 0.0]))
    assert s[0] > s[1]


def test_ecdf_and_errors():
    e = ECDF(np.array([1.0, 2.0, 3.0, 4.0]))
    assert list(e(np.array([0.0, 2.0, 10.0]))) == [0.0, 0.25, 1.0]
    with pytest.raises(ValueError):
        ECDF(np.array([np.inf]))
    with pytest.raises(ValueError):
        MaxCalFusion(np.arange(3.0))


def test_tied_benign_top_does_not_absorb_other_component():
    """D81: 3 % do benigno no máximo do estatístico (1 quadro) não pode
    empatar com um RF acima de todo o benigno."""
    rng = np.random.default_rng(2)
    n = 20_000
    st_ref = np.where(rng.random(n) < 0.03, 1e6, 0.0)
    rf_ref = rng.uniform(0, 0.2, n)
    f = MaxCalFusion(rf_ref, st_ref)
    th = np.quantile(f(rf_ref, st_ref), 0.999)
    s = f(np.array([1.0, 0.1, 0.1]), np.array([0.0, 1e6, 2e6]))
    assert s[0] > th          # RF acima de todo o benigno: alerta
    assert s[1] <= th         # 1 quadro (comum no benigno): sem alerta
    assert s[2] > th          # 2 quadros (acima do benigno): alerta
