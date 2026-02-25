"""
Tests for src/risk/covariance.py

Run with: pytest tests/test_covariance.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.risk.covariance import (
    sample_cov,
    ledoit_wolf_cov,
    ewm_cov,
    estimate_covariance,
    condition_number,
    is_positive_definite,
)
from src.utils.config import load_config


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def returns():
    rng = np.random.default_rng(123)
    idx = pd.date_range("2015-01-01", periods=504, freq="B")
    data = rng.normal(0.0004, 0.012, (504, 10))
    return pd.DataFrame(data, index=idx, columns=[f"A{i}" for i in range(10)])


# ── sample_cov ────────────────────────────────────────────────────────────────

def test_sample_cov_shape(returns):
    cov = sample_cov(returns)
    assert cov.shape == (10, 10)


def test_sample_cov_symmetric(returns):
    cov = sample_cov(returns)
    np.testing.assert_array_almost_equal(cov.values, cov.values.T)


def test_sample_cov_positive_diagonal(returns):
    cov = sample_cov(returns)
    assert (np.diag(cov.values) > 0).all()


# ── ledoit_wolf_cov ───────────────────────────────────────────────────────────

def test_ledoit_wolf_cov_shape(returns):
    cov = ledoit_wolf_cov(returns)
    assert cov.shape == (10, 10)


def test_ledoit_wolf_cov_symmetric(returns):
    cov = ledoit_wolf_cov(returns)
    np.testing.assert_array_almost_equal(cov.values, cov.values.T)


def test_ledoit_wolf_better_conditioned_than_sample(returns):
    """Ledoit-Wolf should have equal or lower condition number than sample."""
    cov_sample = sample_cov(returns)
    cov_lw = ledoit_wolf_cov(returns)
    cn_sample = condition_number(cov_sample)
    cn_lw = condition_number(cov_lw)
    assert cn_lw <= cn_sample * 1.05  # allow 5% slack


def test_ledoit_wolf_positive_definite(returns):
    cov = ledoit_wolf_cov(returns)
    assert is_positive_definite(cov)


# ── ewm_cov ───────────────────────────────────────────────────────────────────

def test_ewm_cov_shape(returns):
    cov = ewm_cov(returns)
    assert cov.shape == (10, 10)


def test_ewm_cov_symmetric(returns):
    cov = ewm_cov(returns)
    np.testing.assert_array_almost_equal(cov.values, cov.values.T, decimal=10)


# ── estimate_covariance dispatcher ───────────────────────────────────────────

def test_estimate_covariance_default_is_ledoit_wolf(returns):
    cfg = load_config()
    assert cfg.covariance.default_estimator == "ledoit_wolf"
    cov = estimate_covariance(returns, cfg)
    cov_lw = ledoit_wolf_cov(returns, cfg)
    np.testing.assert_array_almost_equal(cov.values, cov_lw.values)


def test_estimate_covariance_sample(returns):
    cfg = load_config()
    cov = estimate_covariance(returns, cfg, estimator="sample")
    cov_expected = sample_cov(returns, cfg)
    np.testing.assert_array_almost_equal(cov.values, cov_expected.values)


def test_estimate_covariance_invalid(returns):
    cfg = load_config()
    with pytest.raises(ValueError, match="Unknown covariance estimator"):
        estimate_covariance(returns, cfg, estimator="magic")


# ── condition_number ──────────────────────────────────────────────────────────

def test_condition_number_identity():
    """Identity matrix has condition number 1."""
    eye = pd.DataFrame(np.eye(5))
    cn = condition_number(eye)
    assert abs(cn - 1.0) < 1e-6


def test_condition_number_warn_threshold(returns):
    cfg = load_config()
    cov = ledoit_wolf_cov(returns, cfg)
    cn = condition_number(cov)
    # LW-shrunk matrix should be well-conditioned for 10 assets
    assert cn < cfg.covariance.condition_number_warn
