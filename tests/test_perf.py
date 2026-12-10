import numpy as np
import pytest

from stratgen.engine import perf


def test_perf_compounds_daily_returns_and_annualizes_sample_volatility():
    returns = np.tile([0.10, -0.05], 126)
    result = perf(returns)

    assert result["cagr"] == pytest.approx((1.10 * 0.95) ** 126 - 1)
    assert result["vol"] == pytest.approx(0.075 * 252 / np.sqrt(251))
    assert result["sharpe"] == pytest.approx(np.sqrt(251) / 3)
    assert result["max_dd"] == pytest.approx(-0.05)


def test_perf_counts_a_first_session_loss_as_drawdown():
    result = perf(np.array([-0.20, 0.25]))
    assert result["cagr"] == pytest.approx(0.0)
    assert result["max_dd"] == pytest.approx(-0.20)
