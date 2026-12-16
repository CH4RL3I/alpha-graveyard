import sys

import numpy as np
import pandas as pd
import pytest

from bench import run_bench as bench


def test_nautilus_final_is_checked_against_whole_share_accounting(capsys):
    bars = pd.DataFrame({"open": [101.03, 105.07, 80.03, 76.11]})
    target = np.array([True, False, True, True])
    # 989 shares sold on bar 2, then 1,297 shares marked at $76.11 with $42.83 in cash.
    expected = {"engine": "nautilus", "fills": 3, "final": 98_757.50}
    assert bench.check([expected], bars, target) == 0
    wrong_final = {**expected, "final": 70_000.0}
    assert bench.check([wrong_final], bars, target) == 1
    assert "differs from whole-share reference 98757.50" in capsys.readouterr().err


def test_hftbacktest_checks_actual_fills_and_unrounded_fees(capsys):
    bars = pd.DataFrame({"open": [101.03, 105.01, 80.03, 76.11]})
    target = np.array([True, False, True, True])
    expected = {"engine": "hftbacktest", "fills": 3, "final": 98_685.78054}
    assert bench.check([expected], bars, target) == 0
    assert bench.check([{**expected, "final": 98_685.79}], bars, target) == 1
    assert "HftBacktest final value" in capsys.readouterr().err
    assert bench.check([{**expected, "fills": 2}], bars, target) == 1
    error = capsys.readouterr().err
    assert "HftBacktest fill count 2 differs from whole-share reference 3" in error


@pytest.mark.parametrize(("column", "price"), [("open", float("inf")), ("close", float("inf")),
                                                ("close", float("nan")), ("open", 0.001)])
def test_load_rejects_nonfinite_or_nonpositive_prices(tmp_path, column, price):
    count = bench.LOOKBACK + 3
    bars = pd.DataFrame({
        "date": pd.bdate_range("2023-01-02", periods=count),
        "open": 100.0,
        "high": 100.0,
        "low": 100.0,
        "close": 100.0,
        "volume": 1000,
    })
    bars.loc[bench.LOOKBACK, column] = price
    path = tmp_path / "spy.csv"
    bars.to_csv(path, index=False)
    with pytest.raises(ValueError, match="opens and closes must be finite and positive"):
        bench.load(path)


@pytest.mark.parametrize(
    ("second", "message"),
    [
        ({"fills": 4, "final": float("nan")}, "non-finite final value"),
        ({"fills": 2, "final": 105_000.0}, "repeat run differs"),
        ({"fills": 4, "final": 104_000.0}, "repeat run differs"),
    ],
)
def test_main_rejects_invalid_repeat_result(monkeypatch, capsys, second, message):
    bars = pd.DataFrame({"open": [100.0]}, index=pd.bdate_range("2023-01-02", periods=1))
    runs = iter([{"fills": 4, "final": 105_000.0}, second])
    monkeypatch.setattr(bench, "load", lambda _: (bars, np.array([False])))
    monkeypatch.setitem(bench.ENGINES, "ref", lambda *_: next(runs))
    monkeypatch.setattr(sys, "argv", ["run_bench.py", "--engines", "ref"])

    assert bench.main() == 1
    output = capsys.readouterr()
    assert message in output.out
    assert '"run2_s"' not in output.out
    assert "engine failed: ref" in output.err
