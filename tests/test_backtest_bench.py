import json
import sys
from subprocess import CompletedProcess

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


def test_target_uses_only_previous_closes(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "LOOKBACK", 2)
    bars = pd.DataFrame({
        "date": pd.bdate_range("2023-01-02", periods=6),
        "open": 100.0,
        "high": 110.0,
        "low": 90.0,
        "close": [100.0, 100.0, 101.0, 101.0, 100.0, 100.0],
        "volume": 1000,
    })
    path = tmp_path / "spy.csv"
    bars.to_csv(path, index=False)
    _, target = bench.load(path)
    assert not target[bench.LOOKBACK]
    assert np.flatnonzero(target)[0] == bench.LOOKBACK + 1

    day = 3
    bars.loc[day, "close"] = 99.0
    bars.to_csv(path, index=False)
    _, changed = bench.load(path)
    assert np.flatnonzero(target != changed).tolist() == [day + 1]


def test_load_keeps_sessions_with_missing_unused_fields(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "LOOKBACK", 2)
    bars = pd.DataFrame({
        "date": pd.bdate_range("2023-01-02", periods=4),
        "open": 100.0,
        "high": [110.0, float("nan"), 110.0, 110.0],
        "low": 90.0,
        "close": [100.0, 100.0, 101.0, 101.0],
        "volume": 1000,
    })
    path = tmp_path / "spy.csv"
    bars.to_csv(path, index=False)

    loaded, target = bench.load(path)
    assert len(loaded) == len(bars)
    assert target.tolist() == [False, False, False, True]


@pytest.mark.parametrize(
    ("returncode", "stdout", "stderr", "messages"),
    [
        (1, "", "resolver failed\nno matching wheel", ("resolver failed", "no matching wheel")),
        (0, "invalid JSON", "", ("worker returned invalid JSON",)),
        (0, '[[{"fills": 0, "final": 100000}, 0.1]]', "", ("expected two benchmark runs",)),
    ],
)
def test_main_reports_hft_worker_failure(
    monkeypatch, capsys, returncode, stdout, stderr, messages,
):
    bars = pd.DataFrame({"open": [100.0]}, index=pd.bdate_range("2023-01-02", periods=1))

    def run_worker(args, **kwargs):
        assert args[0] == "uv"
        assert args[-1].endswith("hft_adapter.py")
        assert json.loads(kwargs["input"])["target"] == [False]
        return CompletedProcess(args, returncode, stdout, stderr)

    monkeypatch.setattr(bench, "load", lambda _: (bars, np.array([False])))
    monkeypatch.setattr(bench.subprocess, "run", run_worker)
    monkeypatch.setattr(sys, "argv", ["run_bench.py", "--engines", "hftbacktest"])

    assert bench.main() == 1
    output = capsys.readouterr()
    for message in messages:
        assert message in output.out
    assert '"run2_s"' not in output.out
    assert "engine failed: hftbacktest" in output.err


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
