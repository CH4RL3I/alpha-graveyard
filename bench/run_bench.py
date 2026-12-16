"""Backtest bench: 12m time-series momentum on SPY through three engines and a reference.

Same data (data/raw/SPY.csv daily OHLC), same signal, same timing, same cost.

Strategy: at the close of day t, long if close[t] / close[t-252] - 1 > 0, else flat.
The order fills at the OPEN of day t+1 (see src/stratgen/engine.py). All capital in or out.
Cost: 5 bps of traded value per fill (stratgen COST_BPS). Start capital 100,000. End value is
marked at the last open, matching stratgen's open-to-open returns.

Usage: uv run --no-project --python 3.12 --with-requirements bench/requirements.txt
       python bench/run_bench.py [--data path/to/SPY.csv] [--engines ENGINE_LIST]
Exit status 1 when an engine fails, a repeat differs, fill counts disagree, or an engine misses
its accounting reference.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from decimal import ROUND_HALF_UP, Decimal
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

LOOKBACK = 252
COST = 5.0 / 1e4
CASH = 100_000.0
VBT_TOL_PCT = 0.01  # allowed gap between vectorbt and the reference, in percentage points
BAR_VOLUME = 10**9  # synthetic liquidity per bar: a market order must fill in full at the open
HFT_HALF_SPREAD = 0.005  # one synthetic tick on either side of the open


def load(path: str):
    df = pd.read_csv(path, usecols=["date", "open", "close"], parse_dates=["date"])
    df = df.set_index("date").astype(float)
    # One price convention for every engine: opens in whole cents (Nautilus uses 2 decimals).
    df["open"] = df["open"].round(2)
    prices = df.to_numpy()
    if not (np.isfinite(prices) & (prices > 0.0)).all():
        raise ValueError(
            "opens and closes must be finite and positive after rounding opens to cents"
        )
    if len(df) <= LOOKBACK + 1:
        raise ValueError(f"need more than {LOOKBACK + 1} usable bars, got {len(df)}")
    if df.index.has_duplicates or not df.index.is_monotonic_increasing:
        raise ValueError(
            "dates must be unique and in ascending order (the signal looks back by row)"
        )
    close = df["close"].to_numpy()
    mom = np.full(len(df), np.nan)
    mom[LOOKBACK:] = close[LOOKBACK:] / close[:-LOOKBACK] - 1.0
    sig = np.nan_to_num(mom, nan=-1.0) > 0.0  # signal at close of day t
    # target[i] = desired holding from the open of day i = signal at close of day i-1
    target = np.zeros(len(df), dtype=bool)
    target[1:] = sig[:-1]
    return df, target


def timed(fn, *a):
    t = time.perf_counter()
    out = fn(*a)
    return out, time.perf_counter() - t


# ---------------------------------------------------------------- numpy reference
def run_ref(df, target):
    o = df["open"].to_numpy()
    r = np.zeros(len(o))
    r[1:] = o[1:] / o[:-1] - 1.0
    pos = target.astype(float)  # holding from open[i]; earns r[i+1]
    held = np.zeros(len(o))
    held[1:] = pos[:-1]
    turn = np.abs(np.diff(pos, prepend=0.0))
    # fee is charged on traded value at each fill (open of the day the position changes)
    # An all-in entry buys notional N with N * (1 + COST) = equity.
    # An exit sells the whole position and pays COST of the proceeds, as in vectorbt.
    eq = CASH
    for i in range(len(o)):
        if i > 0:
            eq *= 1.0 + held[i] * r[i]
        if turn[i] and pos[i] > 0.0:
            eq /= 1.0 + COST
        elif turn[i]:
            eq *= 1.0 - COST
    return {"fills": int(turn.sum()), "final": eq}


def run_whole_share_ref(df, target, *, round_fees=True, half_spread=0.0):
    """Track cash and whole shares independently of either event-driven engine."""
    cash, shares, fills = Decimal(str(CASH)), 0, 0
    rate, cent = Decimal(str(COST)), Decimal("0.01")
    spread = Decimal(str(half_spread))

    def fee(notional):
        value = notional * rate
        return value.quantize(cent, rounding=ROUND_HALF_UP) if round_fees else value

    for opening_price, want in zip(df["open"], target, strict=True):
        price = Decimal(str(opening_price))
        if want and shares == 0:
            price += spread
            shares = int(cash / (price * (1 + rate)))
            if shares:
                notional = shares * price
                cash -= notional + fee(notional)
                fills += 1
        elif not want and shares:
            price -= spread
            notional = shares * price
            cash += notional - fee(notional)
            shares = 0
            fills += 1
    return {"fills": fills, "final": float(cash + shares * Decimal(str(df["open"].iloc[-1])))}


# ---------------------------------------------------------------- vectorbt
def run_vectorbt(df, target):
    import vectorbt as vbt

    px = df["open"]
    prev = np.concatenate([[False], target[:-1]])
    entries = pd.Series(target & ~prev, index=df.index)
    exits = pd.Series(~target & prev, index=df.index)
    pf = vbt.Portfolio.from_signals(
        px, entries, exits, init_cash=CASH, fees=COST, size=np.inf, freq="1D"
    )
    # vectorbt closes the run at the last bar; an open position at the end is marked, not sold.
    return {"fills": int(pf.orders.count()), "final": float(pf.final_value())}


# ---------------------------------------------------------------- nautilus
def session_open_ns(index):
    opens = (index + pd.Timedelta(hours=9, minutes=30)).tz_localize("America/New_York")
    return opens.as_unit("ns").asi8


def run_nautilus(df, target):
    from nautilus_trader.backtest.engine import BacktestEngine, BacktestEngineConfig
    from nautilus_trader.backtest.models import FillModel, MakerTakerFeeModel
    from nautilus_trader.config import LoggingConfig
    from nautilus_trader.model.currencies import USD
    from nautilus_trader.model.data import Bar, BarType
    from nautilus_trader.model.enums import AccountType, OmsType, OrderSide
    from nautilus_trader.model.identifiers import InstrumentId, Symbol, Venue
    from nautilus_trader.model.instruments import Equity
    from nautilus_trader.model.objects import Money, Price, Quantity
    from nautilus_trader.trading.strategy import Strategy

    venue = Venue("XNAS")
    iid = InstrumentId(Symbol("SPY"), venue)
    inst = Equity(
        instrument_id=iid, raw_symbol=Symbol("SPY"), currency=USD, price_precision=2,
        price_increment=Price.from_str("0.01"), lot_size=Quantity.from_int(1),
        isin=None, ts_event=0, ts_init=0,
        maker_fee=Decimal(str(COST)), taker_fee=Decimal(str(COST)),
    )
    bt = BarType.from_str("SPY.XNAS-1-DAY-LAST-EXTERNAL")
    # session open 09:30 America/New_York (handles daylight saving), as UTC nanoseconds
    ts_open = session_open_ns(df.index)
    # Nautilus fills a market order at the price of the bar it is submitted on (the bar's close).
    # Daily OHLC bars would therefore fill at the signal day's close. So the feed is one bar per day
    # with O=H=L=C=open, stamped at the session open; the strategy acts on bar i with the target for
    # day i (signal from closes <= i-1, precomputed once and shared by all engines).
    bars = []
    for r, t0 in zip(df.itertuples(), ts_open, strict=True):
        p = Price(r.open, 2)
        bars.append(Bar(bt, p, p, p, p, Quantity.from_int(BAR_VOLUME), int(t0), int(t0)))
    tgt = target

    class Mom(Strategy):
        def __init__(self):
            super().__init__()
            self.i = 0

        def on_start(self):
            self.subscribe_bars(bt)

        def on_bar(self, bar):
            i = self.i
            self.i += 1
            want = bool(tgt[i])
            long = self.portfolio.is_net_long(iid)
            if want and not long:
                acct = self.portfolio.account(venue)
                eq = float(acct.balance_total(USD).as_double())
                # Buy the largest whole lot that leaves enough cash to pay the fee.
                qty = int(eq / (float(bar.close) * (1.0 + COST)))
                if qty > 0:
                    order = self.order_factory.market(iid, OrderSide.BUY, Quantity.from_int(qty))
                    self.submit_order(order)
            elif long and not want:
                self.close_all_positions(iid)

    logging = LoggingConfig(log_level="ERROR", bypass_logging=True)
    eng = BacktestEngine(BacktestEngineConfig(logging=logging))
    eng.add_venue(
        venue=venue, oms_type=OmsType.NETTING, account_type=AccountType.CASH,
        base_currency=USD, starting_balances=[Money(CASH, USD)], fill_model=FillModel(),
        fee_model=MakerTakerFeeModel(), bar_execution=True,
    )
    eng.add_instrument(inst)
    eng.add_data(bars)
    eng.add_strategy(Mom())
    eng.run()
    fr = eng.trader.generate_fills_report()  # one row per execution, not per order
    n_orders = int(len(eng.trader.generate_order_fills_report()))
    if len(fr) != n_orders:
        raise RuntimeError(f"{len(fr)} executions for {n_orders} filled orders: partial fills")
    fills = int(len(fr))
    short = [
        f"{o.client_order_id}: asked {o.quantity}, filled {o.filled_qty}"
        for o in eng.cache.orders()
        if o.filled_qty != o.quantity
    ]
    if short:
        raise RuntimeError("orders not filled in full: " + "; ".join(short[:3]))
    acct = eng.portfolio.account(venue)
    cash = float(acct.balance_total(USD).as_double())
    held = eng.portfolio.net_position(iid)
    final = cash + float(held) * float(df["open"].iloc[-1])
    out = {"fills": fills, "final": final}
    eng.dispose()
    return out


ENGINES = {"ref": run_ref, "vectorbt": run_vectorbt, "nautilus": run_nautilus}
DEFAULT_ENGINES = ",".join([*ENGINES, "hftbacktest"])


def run_hft_repeated(df, target):
    # HftBacktest and vectorbt require incompatible NumPy versions.
    adapter = Path(__file__).with_name("hft_adapter.py")
    request = {
        "timestamps": session_open_ns(df.index).tolist(),
        "opens": df["open"].tolist(),
        "target": target.tolist(),
        "cash": CASH,
        "cost": COST,
        "liquidity": BAR_VOLUME,
        "half_spread": HFT_HALF_SPREAD,
    }
    result = subprocess.run(
        ["uv", "run", "--no-project", "--python", "3.12", str(adapter)],
        input=json.dumps(request), text=True, capture_output=True, timeout=300, check=False,
    )
    if result.returncode:
        detail = result.stderr.strip()[-1200:] or "no error output"
        raise RuntimeError(f"HftBacktest worker exited {result.returncode}: {detail}")
    try:
        runs = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise ValueError(f"HftBacktest worker returned invalid JSON: {error}") from error
    if not isinstance(runs, list) or len(runs) != 2:
        raise ValueError("HftBacktest worker output: expected two benchmark runs")
    return runs


def preload(name: str) -> None:
    """Import an engine before it is timed, so the runtime columns exclude import cost."""
    if name == "vectorbt":
        import_module("vectorbt")
    elif name == "nautilus":
        import_module("nautilus_trader.backtest.engine")


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    default_data = os.path.join(here, "..", "data", "raw", "SPY.csv")
    ap.add_argument("--data", default=os.environ.get("BENCH_DATA", default_data))
    ap.add_argument("--engines", default=DEFAULT_ENGINES)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    df, target = load(a.data)
    rows = []
    for name in a.engines.split(","):
        try:
            if name == "hftbacktest":
                (first, t1), (second, t2) = run_hft_repeated(df, target)
            else:
                preload(name)
                first, t1 = timed(ENGINES[name], df, target)
                second, t2 = timed(ENGINES[name], df, target)
            if not np.isfinite(first["final"]) or not np.isfinite(second["final"]):
                raise ValueError("non-finite final value in benchmark runs")
            if first["fills"] != second["fills"] or first["final"] != second["final"]:
                raise ValueError("repeat run differs in fill count or final value")
            rows.append({"engine": name, "fills": first["fills"],
                         "return_pct": (first["final"] / CASH - 1) * 100,
                         "run1_s": t1, "run2_s": t2, "final": first["final"]})
        except Exception as e:  # record, go on
            rows.append({"engine": name, "error": f"{type(e).__name__}: {e}"[:1600]})
    print(
        f"data: {a.data}  bars={len(df)}  {df.index[0].date()}..{df.index[-1].date()}  "
        f"long-days={int(target.sum())}"
    )
    for r in rows:
        print(json.dumps(r))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(rows, fh, indent=1)
    return check(rows, df, target)


def check(rows, df, target) -> int:
    """Return 0 when all requested engines agree with the applicable references."""
    bad = [r["engine"] for r in rows if "error" in r]
    ok = [r for r in rows if "error" not in r]
    problems = [f"engine failed: {e}" for e in bad]
    problems += [
        f"{r['engine']}: non-finite final value" for r in ok if not np.isfinite(r["final"])
    ]
    if len({r["fills"] for r in ok}) > 1:
        counts = ", ".join(f"{r['engine']}={r['fills']}" for r in ok)
        problems.append(f"fill counts differ: {counts}")
    by = {r["engine"]: r for r in ok}
    if "ref" in by and "vectorbt" in by:
        gap = abs(by["vectorbt"]["return_pct"] - by["ref"]["return_pct"])
        if gap > VBT_TOL_PCT:
            problems.append(f"vectorbt differs from the reference by {gap:.4f} points")
    for engine, label, round_fees, half_spread in (
        ("nautilus", "Nautilus", True, 0.0),
        ("hftbacktest", "HftBacktest", False, HFT_HALF_SPREAD),
    ):
        if engine not in by:
            continue
        expected = run_whole_share_ref(df, target, round_fees=round_fees, half_spread=half_spread)
        actual = by[engine]
        if actual["fills"] != expected["fills"]:
            problems.append(
                f"{label} fill count {actual['fills']} differs from whole-share reference "
                f"{expected['fills']}"
            )
        if abs(actual["final"] - expected["final"]) > 0.005:
            problems.append(
                f"{label} final value {actual['final']:.2f} differs from whole-share reference "
                f"{expected['final']:.2f}"
            )
    for p in problems:
        print("CHECK FAILED:", p, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
