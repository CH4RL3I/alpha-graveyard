# Backtest bench

The same SPY momentum signal runs through a NumPy reference, vectorbt, NautilusTrader and HftBacktest.
The bench compares fill counts, final returns under each execution model, and runtime.

**Strategy.** 12-month time-series momentum on SPY, the rule of the `tsmom_spy` baseline (`src/stratgen/baselines.py`
), long when `close[t] / close[t-252] - 1 > 0`, flat otherwise, all capital in or out. The target takes effect
at the next session open. The tables in `results/` use the repo's adjusted-price baseline, while this bench
uses raw SPY prices and reports price return, dividends excluded.
**Data.** `data/raw/SPY.csv` provides dates, opens and closes on SPY's own calendar. The data is fetched
locally. Opens are rounded to whole cents once and serve as the common price input.
**Costs.** 5 bps of traded value per fill (`COST`), start capital 100,000, end value marked at the last open.
HftBacktest also pays the synthetic spread described below.

## Result (Apple M2, Python 3.12, data fetched 2026-12-16)

6,779 daily bars from 2000-01-03 to 2026-12-15. Each engine recorded 44 entries and 43 exits, with one
position still open at the end.

| Engine | Version | Fills | Final return | Runtime, first run | Runtime, second run |
|---|---|---|---|---|---|
| NumPy reference | n/a | 87 | +377.7001% | 0.0018 s | 0.0017 s |
| vectorbt | 1.2.2 | 87 | +377.7001% | 1.86 s | 0.0029 s |
| NautilusTrader | 1.231.0 | 87 | +377.5175% | 0.226 s | 0.173 s |
| HftBacktest | 2.4.4 | 87 | +376.2556% | 1.49 s | 0.0088 s |

Runtime covers building orders or replay data and running each engine. It excludes data loading, shared signal
calculation, imports, and HftBacktest subprocess startup and input transfer. First runs include any compilation
triggered during the run. Timings are illustrative and a later SPY fetch can change the results.

- **vectorbt** matches the reference to rounding error (fractional shares, the same fee: an entry buys
  `cash / (1 + fee)` of stock, an exit pays the fee on the proceeds).
- **NautilusTrader** trades whole shares and rounds each fee to cents.
  A market order fills at the price of the bar it is submitted on, so the feed is one bar per day with
  O=H=L=C=open (stamped 09:30 New York time) and the strategy acts on bar i with the day-i target. Each bar carries
  a billion shares of volume, otherwise a large order exhausts the bar and the remainder fills a tick worse.
  The run counts individual executions and fails if they differ from the number of filled orders. Daily OHLC bars
  alone fill at the signal day's close, which is a different timing.
- **HftBacktest** replays order-book events. With only daily SPY prices, the adapter replaces the book at each
  session open with a synthetic bid and ask half a cent on either side of the open. The market orders trade
  whole shares at the replayed ask or bid with zero latency and full fills. A separate calculation uses the
  same spread and unrounded fees to check HftBacktest's final value. The shared target specifies the
  intended trading sessions. Final-value checks compare the effect of next-open execution to independent
  accounting, and the HftBacktest adapter checks each fill's price and timestamp against the expected quote
  and session open. Studying spreads, queues, partial fills and latency would require intraday market data.
  The replay assumes zero market impact.
  `uv` isolates this adapter because HftBacktest and vectorbt require incompatible NumPy versions.
  See [HftBacktest's fill models](https://hftbacktest.readthedocs.io/en/py-v2.4.2/order_fill.html).

## Rerun

From the repository root, run all four rows with one command after fetching `data/raw/SPY.csv`.

```sh
uv run --isolated --no-project --python 3.12 --with-requirements bench/requirements.txt python bench/run_bench.py
```

If you only need SPY, fetch it from the repo's Yahoo Finance source and save it in the ignored `data/` directory.

```sh
uv run --locked python - <<'PY'
from pathlib import Path
from stratgen.data import fetch_one

path = Path("data/raw/SPY.csv")
path.parent.mkdir(parents=True, exist_ok=True)
fetch_one("SPY").to_csv(path)
PY
```

Use `--data path/to/SPY.csv` for a different local file with columns `date, open, close`
and unique dates in ascending order. The bench exits 1 if an engine fails, its repeat changes the result,
fill counts disagree, vectorbt differs from the fractional reference by more than 0.01 percentage points,
or either whole-share engine differs from its accounting reference by more than half a cent or any fill.
