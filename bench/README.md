# Backtest bench

One simple strategy, run through a numpy reference, vectorbt and NautilusTrader on the same data, signal and costs.
It measures two things: whether the engines agree on trades and return, and how long one run takes.

**Strategy.** 12-month time-series momentum on SPY, the rule of the `tsmom_spy` baseline (`src/stratgen/baselines.py`
), long when `close[t] / close[t-252] - 1 > 0`, flat otherwise, all capital in or out, implemented here on raw SPY
prices with its own execution accounting. It is not the repo's adjusted-price baseline, so its numbers do not match
the tables in `results/`. The order fills at the open of day t+1.
**Data.** `data/raw/SPY.csv` (fetched locally, not redistributed): raw open, high, low, close, volume on SPY's own
calendar. Opens are rounded to whole cents once, so every engine trades the same prices.
**Costs.** 5 bps of traded value per fill (`COST`), start capital 100,000, end value marked at the last open.
The signal is computed once and shared, so every engine trades the identical target position.

## Result (Apple Silicon Mac, Python 3.12, data fetched 2026-12-08)

6,773 daily bars, 2000-01-03 to 2026-12-07, 87 fills (44 entries, 43 exits and one open position at the end).

| Engine | Version | Fills | Final return | Runtime, first run | Runtime, second run |
|---|---|---|---|---|---|
| numpy reference | n/a | 87 | +393.8539 % | 0.002 s | 0.002 s |
| vectorbt | 1.2.2 | 87 | +393.8539 % | 1.8 s (numba compile) | 0.002 s |
| NautilusTrader | 1.231.0 | 87 | +393.66 % | 0.18 s | 0.17 s |

Runtime covers building the engine inputs and the run itself. Engine imports are done before the timer starts.
Timings were taken on a shared machine, so read them as orders of magnitude. A later fetch extends the data and
moves the returns.

- **vectorbt** matches the reference to rounding error (fractional shares, the same fee: an entry buys
  `cash / (1 + fee)` of stock, an exit pays the fee on the proceeds).
- **NautilusTrader** trades whole shares, so a little cash sits idle, which costs 0.19 points over 26 years.
  A market order fills at the price of the bar it is submitted on, so the feed is one bar per day with
  O=H=L=C=open (stamped 09:30 New York time) and the strategy acts on bar i with the day-i target. Each bar carries
  a billion shares of volume, otherwise a large order exhausts the bar and the remainder fills a tick worse.
  The run counts individual executions and fails if they differ from the number of filled orders. Daily OHLC bars
  alone fill at the signal day's close, which is a different timing.
- **HftBacktest** is not in this bench yet. It installs on macOS arm64, but it pins numpy below 2.3 while vectorbt
  needs 2.4.6 or newer, so it needs its own venv, and it replays tick-level order book events, not bars. A first
  attempt that synthesised a one-level book per day from a numba loop did not finish within about 9 minutes. That
  code is not part of this change. A correct tick-data example would be a better test of that engine than daily bars.

## Rerun

```sh
cd bench
uv venv --python 3.12 .venv
uv pip install -p .venv -r requirements.txt
.venv/bin/python run_bench.py --data ../data/raw/SPY.csv           # ref, vectorbt, nautilus
```

The script exits with status 1 when an engine fails, a repeat changes the result, the engines disagree on fill counts,
vectorbt differs from the reference by more than 0.01 points, or NautilusTrader misses the whole-share reference.
`data/raw/` is git-ignored; fetch prices first (`uv run stratgen fetch`,
see the top-level README) or pass `--data path/to/SPY.csv` (columns date, open, high, low, close, volume, dates
unique and ascending).
