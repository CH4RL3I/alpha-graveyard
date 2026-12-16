# /// script
# requires-python = ">=3.12"
# dependencies = ["hftbacktest==2.4.4", "numpy==2.2.6"]
# ///
"""Replay synthetic session-open quotes in HftBacktest's own Python environment."""

import json
import math
import sys
from time import perf_counter

import numpy as np
from hftbacktest import (
    BUY_EVENT,
    DEPTH_CLEAR_EVENT,
    DEPTH_EVENT,
    EXCH_EVENT,
    FILLED,
    LOCAL_EVENT,
    MARKET,
    SELL_EVENT,
    BacktestAsset,
    HashMapMarketDepthBacktest,
)
from hftbacktest.order import IOC
from hftbacktest.types import event_dtype


def opening_book(timestamps, opens, liquidity, half_spread):
    events = np.zeros(3 * len(opens) + 1, dtype=event_dtype)
    quote_events = events[:-1].reshape(-1, 3)
    both = EXCH_EVENT | LOCAL_EVENT
    quote_events["ev"] = [both | DEPTH_CLEAR_EVENT,
                          both | DEPTH_EVENT | BUY_EVENT, both | DEPTH_EVENT | SELL_EVENT]
    quote_events["exch_ts"] = quote_events["local_ts"] = np.asarray(timestamps)[:, None]
    quote_events["px"][:, 1:] = np.asarray(opens)[:, None] + [-half_spread, half_spread]
    quote_events["qty"][:, 1:] = liquidity
    # Keep the feed alive until after the final open, including its order response.
    end = timestamps[-1] + 1
    events[-1] = (both | DEPTH_CLEAR_EVENT, end, end, 0, 0, 0, 0, 0.0)
    return events


def replay(timestamps, opens, target, cash, cost, liquidity, half_spread):
    events = opening_book(timestamps, opens, liquidity, half_spread)
    asset = (
        BacktestAsset().data(events).linear_asset(1.0).tick_size(half_spread).lot_size(1.0)
        .constant_order_latency(0, 0).risk_adverse_queue_model().no_partial_fill_exchange()
        .trading_value_fee_model(cost, cost)
    )
    engine = HashMapMarketDepthBacktest([asset])
    try:
        if engine.elapse(0) != 0:
            raise RuntimeError("could not start the HftBacktest replay")
        for order_id, (timestamp, opening_price, want) in enumerate(
            zip(timestamps, opens, target, strict=True), start=1,
        ):
            if engine.elapse(timestamp - engine.current_timestamp) != 0:
                raise RuntimeError(f"HftBacktest replay stopped before open {order_id}")
            state = engine.state_values(0)
            if want and state.position == 0:
                expected_price = opening_price + half_spread
                available = cash + state.balance - state.fee
                qty = math.floor(available / (expected_price * (1 + cost)))
                submit = engine.submit_buy_order
            elif not want and state.position > 0:
                expected_price = opening_price - half_spread
                qty = state.position
                submit = engine.submit_sell_order
            else:
                continue
            if qty <= 0:
                continue
            # Market orders consume the replayed best quote. The price argument is unused.
            status = submit(0, order_id, 0.0, qty, IOC, MARKET, True)
            if status != 0:
                raise RuntimeError(f"HftBacktest order {order_id}: submission returned {status}")
            order = engine.orders(0).get(order_id)
            if order is None or order.status != FILLED or order.exec_qty != qty:
                raise RuntimeError(f"HftBacktest order {order_id}: missing or incomplete fill")
            if order.exch_timestamp != timestamp or not math.isclose(
                order.exec_price, expected_price, rel_tol=0, abs_tol=1e-8,
            ):
                raise RuntimeError(
                    f"HftBacktest order {order_id}: filled at {order.exec_price} on "
                    f"{order.exch_timestamp}; expected {expected_price} on {timestamp}"
                )
            engine.clear_inactive_orders(0)

        state = engine.state_values(0)
        final = cash + state.balance - state.fee + state.position * opens[-1]
        return {"fills": int(state.num_trades), "final": float(final)}
    finally:
        engine.close()


if __name__ == "__main__":
    request = json.load(sys.stdin)
    runs = []
    for _ in range(2):
        start = perf_counter()
        result = replay(**request)
        runs.append((result, perf_counter() - start))
    print(json.dumps(runs))
