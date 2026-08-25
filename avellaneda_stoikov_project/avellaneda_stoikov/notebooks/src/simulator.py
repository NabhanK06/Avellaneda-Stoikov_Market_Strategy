"""
simulator.py

Discrete-time simulation engine that:
  1. evolves the mid price,
  2. asks a "strategy" object for bid/ask quotes at each step,
  3. simulates order arrivals against those quotes via a Poisson process
     with intensity lambda(delta) = A * exp(-k * delta),
  4. updates the market maker's cash and inventory,
  5. records the full time series for later analysis.

This engine is deliberately strategy-agnostic: both the AS strategy and the
naive symmetric baseline are passed in as simple callables so the same
event loop and fill logic is reused for a fair comparison.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable
import numpy as np
import pandas as pd

from market_maker import fill_intensity


QuoteFunc = Callable[[float, float, float], tuple[float, float]]
# signature: quote_func(mid_price, inventory, time) -> (bid, ask)


@dataclass
class SimulationResult:
    t: np.ndarray
    mid: np.ndarray
    bid: np.ndarray
    ask: np.ndarray
    reservation: np.ndarray
    inventory: np.ndarray
    cash: np.ndarray
    wealth: np.ndarray          # cash + inventory * mid
    buy_fills: np.ndarray       # boolean, dealer bought (hit the bid)
    sell_fills: np.ndarray      # boolean, dealer sold (lifted the ask)
    n_buys: int = field(init=False)
    n_sells: int = field(init=False)

    def __post_init__(self):
        self.n_buys = int(self.buy_fills.sum())
        self.n_sells = int(self.sell_fills.sum())

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "t": self.t,
                "mid": self.mid,
                "bid": self.bid,
                "ask": self.ask,
                "reservation": self.reservation,
                "inventory": self.inventory,
                "cash": self.cash,
                "wealth": self.wealth,
                "buy_fill": self.buy_fills,
                "sell_fill": self.sell_fills,
            }
        )


def run_single_path(
    t: np.ndarray,
    mid: np.ndarray,
    quote_func: QuoteFunc,
    A: float,
    k: float,
    q0: float = 0.0,
    cash0: float = 0.0,
    seed: int | None = None,
) -> SimulationResult:
    """
    Run one simulated trading session over a pre-generated mid-price path.

    At each step we post a bid and an ask. Each side fills independently
    according to a Poisson process with intensity A * exp(-k * delta),
    where delta is the (non-negative) distance of the quote from the mid
    price. Over a small interval dt, P(fill) ~ intensity * dt (thinned
    Poisson / Bernoulli approximation, standard for this kind of
    discretised simulation).
    """
    rng = np.random.default_rng(seed)
    n = len(t)
    dt = t[1] - t[0] if n > 1 else 0.0

    bid = np.empty(n)
    ask = np.empty(n)
    reservation = np.empty(n)
    inventory = np.empty(n)
    cash = np.empty(n)
    buy_fills = np.zeros(n, dtype=bool)
    sell_fills = np.zeros(n, dtype=bool)

    q = q0
    c = cash0

    for i in range(n):
        s = mid[i]
        b, a = quote_func(s, q, t[i])
        bid[i], ask[i] = b, a
        reservation[i] = (b + a) / 2.0
        inventory[i] = q
        cash[i] = c

        if i == n - 1:
            break  # no trading interval after the last quote

        delta_bid = max(s - b, 0.0)
        delta_ask = max(a - s, 0.0)
        lam_bid = fill_intensity(delta_bid, A, k)
        lam_ask = fill_intensity(delta_ask, A, k)

        p_buy = 1.0 - np.exp(-lam_bid * dt)   # dealer buys at bid
        p_sell = 1.0 - np.exp(-lam_ask * dt)  # dealer sells at ask

        u1, u2 = rng.random(), rng.random()
        if u1 < p_buy:
            q += 1
            c -= b
            buy_fills[i] = True
        if u2 < p_sell:
            q -= 1
            c += a
            sell_fills[i] = True

    wealth = cash + inventory * mid
    return SimulationResult(
        t=t, mid=mid, bid=bid, ask=ask, reservation=reservation,
        inventory=inventory, cash=cash, wealth=wealth,
        buy_fills=buy_fills, sell_fills=sell_fills,
    )


def run_monte_carlo(
    t: np.ndarray,
    mid_paths: np.ndarray,
    quote_func_factory: Callable[[], QuoteFunc],
    A: float,
    k: float,
    q0: float = 0.0,
    cash0: float = 0.0,
    seed: int | None = None,
) -> list[SimulationResult]:
    """
    Run the strategy across many pre-simulated mid-price paths.

    quote_func_factory: a zero-arg callable that returns a *fresh* quote
    function per path (useful if the strategy holds internal state; the AS
    and symmetric strategies here are stateless, but this keeps the API
    general).
    """
    rng = np.random.default_rng(seed)
    n_paths = mid_paths.shape[0]
    results = []
    for p in range(n_paths):
        path_seed = int(rng.integers(0, 2**32 - 1))
        qf = quote_func_factory()
        res = run_single_path(
            t, mid_paths[p], qf, A=A, k=k, q0=q0, cash0=cash0, seed=path_seed
        )
        results.append(res)
    return results
