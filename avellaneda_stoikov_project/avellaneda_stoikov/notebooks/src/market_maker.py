"""
market_maker.py

Core quoting logic for the Avellaneda & Stoikov (2008) optimal market
making model, plus a naive symmetric baseline for comparison.

Avellaneda-Stoikov (AS) model summary

Mid price:            dS_t = sigma dW_t
Trader utility:       CARA, risk-aversion coefficient gamma
Order arrival rate:   lambda(delta) = A * exp(-k * delta)   (Poisson)

Reservation (indifference) price:
    r(s, q, t) = s - q * gamma * sigma^2 * (T - t)

Optimal total spread:
    spread(t) = gamma * sigma^2 * (T - t) + (2 / gamma) * ln(1 + gamma / k)

Optimal quotes (symmetric around the reservation price):
    bid = r(s, q, t) - spread / 2
    ask = r(s, q, t) + spread / 2

Intuition

- The reservation price shifts away from the mid price in the direction
  that reduces inventory: a long position (q > 0) pushes r below s, making
  the dealer quote a more aggressive ask (encourages selling) and a less
  aggressive bid (discourages buying more).
- The spread widens as maturity approaches is wrong, it actually
  narrows as t -> T because the dealer has less time left to accumulate
  inventory risk, so the (T - t) term shrinks. This program verifies that
  behaviour empirically.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class ASParams:
    """Parameters of the Avellaneda-Stoikov model."""
    gamma: float   # risk aversion coefficient
    sigma: float   # mid-price volatility
    k: float       # order book liquidity / decay parameter of fill intensity
    A: float       # base order arrival intensity
    T: float       # trading horizon


def reservation_price(s: np.ndarray, q: np.ndarray, gamma: float, sigma: float, tau: np.ndarray) -> np.ndarray:
    """Indifference / reservation price r(s, q, t) = s - q * gamma * sigma^2 * tau, tau = T - t."""
    return s - q * gamma * (sigma ** 2) * tau


def optimal_spread(gamma: float, sigma: float, k: float, tau: np.ndarray) -> np.ndarray:
    """Optimal total bid-ask spread around the reservation price."""
    return gamma * (sigma ** 2) * tau + (2.0 / gamma) * np.log(1.0 + gamma / k)


def as_quotes(s: float, q: float, t: float, params: ASParams) -> tuple[float, float, float, float]:
    """
    Compute (bid, ask, reservation_price, spread) at a single instant.
    """
    tau = max(params.T - t, 0.0)
    r = reservation_price(s, q, params.gamma, params.sigma, tau)
    spread = optimal_spread(params.gamma, params.sigma, params.k, tau)
    bid = r - spread / 2.0
    ask = r + spread / 2.0
    return bid, ask, r, spread


def symmetric_quotes(s: float, fixed_half_spread: float) -> tuple[float, float]:
    """
    Naive baseline: quote symmetrically around the mid price with a fixed
    half-spread, ignoring inventory entirely. Used as a benchmark to
    demonstrate the value of inventory-aware quoting.
    """
    return s - fixed_half_spread, s + fixed_half_spread


def fill_intensity(delta: np.ndarray | float, A: float, k: float) -> np.ndarray | float:
    """
    Poisson fill intensity for a quote posted at distance `delta` from the
    mid price: lambda(delta) = A * exp(-k * delta). Larger delta (worse
    price for the taker) => lower probability of being filled.
    """
    delta = np.maximum(delta, 0.0)
    return A * np.exp(-k * delta)
