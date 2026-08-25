"""
price_process.py

Simulation of the mid-price process assumed in Avellaneda & Stoikov (2008):
an arithmetic Brownian motion (ABM) with zero drift,

    dS_t = sigma * dW_t,   S_0 given.

An arithmetic (not geometric) process is used deliberately: it matches the
paper's assumptions and keeps the reservation-price / spread formulas exact.
A GBM variant is also provided for robustness checks.
"""

from __future__ import annotations
import numpy as np


def simulate_mid_price_abm(
    s0: float,
    sigma: float,
    T: float,
    n_steps: int,
    n_paths: int = 1,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Simulate arithmetic Brownian motion mid-price paths.

    Parameters
    ----------
    s0 : initial mid price
    sigma : volatility (price units per sqrt(time))
    T : simulation horizon (in time units, e.g. "1 trading day")
    n_steps : number of discrete time steps
    n_paths : number of independent Monte Carlo paths
    seed : RNG seed for reproducibility

    Returns
    -------
    t : array of shape (n_steps + 1,) of time points
    s : array of shape (n_paths, n_steps + 1) of price paths
    """
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    dW = rng.normal(loc=0.0, scale=np.sqrt(dt), size=(n_paths, n_steps))
    increments = sigma * dW
    s = np.empty((n_paths, n_steps + 1))
    s[:, 0] = s0
    s[:, 1:] = s0 + np.cumsum(increments, axis=1)
    t = np.linspace(0.0, T, n_steps + 1)
    return t, s


def simulate_mid_price_gbm(
    s0: float,
    sigma: float,
    T: float,
    n_steps: int,
    n_paths: int = 1,
    mu: float = 0.0,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Simulate geometric Brownian motion mid-price paths (robustness check;
    the AS closed-form formulas below strictly assume ABM, so this is used
    only to sanity check the qualitative behaviour of the strategy under a
    more realistic price process).
    """
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    dW = rng.normal(loc=0.0, scale=np.sqrt(dt), size=(n_paths, n_steps))
    log_increments = (mu - 0.5 * sigma**2) * dt + sigma * dW
    log_s = np.empty((n_paths, n_steps + 1))
    log_s[:, 0] = np.log(s0)
    log_s[:, 1:] = np.log(s0) + np.cumsum(log_increments, axis=1)
    s = np.exp(log_s)
    t = np.linspace(0.0, T, n_steps + 1)
    return t, s
