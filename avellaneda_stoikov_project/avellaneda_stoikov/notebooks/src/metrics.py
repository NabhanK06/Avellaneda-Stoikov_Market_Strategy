"""
metrics.py

Performance and risk metrics computed from a batch of SimulationResult
objects (one per Monte Carlo path), used to compare strategies.
"""

from __future__ import annotations
import numpy as np
import pandas as pd


def terminal_wealth(results: list) -> np.ndarray:
    return np.array([r.wealth[-1] for r in results])


def terminal_inventory(results: list) -> np.ndarray:
    return np.array([r.inventory[-1] for r in results])


def n_trades(results: list) -> np.ndarray:
    return np.array([r.n_buys + r.n_sells for r in results])


def summarize(results: list, label: str) -> pd.Series:
    """One-row summary of a Monte Carlo batch for a given strategy."""
    pnl = terminal_wealth(results)
    inv = terminal_inventory(results)
    trades = n_trades(results)

    mean_pnl = pnl.mean()
    std_pnl = pnl.std(ddof=1)
    sharpe = mean_pnl / std_pnl if std_pnl > 0 else np.nan

    return pd.Series(
        {
            "strategy": label,
            "mean_pnl": mean_pnl,
            "std_pnl": std_pnl,
            "sharpe_like": sharpe,
            "pnl_5pct": np.percentile(pnl, 5),
            "pnl_95pct": np.percentile(pnl, 95),
            "mean_abs_terminal_inventory": np.mean(np.abs(inv)),
            "std_terminal_inventory": inv.std(ddof=1),
            "mean_n_trades": trades.mean(),
        }
    )


def compare_strategies(results_dict: dict[str, list]) -> pd.DataFrame:
    """results_dict: {strategy_label: [SimulationResult, ...]}."""
    rows = [summarize(res, label) for label, res in results_dict.items()]
    return pd.DataFrame(rows).set_index("strategy")
