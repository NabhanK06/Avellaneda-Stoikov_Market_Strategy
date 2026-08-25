"""
plotting.py

Reusable Matplotlib plotting helpers for the Avellaneda-Stoikov project.
Kept separate from analysis code so the notebook stays focused on
narrative and results rather than boilerplate.
"""

from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt

PALETTE = {
    "mid": "#1f2937",
    "bid": "#2563eb",
    "ask": "#dc2626",
    "reservation": "#059669",
    "inventory": "#7c3aed",
    "as_strategy": "#2563eb",
    "sym_strategy": "#f59e0b",
}


def plot_single_path(res, title="Avellaneda-Stoikov: single simulated session", fname=None):
    fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True,
                              gridspec_kw={"height_ratios": [2.2, 1, 1]})

    ax = axes[0]
    ax.plot(res.t, res.mid, color=PALETTE["mid"], lw=1.1, label="Mid price")
    ax.plot(res.t, res.bid, color=PALETTE["bid"], lw=0.8, alpha=0.8, label="Bid quote")
    ax.plot(res.t, res.ask, color=PALETTE["ask"], lw=0.8, alpha=0.8, label="Ask quote")
    ax.plot(res.t, res.reservation, color=PALETTE["reservation"], lw=1.0,
            ls="--", label="Reservation price")
    buy_idx = np.where(res.buy_fills)[0]
    sell_idx = np.where(res.sell_fills)[0]
    ax.scatter(res.t[buy_idx], res.bid[buy_idx], marker="^", color=PALETTE["bid"],
               s=28, zorder=5, label="Dealer buys (bid hit)")
    ax.scatter(res.t[sell_idx], res.ask[sell_idx], marker="v", color=PALETTE["ask"],
               s=28, zorder=5, label="Dealer sells (ask lifted)")
    ax.set_ylabel("Price")
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=8, ncol=3)

    ax = axes[1]
    ax.step(res.t, res.inventory, color=PALETTE["inventory"], where="post")
    ax.axhline(0, color="grey", lw=0.7)
    ax.set_ylabel("Inventory (units)")

    ax = axes[2]
    ax.plot(res.t, res.wealth, color="#111827", lw=1.2)
    ax.set_ylabel("Mark-to-market wealth")
    ax.set_xlabel("Time")

    fig.tight_layout()
    if fname:
        fig.savefig(fname, dpi=150, bbox_inches="tight")
    return fig


def plot_pnl_distributions(pnl_dict: dict[str, np.ndarray], fname=None):
    """pnl_dict: {label: array of terminal PnLs}."""
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = [PALETTE.get(k, None) for k in pnl_dict.keys()]
    all_vals = np.concatenate(list(pnl_dict.values()))
    bins = np.linspace(all_vals.min(), all_vals.max(), 40)
    for (label, vals), color in zip(pnl_dict.items(), colors):
        ax.hist(vals, bins=bins, alpha=0.55, label=label, color=color, edgecolor="white")
        ax.axvline(vals.mean(), color=color, ls="--", lw=1.5)
    ax.set_xlabel("Terminal P&L")
    ax.set_ylabel("Frequency (Monte Carlo paths)")
    ax.set_title("Terminal P&L distribution: AS strategy vs. naive symmetric baseline")
    ax.legend()
    fig.tight_layout()
    if fname:
        fig.savefig(fname, dpi=150, bbox_inches="tight")
    return fig


def plot_inventory_paths(results, n_show=40, label="", color="#2563eb", fname=None):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for r in results[:n_show]:
        ax.plot(r.t, r.inventory, color=color, alpha=0.15, lw=0.8)
    mean_inv = np.mean([r.inventory for r in results], axis=0)
    ax.plot(results[0].t, mean_inv, color=color, lw=2.2, label=f"Mean inventory ({label})")
    ax.axhline(0, color="grey", lw=0.7)
    ax.set_xlabel("Time")
    ax.set_ylabel("Inventory")
    ax.set_title(f"Inventory paths across Monte Carlo runs — {label}")
    ax.legend()
    fig.tight_layout()
    if fname:
        fig.savefig(fname, dpi=150, bbox_inches="tight")
    return fig


def plot_gamma_sensitivity(df, fname=None):
    """df indexed by gamma with columns mean_pnl, std_pnl (from metrics.summarize)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    ax = axes[0]
    ax.plot(df.index, df["mean_pnl"], marker="o", color="#2563eb")
    ax.set_xlabel("Risk aversion, gamma")
    ax.set_ylabel("Mean terminal P&L")
    ax.set_title("Mean P&L vs. risk aversion")

    ax = axes[1]
    ax.plot(df.index, df["std_pnl"], marker="o", color="#dc2626", label="Std. of P&L")
    ax.plot(df.index, df["std_terminal_inventory"], marker="s", color="#7c3aed",
            label="Std. of terminal inventory")
    ax.set_xlabel("Risk aversion, gamma")
    ax.set_ylabel("Risk (std. dev.)")
    ax.set_title("Risk vs. risk aversion")
    ax.legend()

    fig.tight_layout()
    if fname:
        fig.savefig(fname, dpi=150, bbox_inches="tight")
    return fig


def plot_spread_and_reservation_theory(t, T, gamma, sigma, k, fname=None):
    """Illustrate how the theoretical spread and reservation-price shift evolve with tau = T - t."""
    from market_maker import optimal_spread

    tau = T - t
    spread = optimal_spread(gamma, sigma, k, tau)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(t, spread, color="#2563eb", lw=1.8)
    ax.set_xlabel("Time")
    ax.set_ylabel("Optimal quoted spread")
    ax.set_title("Optimal spread narrows as the trading horizon approaches")
    fig.tight_layout()
    if fname:
        fig.savefig(fname, dpi=150, bbox_inches="tight")
    return fig
