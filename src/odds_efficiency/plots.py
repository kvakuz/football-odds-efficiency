"""Static matplotlib figures for the README and the report."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

FIG_DIR = Path(__file__).resolve().parents[2] / "report" / "figures"

# Validated categorical order (blue, orange); neutral inks for text and axes.
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
ODDS_TICKS = [1.25, 1.5, 2, 3, 4, 6, 10, 20]


def _style(ax: plt.Axes, title: str, subtitle: str) -> None:
    ax.set_title(title, loc="left", fontsize=13, color=INK, fontweight="bold", pad=24)
    ax.text(
        0,
        1.02,
        subtitle,
        transform=ax.transAxes,
        fontsize=9.5,
        color=INK_2,
        va="bottom",
    )
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _odds_axis(ax: plt.Axes) -> None:
    ax.set_xscale("log")
    ax.set_xticks(ODDS_TICKS)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda *_: ""))
    ax.set_xlabel("Decimal odds (log scale)", color=INK_2, fontsize=9.5)


def excess_win_rate(
    tables: dict[str, pd.DataFrame], colors=(BLUE, ORANGE)
) -> plt.Figure:
    """Realised minus implied win rate by odds bucket, one line per margin method.

    ``tables`` maps a label (e.g. 'Proportional') to a :func:`calibration_table`.
    """
    fig, ax = plt.subplots(figsize=(8, 4.6))
    offsets = np.linspace(
        -0.012, 0.012, len(tables)
    )  # nudge so error bars don't overlap
    for (label, t), color, off in zip(tables.items(), colors, offsets, strict=False):
        x = t["mean_odds"] * (1 + off)
        y = 100 * t["excess"]
        lo = 100 * (t["win_rate"] - t["ci_low"])
        hi = 100 * (t["ci_high"] - t["win_rate"])
        ax.errorbar(
            x,
            y,
            yerr=[lo, hi],
            color=color,
            lw=2,
            marker="o",
            ms=6,
            mec="white",
            mew=1.5,
            capsize=0,
            elinewidth=1.2,
            label=label,
        )
        ax.annotate(
            label,
            (x.iloc[-1], y.iloc[-1]),
            xytext=(8, 0),
            textcoords="offset points",
            color=INK,
            fontsize=9,
            va="center",
        )
    ax.axhline(0, color=INK_2, lw=1)
    _odds_axis(ax)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0f} pp"))
    ax.set_ylabel("Actual − implied win rate", color=INK_2, fontsize=9.5)
    ax.legend(frameon=False, fontsize=9, loc="lower left", labelcolor=INK)
    _style(
        ax,
        "Naive margin removal makes favourites look underpriced",
        "Pinnacle closing odds, 28k matches, 6 leagues. Bars: 95% Wilson intervals.",
    )
    fig.tight_layout()
    return fig


def roi_by_odds(table: pd.DataFrame) -> plt.Figure:
    """Average flat-stake return by odds bucket with ±1.96 SE bars."""
    fig, ax = plt.subplots(figsize=(8, 4.6))
    x, y, se = table["mean_odds"], 100 * table["roi"], 100 * 1.96 * table["roi_se"]
    ax.errorbar(
        x,
        y,
        yerr=se,
        color=BLUE,
        lw=2,
        marker="o",
        ms=6,
        mec="white",
        mew=1.5,
        capsize=0,
        elinewidth=1.2,
    )
    ax.axhline(0, color=INK_2, lw=1)
    # Label the two ends: first point below it, last point to its left.
    for i, offset, ha in ((0, (0, -18), "center"), (len(table) - 1, (-9, 6), "right")):
        ax.annotate(
            f"{y.iloc[i]:+.1f}%",
            (x.iloc[i], y.iloc[i]),
            xytext=offset,
            textcoords="offset points",
            ha=ha,
            color=INK,
            fontsize=9,
        )
    _odds_axis(ax)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0f}%"))
    ax.set_ylabel("Average return per bet", color=INK_2, fontsize=9.5)
    _style(
        ax,
        "Backing longshots loses far more than backing favourites",
        "1-unit bets at Pinnacle closing odds. Bars: 95% confidence intervals.",
    )
    fig.tight_layout()
    return fig


def margin_over_time(margins: pd.DataFrame, labels: dict[str, str]) -> plt.Figure:
    """Median margin per season, one line per bookmaker.

    ``margins`` is :func:`compare.margin_by_season`; ``labels`` maps its columns
    to display names (order = colour order).
    """
    fig, ax = plt.subplots(figsize=(8, 4.6))
    x = np.arange(len(margins))
    for (col, label), color in zip(labels.items(), (BLUE, ORANGE), strict=False):
        y = 100 * margins[col].to_numpy()
        ax.plot(
            x, y, color=color, lw=2, marker="o", ms=6, mec="white", mew=1.5, label=label
        )
        ax.annotate(
            label,
            (x[-1], y[-1]),
            xytext=(8, 0),
            textcoords="offset points",
            color=INK,
            fontsize=9,
            va="center",
        )
    ax.set_xticks(x[::2], margins.index[::2])
    ax.set_xlim(-0.5, len(x) + 1.2)  # room for the direct labels
    ax.set_ylim(0, None)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_ylabel("Median margin (overround − 1)", color=INK_2, fontsize=9.5)
    ax.legend(frameon=False, fontsize=9, loc="lower left", labelcolor=INK)
    _style(
        ax,
        "Bet365's margin stays well above Pinnacle's, though the gap is narrowing",
        "Pre-match 1X2 odds, top-5 European leagues, median per season.",
    )
    fig.tight_layout()
    return fig


def profit_vs_clv(bets: pd.DataFrame, subtitle: str) -> plt.Figure:
    """Cumulative realised profit vs profit 'expected' from closing line value."""
    b = bets.sort_values("date")
    fig, ax = plt.subplots(figsize=(8, 4.6))
    series = (
        ("Expected (closing line value)", b["clv"].cumsum(), ORANGE),
        ("Actual profit", b["profit"].cumsum(), BLUE),
    )
    for label, y, color in series:
        ax.plot(b["date"], y, color=color, lw=2, label=label)
        ax.annotate(
            f"{y.iloc[-1]:+.0f} u",
            (b["date"].iloc[-1], y.iloc[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            color=INK,
            fontsize=9,
            va="center",
        )
    ax.axhline(0, color=INK_2, lw=1)
    ax.set_ylabel(
        "Cumulative profit (units staked: 1 per bet)", color=INK_2, fontsize=9.5
    )
    ax.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=INK)
    _style(ax, "Beating the closing line is not the same as making money", subtitle)
    fig.tight_layout()
    return fig


def home_win_by_phase(table: pd.DataFrame) -> plt.Figure:
    """Actual (with 95% CI) vs market-implied home win rate per phase.

    ``table`` is :func:`covid.adjustment_speed` (index = phase labels).
    """
    fig, ax = plt.subplots(figsize=(8, 4.6))
    x = np.arange(len(table))
    actual = 100 * table["home_win"]
    err = [
        100 * (table["home_win"] - table["home_win_low"]),
        100 * (table["home_win_high"] - table["home_win"]),
    ]
    ax.errorbar(
        x - 0.08,
        actual,
        yerr=err,
        fmt="o",
        color=BLUE,
        ms=7,
        mec="white",
        mew=1.5,
        elinewidth=1.4,
        label="Actual home win rate (95% CI)",
    )
    ax.plot(
        x + 0.08,
        100 * table["implied_home"],
        "D",
        color=ORANGE,
        ms=7,
        mec="white",
        mew=1.5,
        label="Implied by Pinnacle closing odds",
    )
    for xi, a, n in zip(x, actual, table["n"], strict=True):
        ax.annotate(
            f"{a:.1f}%\nn={n:,}",
            (xi - 0.08, a),
            xytext=(-12, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            color=INK,
            fontsize=8.5,
        )
    ticks = [
        str(i).replace("empty, ", "Empty stadiums,\n").replace("normal", "Normal")
        for i in table.index
    ]
    ax.set_xticks(x, ticks)
    ax.set_xlim(-0.7, len(x) - 0.5)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_ylabel("Home win rate", color=INK_2, fontsize=9.5)
    ax.legend(frameon=False, fontsize=9, loc="upper right", labelcolor=INK)
    _style(
        ax,
        "Without fans, home teams won less — and the odds mostly kept up",
        "All 6 leagues. Weeks counted from each league's first behind-closed-doors match.",
    )
    fig.tight_layout()
    return fig


def save(fig: plt.Figure, name: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    return path
