"""
03 - Mean Reversion Pairs Strategy
==================================
Quant Portfolio, module 03

The idea
--------
Two companies exposed to the same economic forces (e.g. Coca-Cola and PepsiCo)
may see their prices drift apart for a while and then come back together. If
that pull is real, we can buy the one that became relatively cheap, short the
one that became relatively expensive, and wait for the gap to close.

This module:
  1. screens candidate pairs: correlation vs. cointegration (training data only),
  2. builds the spread and its rolling z-score,
  3. trades it with entry / exit / stop thresholds,
  4. judges the strategy on data it has never seen (out-of-sample), with costs.

How to run
----------
    python pairs_trading.py                   # real data (Yahoo Finance)
    python pairs_trading.py --demo            # offline demo, SYNTHETIC data
    python pairs_trading.py --pair XOM CVX    # force a pair
    python pairs_trading.py --refresh         # force a fresh download

Outputs (in ./images): 3 PNG charts + screening.csv, performance_summary.csv,
trades.csv, sensitivity.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from statsmodels.tsa.stattools import coint

# =============================================================================
# STEP 1 - CONFIGURATION
# =============================================================================
# Candidate pairs: each one has an ECONOMIC reason to move together.
CANDIDATE_PAIRS = [
    ("KO", "PEP"),     # soft drinks
    ("XOM", "CVX"),    # US oil majors
    ("V", "MA"),       # card networks
    ("HD", "LOW"),     # home improvement retail
    ("GS", "MS"),      # investment banks
    ("EWA", "EWC"),    # Australia / Canada ETFs (commodity economies)
]
DEMO_PAIRS = [("SYN_A", "SYN_B"), ("SYN_C", "SYN_D"), ("SYN_E", "SYN_F")]

START_DATE = "2015-01-01"      # same start date as modules 01 and 02
TRAIN_END = "2021-12-31"       # before: research (in-sample). After: test (out-of-sample)
TRADING_DAYS = 252
Z_WINDOW = 60                  # rolling window of the z-score (~3 months)
ENTRY_Z = 2.0                  # open a trade when |z| goes beyond this
EXIT_Z = 0.5                   # close it when z comes back within this
STOP_Z = 4.0                   # give up: the relationship may be broken
COST_BPS = 5.0                 # commission + slippage per euro traded (0.05%)
BORROW_RATE = 0.005            # yearly fee to borrow the shorted shares
SIGNAL_LAG = 1                 # signal at close t -> position earns from t+1

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "images"

# Visual theme. Keep this block identical across all modules of the portfolio.
THEME = {                   # light theme, colours sampled from the Momentum module chart
    "bg": "#ffffff",        # figure + panel background
    "fill": "#eef2f9",      # light-blue shading (like the 'invested' zones)
    "grid": "#e8eaed",      # grid lines
    "axis": "#d9dfe8",      # axis lines
    "text": "#0f1419",      # main text (near-black)
    "muted": "#555555",     # secondary text, tick labels
    "paths": "#2f5fb3",     # main series (blue)
    "median": "#0f1419",    # second series (near-black)
    "p5": "#c0392b",        # red = downside
    "p95": "#2a8c5a",       # green = upside
    "accent": "#8a8f98",    # grey: references
}


def apply_theme() -> None:
    """Push the theme into matplotlib so every chart looks the same."""
    plt.rcParams.update({
        "figure.facecolor": THEME["bg"],
        "axes.facecolor": THEME["bg"],
        "savefig.facecolor": THEME["bg"],
        "axes.edgecolor": THEME["axis"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": THEME["muted"],
        "axes.titlecolor": THEME["text"],
        "axes.titleweight": "bold",
        "axes.titlesize": 12.5,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": THEME["grid"],
        "grid.linewidth": 0.8,
        "xtick.color": THEME["muted"],
        "ytick.color": THEME["muted"],
        "text.color": THEME["text"],
        "legend.frameon": False,
        "legend.labelcolor": THEME["text"],
        "font.size": 10.5,
        "font.family": "DejaVu Sans",
    })


# =============================================================================
# STEP 2 - GET THE DATA
# =============================================================================
def make_demo_prices(seed: int = 7) -> pd.DataFrame:
    """
    SYNTHETIC prices, only used with --demo. THESE ARE NOT REAL PRICES.
    Three textbook cases:
      SYN_A / SYN_B : truly cointegrated
      SYN_C / SYN_D : highly correlated but NOT cointegrated
      SYN_E / SYN_F : cointegrated at first, then the relationship breaks
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(START_DATE, "2026-12-18")
    n = len(dates)

    def walk(drift=0.0003, vol=0.012):
        return np.cumsum(rng.normal(drift, vol, n))

    def mean_reverting(half_life, vol):
        phi = 0.5 ** (1 / half_life)
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = phi * x[i - 1] + rng.normal(0, vol)
        return x

    b = walk()
    a = 0.9 * b + mean_reverting(12, 0.008)

    common = rng.normal(0.0003, 0.012, n)
    c = np.cumsum(common + rng.normal(0, 0.005, n))
    d = np.cumsum(common + rng.normal(0, 0.005, n))

    f = walk()
    brk = dates.searchsorted(pd.Timestamp(TRAIN_END))
    drift_apart = np.where(np.arange(n) > brk, (np.arange(n) - brk) * 0.0004, 0.0)
    e = f + mean_reverting(15, 0.008) + drift_apart

    logs = {"SYN_A": a, "SYN_B": b, "SYN_C": c, "SYN_D": d, "SYN_E": e, "SYN_F": f}
    return pd.DataFrame({k: 100 * np.exp(v) for k, v in logs.items()}, index=dates)


def load_prices(tickers: list[str], demo=False, refresh=False) -> pd.DataFrame:
    """Download adjusted closes (cached in ./data so later runs are identical)."""
    if demo:
        return make_demo_prices()

    DATA_DIR.mkdir(exist_ok=True)
    cache = DATA_DIR / f"{'_'.join(tickers)}_{START_DATE}.csv"
    if cache.exists() and not refresh:
        return pd.read_csv(cache, index_col=0, parse_dates=True)

    import yfinance as yf

    raw = yf.download(tickers, start=START_DATE, auto_adjust=True, progress=False)
    if raw.empty:
        raise RuntimeError("No data downloaded. Check your connection or run with --demo.")
    prices = raw["Close"][tickers]
    missing = prices.columns[prices.isna().all()].tolist()
    if missing:
        raise RuntimeError(f"No data for {missing}. Run again with --refresh.")
    prices = prices.dropna()          # keep only days where every ticker traded
    prices.to_csv(cache)
    return prices


# =============================================================================
# STEP 3 - CORRELATION vs COINTEGRATION
# =============================================================================
def hedge_ratio(log_a: pd.Series, log_b: pd.Series) -> tuple[float, float]:
    """OLS regression: log_a = alpha + beta * log_b + error."""
    beta, alpha = np.polyfit(log_b, log_a, 1)
    return float(beta), float(alpha)


def half_life(spread: pd.Series) -> float:
    """
    Days needed for half of a gap to disappear. Regress the daily CHANGE of the
    spread on its previous LEVEL: a negative slope means it is pulled back.
    """
    lagged = spread.shift(1).dropna()
    change = spread.diff().dropna()
    slope = np.polyfit(lagged, change, 1)[0]
    if slope >= 0:
        return np.inf                  # no pull back at all
    if slope <= -1:
        return 0.0
    return float(-np.log(2) / np.log(1 + slope))


def analyse_pair(prices: pd.DataFrame, a: str, b: str) -> dict:
    """All the statistics of one pair, on whatever period `prices` covers."""
    log_a, log_b = np.log(prices[a]), np.log(prices[b])
    beta, alpha = hedge_ratio(log_a, log_b)
    spread = log_a - alpha - beta * log_b
    return {
        "asset_a": a,
        "asset_b": b,
        "correlation": log_a.diff().corr(log_b.diff()),   # on RETURNS
        "coint_pvalue": coint(log_a, log_b)[1],           # on PRICE LEVELS (Engle-Granger)
        "beta": beta,
        "alpha": alpha,
        "half_life": half_life(spread),
    }


def screen_pairs(train: pd.DataFrame, pairs: list[tuple[str, str]]) -> pd.DataFrame:
    """Rank the pairs by cointegration p-value, using TRAINING data only."""
    table = pd.DataFrame([analyse_pair(train, a, b) for a, b in pairs])
    return table.sort_values("coint_pvalue").reset_index(drop=True)


# =============================================================================
# STEP 4 - SPREAD AND ROLLING Z-SCORE
# =============================================================================
def build_signals(prices, a, b, beta, alpha, window=Z_WINDOW) -> pd.DataFrame:
    """
    beta and alpha come from the TRAINING period and stay frozen.
    The rolling mean and std only look backwards.
    """
    spread = np.log(prices[a]) - alpha - beta * np.log(prices[b])
    mean = spread.rolling(window).mean()
    std = spread.rolling(window).std()
    return pd.DataFrame({"spread": spread, "mean": mean, "std": std,
                         "z": (spread - mean) / std})


# =============================================================================
# STEP 5 - ENTRY AND EXIT RULES
# =============================================================================
def generate_positions(z: pd.Series, entry=ENTRY_Z, exit_=EXIT_Z, stop=STOP_Z) -> pd.Series:
    """
    +1 = long the spread  (buy A, short B)  because A looks cheap
    -1 = short the spread (short A, buy B)  because A looks expensive
     0 = no position
    After a stop, no new trade until z has come back inside the exit zone.
    """
    state, blocked, out = 0, False, []
    for value in z:
        if np.isnan(value):
            out.append(0)
            continue
        if blocked and abs(value) <= exit_:
            blocked = False

        if state == 1:
            if value <= -stop:
                state, blocked = 0, True
            elif value >= -exit_:
                state = 0
        elif state == -1:
            if value >= stop:
                state, blocked = 0, True
            elif value <= exit_:
                state = 0
        elif abs(value) >= stop:
            blocked = True
        elif not blocked:
            if value <= -entry:
                state = 1
            elif value >= entry:
                state = -1
        out.append(state)
    return pd.Series(out, index=z.index, dtype=float)


# =============================================================================
# STEP 6 - BACKTEST
# =============================================================================
def backtest(prices, a, b, beta, positions, lag=SIGNAL_LAG,
             cost_bps=COST_BPS, borrow=BORROW_RATE) -> pd.DataFrame:
    """
    1 euro of capital = 1 euro of gross exposure, split between the two legs in
    proportion 1 : beta. Weights are assumed rebalanced daily.
    """
    ret = prices[[a, b]].pct_change().fillna(0.0).loc[positions.index]
    w_a = 1 / (1 + abs(beta))
    w_b = -beta / (1 + abs(beta))

    held = positions.shift(lag).fillna(0.0)          # <- no look-ahead bias
    gross = held * (w_a * ret[a] + w_b * ret[b])
    turnover = held.diff().abs().fillna(held.abs())
    costs = turnover * cost_bps / 10_000
    short_weight = np.where(held > 0, abs(w_b), np.where(held < 0, w_a, 0.0))
    borrow_fee = short_weight * borrow / TRADING_DAYS
    return pd.DataFrame({"position": held, "gross": gross,
                         "net": gross - costs - borrow_fee})


def list_trades(result: pd.DataFrame) -> pd.DataFrame:
    """One row per trade, net of costs (the exit cost falls on the day after)."""
    pos, net = result["position"].to_numpy(), result["net"].to_numpy()
    trades, i, n = [], 0, len(pos)
    while i < n:
        if pos[i] == 0:
            i += 1
            continue
        j = i
        while j + 1 < n and pos[j + 1] == pos[i]:
            j += 1
        last = j + 1 if j + 1 < n and pos[j + 1] == 0 else j
        trades.append({
            "first_day": result.index[i].date(),
            "last_day": result.index[j].date(),
            "side": "long spread" if pos[i] > 0 else "short spread",
            "days": j - i + 1,
            "return_pct": round((np.prod(1 + net[i:last + 1]) - 1) * 100, 2),
            "still_open": j == n - 1,
        })
        i = j + 1
    return pd.DataFrame(trades, columns=["first_day", "last_day", "side", "days",
                                         "return_pct", "still_open"])


def metrics(returns: pd.Series) -> dict:
    """Same performance measures as module 01 (Sharpe with a 0% risk-free rate)."""
    equity = (1 + returns).cumprod()
    years = len(returns) / TRADING_DAYS
    cagr = equity.iloc[-1] ** (1 / years) - 1
    vol = returns.std() * np.sqrt(TRADING_DAYS)
    peak = equity.cummax().clip(lower=1.0)
    max_dd = (equity / peak - 1).min()
    return {
        "total_return": equity.iloc[-1] - 1,
        "cagr": cagr,
        "volatility": vol,
        "sharpe": returns.mean() * TRADING_DAYS / vol if vol > 0 else np.nan,
        "max_drawdown": max_dd,
        "calmar": cagr / abs(max_dd) if max_dd < 0 else np.nan,
    }


def run_strategy(prices, a, b, beta, alpha, start, end, window=Z_WINDOW,
                 entry=ENTRY_Z, lag=SIGNAL_LAG, cost_bps=COST_BPS):
    """Signals use all PAST data; trading starts flat at `start`."""
    signals = build_signals(prices, a, b, beta, alpha, window)
    z = signals["z"].loc[start:end]
    positions = generate_positions(z, entry=entry)
    return backtest(prices, a, b, beta, positions, lag=lag, cost_bps=cost_bps)


# =============================================================================
# STEP 7 - HONESTY CHECKS
# =============================================================================
def check_no_lookahead(prices, a, b, beta, alpha, test_start, full_result) -> bool:
    """
    Cut the data in the middle of the test period and run again. Past results
    must be identical: if they change, the code was peeking at the future.
    """
    cut = full_result.index[len(full_result) // 2]
    short = run_strategy(prices.loc[:cut], a, b, beta, alpha, test_start, None)
    return bool(np.allclose(short["net"], full_result.loc[:cut, "net"]))


def sensitivity(prices, a, b, beta, alpha, test_start) -> pd.DataFrame:
    """
    Out-of-sample Sharpe for neighbouring settings. This is a ROBUSTNESS check,
    not a menu: picking the best cell would turn the test set into training data.
    """
    rows = []
    for window in (40, 60, 90):
        for entry in (1.5, 2.0, 2.5):
            r = run_strategy(prices, a, b, beta, alpha, test_start, None, window, entry)
            rows.append({"window": window, "entry": entry, "cost_bps": COST_BPS,
                         "lag": SIGNAL_LAG, "sharpe": metrics(r["net"])["sharpe"]})
    for cost_bps, lag in ((0, 1), (15, 1), (COST_BPS, 2)):
        r = run_strategy(prices, a, b, beta, alpha, test_start, None,
                         lag=lag, cost_bps=cost_bps)
        rows.append({"window": Z_WINDOW, "entry": ENTRY_Z, "cost_bps": cost_bps,
                     "lag": lag, "sharpe": metrics(r["net"])["sharpe"]})
    return pd.DataFrame(rows).round(2)


# =============================================================================
# STEP 8 - CHARTS
# =============================================================================
def add_footer(fig, text: str, demo: bool) -> None:
    color = THEME["p5"] if demo else THEME["muted"]
    fig.text(0.5, 0.012, text, ha="center", va="bottom", fontsize=8.5, color=color)


def shade_oos(ax, test_start, end) -> None:
    ax.axvspan(test_start, end, color=THEME["fill"], zorder=0)


def plot_dashboard(prices, a, b, signals, result, test_start, footer, demo, out_file):
    """Chart 1 - the four panels. The blue shading is the out-of-sample period."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    (ax1, ax2), (ax3, ax4) = axes
    end = prices.index[-1]

    norm = prices[[a, b]] / prices[[a, b]].iloc[0]
    ax1.plot(norm.index, norm[a], color=THEME["paths"], lw=1.2, label=a)
    ax1.plot(norm.index, norm[b], color=THEME["median"], lw=1.2, label=b)
    ax1.set_title("Asset Prices (Normalized)")
    ax1.set_ylabel("Price (start = 1)")

    ax2.plot(signals.index, signals["spread"], color=THEME["paths"], lw=1, label="Spread")
    ax2.plot(signals.index, signals["mean"], color=THEME["p5"], ls="--", lw=1.2,
             label=f"Rolling mean ({Z_WINDOW}d)")
    for sign in (1, -1):
        ax2.plot(signals.index, signals["mean"] + sign * 2 * signals["std"],
                 color=THEME["accent"], ls="--", lw=0.9,
                 label="±2 std dev" if sign == 1 else None)
    ax2.set_title("Spread and Rolling Mean")
    ax2.set_ylabel("Spread (log)")

    ax3.plot(signals.index, signals["z"], color=THEME["paths"], lw=0.9, label="Z-score")
    ax3.axhline(0, color=THEME["muted"], lw=0.8)
    for level, color, ls, label in ((ENTRY_Z, THEME["p5"], "--", f"Entry (±{ENTRY_Z:g})"),
                                    (EXIT_Z, THEME["p95"], "--", f"Exit (±{EXIT_Z:g})"),
                                    (STOP_Z, THEME["accent"], ":", f"Stop (±{STOP_Z:g})")):
        ax3.axhline(level, color=color, ls=ls, lw=1.2, label=label)
        ax3.axhline(-level, color=color, ls=ls, lw=1.2)
    ax3.set_title("Rolling Z-Score")
    ax3.set_ylabel("Z-score")

    equity = (1 + result["net"]).cumprod()
    hold = prices[a].loc[result.index]
    hold = hold / hold.iloc[0]
    ax4.plot(equity.index, equity, color=THEME["paths"], lw=1.6, label="Pairs strategy (net)")
    ax4.plot(hold.index, hold, color=THEME["median"], lw=1.1, label=f"Buy & Hold {a}")
    ax4.axhline(1, color=THEME["muted"], lw=0.8)
    ax4.set_title("Backtest Performance")
    ax4.set_ylabel("Growth of 1")

    for ax in axes.flat:
        shade_oos(ax, test_start, end)
        ax.set_xlim(prices.index[0], end)
        ax.margins(y=0.18)
        ax.legend(loc="upper left", fontsize=8.5, ncol=2)

    fig.suptitle(f"Mean Reversion Pairs Strategy: {a} / {b}   (shaded = out-of-sample)",
                 fontsize=14, fontweight="bold")
    add_footer(fig, footer, demo)
    fig.tight_layout(rect=[0, 0.03, 1, 0.97])
    fig.savefig(out_file, dpi=170)
    plt.close(fig)


def plot_screening(train, table, selected, footer, demo, out_file):
    """Chart 2 - correlation is not cointegration."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    labels = [f"{r.asset_a} / {r.asset_b}\ncorr {r.correlation:.2f}" for r in table.itertuples()]
    colors = [THEME["paths"] if p < 0.05 else THEME["accent"] for p in table["coint_pvalue"]]
    ax1.barh(labels, table["coint_pvalue"], color=colors)
    ax1.axvline(0.05, color=THEME["p5"], ls="--", lw=1.8, label="5% threshold")
    for i, p in enumerate(table["coint_pvalue"]):
        ax1.text(p + 0.01, i, "<0.001" if p < 0.001 else f"{p:.3f}", va="center", fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 1.12)
    ax1.set_title("Cointegration p-value (training data)")
    ax1.set_xlabel("p-value (lower = stronger evidence)")
    ax1.legend(loc="lower right")

    # compare with the most correlated pair among the others
    others = table[~((table.asset_a == selected[0]) & (table.asset_b == selected[1]))]
    to_draw = [(selected, THEME["paths"])]
    if len(others):
        other = others.sort_values("correlation", ascending=False).iloc[0]
        to_draw.append(((other.asset_a, other.asset_b), THEME["median"]))
    for (a, b), color in to_draw:
        s = analyse_pair(train, a, b)
        spread = np.log(train[a]) - s["alpha"] - s["beta"] * np.log(train[b])
        ax2.plot(spread.index, spread, color=color, lw=1,
                 label=f"{a}/{b}: corr {s['correlation']:.2f}, p = {s['coint_pvalue']:.3f}")
    ax2.axhline(0, color=THEME["muted"], lw=0.8)
    ax2.set_title("Spreads: selected pair vs most correlated other pair")
    ax2.set_ylabel("Spread (log)")
    ax2.margins(y=0.18)
    ax2.legend(loc="upper left", fontsize=9)

    add_footer(fig, footer, demo)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(out_file, dpi=170)
    plt.close(fig)


def plot_out_of_sample(result, footer, demo, out_file):
    """Chart 3 - zoom on the only period that counts."""
    fig, axes = plt.subplots(3, 1, figsize=(15, 8.5), sharex=True,
                             gridspec_kw={"height_ratios": [2.2, 1, 0.8]})
    equity = (1 + result["net"]).cumprod()
    gross = (1 + result["gross"]).cumprod()
    axes[0].plot(gross.index, gross, color=THEME["accent"], lw=1.1, label="Before costs")
    axes[0].plot(equity.index, equity, color=THEME["paths"], lw=1.7, label="After costs")
    axes[0].axhline(1, color=THEME["muted"], lw=0.8)
    axes[0].set_title("Out-of-Sample Performance (growth of 1)")
    axes[0].legend(loc="upper left")

    dd = (equity / equity.cummax().clip(lower=1.0) - 1) * 100
    axes[1].fill_between(dd.index, dd, 0, color=THEME["p5"], alpha=0.35)
    axes[1].set_title("Drawdown")
    axes[1].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))

    axes[2].step(result.index, result["position"], where="post", color=THEME["paths"], lw=1.1)
    axes[2].set_yticks([-1, 0, 1], ["Short", "Flat", "Long"])
    axes[2].set_title("Position on the spread")

    add_footer(fig, footer, demo)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(out_file, dpi=170)
    plt.close(fig)


# =============================================================================
# STEP 9 - PUT IT ALL TOGETHER
# =============================================================================
def parse_args():
    p = argparse.ArgumentParser(description="Mean Reversion Pairs Strategy")
    p.add_argument("--demo", action="store_true", help="use SYNTHETIC data (offline test)")
    p.add_argument("--refresh", action="store_true", help="re-download prices")
    p.add_argument("--pair", nargs=2, metavar=("A", "B"), help="force a pair")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    apply_theme()
    OUTPUT_DIR.mkdir(exist_ok=True)

    pairs = DEMO_PAIRS if args.demo else list(CANDIDATE_PAIRS)
    if args.pair and tuple(args.pair) not in pairs:
        pairs.append(tuple(args.pair))
    tickers = sorted({t for pair in pairs for t in pair})

    # 1) data and train / test split
    prices = load_prices(tickers, demo=args.demo, refresh=args.refresh)
    train = prices.loc[:TRAIN_END]
    test_start = prices.loc[TRAIN_END:].index
    test_start = test_start[test_start > pd.Timestamp(TRAIN_END)][0]

    # 2) screen on TRAINING data only
    table = screen_pairs(train, pairs)
    print(f"\n=== Pair screening, training data up to {train.index[-1].date()} ===")
    print(table.drop(columns="alpha").round(3).to_string(index=False))
    table.round(4).to_csv(OUTPUT_DIR / "screening.csv", index=False)

    a, b = args.pair if args.pair else (table.asset_a.iloc[0], table.asset_b.iloc[0])
    chosen = table[(table.asset_a == a) & (table.asset_b == b)].iloc[0]
    print(f"\nSelected: {a} / {b} | p-value {chosen.coint_pvalue:.3f} | "
          f"hedge ratio {chosen.beta:.2f} | half-life {chosen.half_life:.0f} days")
    if chosen.coint_pvalue >= 0.05:
        print("WARNING: no evidence of cointegration at 5%. Treat the backtest as a "
              "negative control, not as a tradable strategy.")
    print(f"Note: {len(pairs)} pairs were tested; a stricter (Bonferroni) threshold "
          f"would be p < {0.05 / len(pairs):.4f}.")

    test_p = coint(np.log(prices.loc[test_start:, a]), np.log(prices.loc[test_start:, b]))[1]
    print(f"Diagnostic (not used for any decision): out-of-sample p-value = {test_p:.3f}")

    # 3) backtest: in-sample and out-of-sample, each starting flat
    beta, alpha = chosen.beta, chosen.alpha
    is_res = run_strategy(prices, a, b, beta, alpha, None, TRAIN_END)
    oos_res = run_strategy(prices, a, b, beta, alpha, test_start, None)

    ok = check_no_lookahead(prices, a, b, beta, alpha, test_start, oos_res)
    print(f"Look-ahead check (truncated data gives the same past): {'OK' if ok else 'FAILED'}")

    rows = {}
    hold = prices[a].pct_change().loc[test_start:]
    for name, res in (("Strategy in-sample", is_res), ("Strategy out-of-sample", oos_res)):
        trades = list_trades(res)
        rows[name] = {**metrics(res["net"]),
                      "time_invested": (res["position"] != 0).mean(),
                      "n_trades": len(trades),
                      "win_rate": (trades.return_pct > 0).mean() if len(trades) else np.nan,
                      "beta_to_a": res["net"].cov(prices[a].pct_change().loc[res.index])
                                   / prices[a].pct_change().loc[res.index].var()}
    rows[f"Buy & Hold {a} out-of-sample"] = metrics(hold)
    summary = pd.DataFrame(rows)
    print("\n=== Performance (fractions: 0.05 = 5%) ===")
    print(summary.round(3).to_string())
    summary.round(4).to_csv(OUTPUT_DIR / "performance_summary.csv")

    all_trades = pd.concat([list_trades(is_res).assign(sample="in"),
                            list_trades(oos_res).assign(sample="out")], ignore_index=True)
    all_trades.to_csv(OUTPUT_DIR / "trades.csv", index=False)

    sens = sensitivity(prices, a, b, beta, alpha, test_start)
    print("\n=== Out-of-sample robustness (do NOT pick the best row) ===")
    print(sens.to_string(index=False))
    sens.to_csv(OUTPUT_DIR / "sensitivity.csv", index=False)

    # 4) charts
    source = "SYNTHETIC DEMO DATA, NOT REAL PRICES" if args.demo else "Adjusted close, Yahoo Finance"
    footer = (f"{source} | {prices.index[0].date()} to {prices.index[-1].date()} | hedge ratio "
              f"fitted up to {TRAIN_END} | costs {COST_BPS:g} bps + {BORROW_RATE:.1%} borrow")
    signals = build_signals(prices, a, b, beta, alpha)
    full = pd.concat([is_res, oos_res])
    plot_dashboard(prices, a, b, signals, full, test_start, footer, args.demo,
                   OUTPUT_DIR / "01_pairs_dashboard.png")
    plot_screening(train, table, (a, b), footer, args.demo,
                   OUTPUT_DIR / "02_correlation_vs_cointegration.png")
    plot_out_of_sample(oos_res, footer, args.demo, OUTPUT_DIR / "03_out_of_sample.png")
    print(f"\nDone. Charts and CSV files saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
