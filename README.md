# Module 03 — Mean Reversion Pairs Strategy

Turns a chart of two similar stocks into a tested trade: find two economically related assets, check that their price gap is anchored (**cointegration**, not just correlation), trade its rolling z-score, and judge the result **out-of-sample**, with costs.

![Pairs dashboard](images/01_pairs_dashboard.png)

## Results: Visa / Mastercard, 2 Jan 2015 – 21 Dec 2026

Pair selected and hedge ratio fitted on 2015–2021 only. Tested from 2022 with frozen parameters, net of costs.

| | In-sample | Out-of-sample | Buy & Hold V (out-of-sample) |
|---|---:|---:|---:|
| Total return | 13.9% | 13.4% | 107.4% |
| CAGR | 1.9% | 2.6% | 15.9% |
| Volatility | 3.8% | 3.1% | 22.4% |
| Sharpe (rf = 0) | 0.51 | 0.83 | 0.77 |
| Max drawdown | −5.7% | −5.3% | −24.1% |
| Trades / win rate | 35 / 74% | 23 / 87% | |
| Time invested | 33% | 33% | |
| Beta to V | 0.00 | 0.00 | 1.00 |

![Correlation versus cointegration](images/02_correlation_vs_cointegration.png)

### What the results show

- **Correlation is not cointegration.** Over 2015–2021, XOM/CVX had a return correlation of 0.83 and a cointegration p-value of 0.75. Only V/MA (0.018) and KO/PEP (0.026) passed the 5% level.
- **The evidence is moderate.** Six pairs were tested, and no pair passes the stricter Bonferroni threshold (0.0083).
- **The edge is small and market-neutral.** 2.6% a year with 3.1% volatility and a beta to V of about zero.
- **It is not clearly different from luck.** 23 trades over about five years is a small sample.
- **It is sensitive to execution.** The Sharpe falls from 0.83 to 0.41 with one extra day of delay, and to 0.53 with 15 bps costs.
- **The settings used score highest in the grid.** The other window and threshold combinations give 0.37 to 0.74. All are positive.
- **The frozen spread drifts.** From 2025 to 2026 it moves far above its 2015–2021 range. The rolling z-score adapts to this, which can hide a weakening relationship.

![Out-of-sample performance](images/03_out_of_sample.png)

## What it does

1. **Fetch** adjusted daily prices for six candidate pairs (cached).
2. **Screen** them on 2015–2021 only: return correlation, Engle-Granger p-value, hedge ratio, half-life.
3. **Build** the spread `ln A − alpha − beta · ln B` and its 60-day rolling z-score.
4. **Trade**: enter at |z| ≥ 2, exit at |z| ≤ 0.5, stop at |z| ≥ 4.
5. **Backtest** 2022 onwards with frozen parameters, 5 bps trading cost and 0.5% yearly borrow fee.
6. **Check** for look-ahead bias and robustness to window, threshold, cost and delay.

## How the trade is read

The **spread** is the gap between the two log prices once the hedge ratio is applied. The **z-score** says how unusual today's gap is compared with the last 60 days.

| z-score | Meaning | Position |
|---|---|---|
| +2 or more | A is expensive against B | Short A, long B |
| −2 or less | A is cheap against B | Long A, short B |
| Back within ±0.5 | The gap has closed | Exit |
| ±4 or beyond | The relationship may be broken | Stop |

## No look-ahead bias

As in Module 01, a signal seen at the close of day *t* is only traded on day *t+1*:

```python
held = positions.shift(lag).fillna(0.0)          # signal today, position tomorrow
gross = held * (w_a * ret[a] + w_b * ret[b])     # long one leg, short the other
```

The module also **tests** it: `check_no_lookahead` cuts the data in the middle of the test period, runs the strategy again and checks that the past daily returns are unchanged. The hedge ratio and the pair choice use 2015–2021 only.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python pairs_trading.py                    # real data
python pairs_trading.py --pair KO PEP      # force a pair
python pairs_trading.py --demo             # offline demo with fake data
```

Outputs: a printed screening table and performance table, three charts and four CSV files (`screening`, `performance_summary`, `trades`, `sensitivity`), all saved in `images/`.

## Options

| Flag | Meaning |
|---|---|
| `--pair A B` | Trade this pair instead of the lowest p-value one |
| `--refresh` | Re-download prices instead of using the cache |
| `--demo` | Use SYNTHETIC data (charts are labelled as synthetic) |

Pairs, dates, thresholds and costs are set in the configuration block at the top of the script.

## Limitations

- One pair and one train/test split.
- Frozen hedge ratio; real relationships can break.
- Daily rebalancing assumed, its cost ignored; no taxes or market impact.
- No interest on idle cash, no margin requirements.
- Candidate list chosen today, among surviving companies.

## Next

Module 04: efficient frontier portfolio optimiser.

*Educational project, not investment advice.*
