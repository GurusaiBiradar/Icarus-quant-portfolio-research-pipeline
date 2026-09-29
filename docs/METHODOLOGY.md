# Methodology

This document explains exactly what each stage of Icarus computes, why, and how look-ahead bias is ruled out. It is the technical companion to the [README](../README.md). Every number refers to the committed results in [`results/`](../results): daily prices from 29 Sep 2021 to 29 Sep 2026, and 47 monthly out-of-sample periods from 31 Oct 2022 to 29 Sep 2026.

**Contents**

1. [Data and universe](#1-data-and-universe)
2. [Timeline](#2-timeline)
3. [Signals](#3-signals)
4. [Alpha models](#4-alpha-models)
5. [Risk model](#5-risk-model)
6. [Portfolio construction](#6-portfolio-construction)
7. [Backtest mechanics](#7-backtest-mechanics)
8. [Look-ahead audit](#8-look-ahead-audit)
9. [Evaluation metrics](#9-evaluation-metrics)
10. [Reading the results](#10-reading-the-results)
11. [References](#11-references)

---

## 1. Data and universe

*Code: [`universe.py`](../src/universe.py), [`data_pipeline.py`](../src/data_pipeline.py)*

**Prices.** Five years of daily closes and volumes from yfinance with `auto_adjust=True`, so closes are adjusted for splits and dividends and price returns approximate total returns. Cleaning drops duplicate (date, stock) rows and non-positive prices or volumes. Gaps are not forward-filled.

**Universe construction.**

1. Scrape the current S&P 500 list from Wikipedia and sort it alphabetically, so the seeded sample doesn't depend on the page's row order.
2. Randomly sample 150 candidates (seed 42).
3. Keep the stocks that pass all three filters over the download window:

   | Filter | Threshold | Why |
   |---|---|---|
   | Average close | ≥ \$5 | excludes penny-stock microstructure effects |
   | Average daily dollar volume | ≥ \$5M | tradeable at portfolio scale |
   | Trading days of history | ≥ 756 (~3 years) | enough history for the 12-month signal plus training |

   148 of 150 pass; SOLV (630 days) and VLTO (749 days) fail on history.
4. Randomly sample 50 of the survivors (seed 42). They span 10 of the 11 GICS sectors; no Energy stock happened to be drawn. The company names and sectors come from the same Wikipedia table and are saved in [`results/universe.csv`](../results/universe.csv).

One selected stock, KVUE, only started trading in May 2023. The pipeline handles this explicitly: a stock has no score, and so cannot be held, until every one of its signals is observable.

**Known bias.** Membership is *today's* S&P 500 applied to past prices (survivorship bias). Stocks that were removed from the index or delisted during the period are missing, which flatters returns. A point-in-time membership history would fix this; it is the most important data upgrade.

---

## 2. Timeline

*Code: [`backtest_loop.py`](../src/backtest_loop.py)*

- **Rebalance dates** are the last actual trading day of each calendar month (not synthetic month-ends that could fall on a weekend).
- **Burn-in.** The first 13 months are used only as history: 12 months for the momentum lookback plus one month of margin. The first live rebalance is 31 Oct 2022.
- **Out-of-sample periods.** 48 rebalances from Oct 2022 to Sep 2026 give 47 completed holding periods. The last rebalance (29 Sep 2026) sets the current portfolio, whose return is not yet known.
- **Expanding window.** At every rebalance, all stages see the full history up to that date, never after it.

---

## 3. Signals

*Code: [`factors.py`](../src/factors.py)*

Let $P_i(d)$ be the last available close of stock $i$ on or before calendar date $d$. For a rebalance date $T$:

```math
\text{MOM}_{i,T} = \frac{P_i(T - 1\,\text{month})}{P_i(T - 12\,\text{months})} - 1
\qquad\qquad
\text{REV}_{i,T} = \frac{P_i(T)}{P_i(T - 1\,\text{month})} - 1
```

- **Momentum (12-1).** The return over the past year, *skipping the most recent month*. Stocks that have trended up tend to keep outperforming over the medium term (Jegadeesh & Titman, 1993). The skip month exists because the last month's return tends to *reverse*, which would contaminate the trend signal. Higher is better.
- **Short-term reversal (1 month).** Last month's return. Recent losers tend to bounce back over the following month (Jegadeesh, 1990). Lower is better.

**Why calendar lookbacks, not row shifts.** `close.shift(21)` means "21 rows ago". If data is missing it silently reaches further back than intended, and it treats every month as 21 trading days. Instead, $T - 12$ months is computed as an exact calendar date (`pd.DateOffset`) and resolved to the last trading day on or before it (`Series.asof`). When that date is before the series starts, the signal is `NaN`, never a wrong number.

**Why reversal rather than a value signal like P/E.** yfinance only exposes *today's* P/E. Using it in a backtest would stamp current valuations onto every past date, which is look-ahead bias. Reversal comes from the same price history as momentum and is point-in-time by construction.

---

## 4. Alpha models

*Code: [`alpha_model.py`](../src/alpha_model.py)*

Both models implement one interface (`fit(X, y)` and `predict_scores(cross_section)`), so the backtest loop never branches on the model type.

### 4.1 Rank-average baseline

Each month, rank every stock on each signal as a cross-sectional percentile in $(0, 1]$, oriented so that higher means "more attractive". Then average:

```math
s_{i,T} = \tfrac{1}{2}\Big(\operatorname{pct\,rank}(\text{MOM}_{i,T}) + \operatorname{pct\,rank}(-\text{REV}_{i,T})\Big)
```

It has no parameters and needs no training, which makes it the natural baseline: any learned model has to beat it to justify its complexity.

### 4.2 XGBoost challenger

A gradient-boosted tree regressor (Chen & Guestrin, 2016) that learns a mapping from the two signals to next month's return.

- **Training data.** One row per (stock, past rebalance date): features $(\text{MOM}_{i,t}, \text{REV}_{i,t})$ and target $P_i(t_{+1}) / P_i(t) - 1$, pooled across all stocks and all months whose outcome is already known at $T$. Rows with missing values are dropped.
- **Retrained every month** on the growing history: 49 rows at the first rebalance (only one month has a valid 12-month signal by then), 2,380 rows by the last.
- **Hyperparameters, fixed in advance:** 100 trees, depth 3, learning rate 0.05, 80% row subsampling. They are deliberately shallow for a two-feature, low-signal problem, and not tuned on the backtest.
- **Decision rule, set before the results:** XGBoost replaces the baseline only if it beats it out of sample.

### 4.3 Missing data rule

A stock gets a score only if every signal is observable at $T$. The rank-average model enforces this naturally. XGBoost would happily predict from `NaN` features (trees route missing values down a default branch), so the backtest masks its output too.

### 4.4 From scores to expected returns

The optimizer needs expected returns, but the two models speak different units: percentile ranks in $(0, 1]$ versus predicted returns of roughly $\pm 0.01$. Fed directly to the optimizer, percentile ranks overwhelm the risk term (monthly variances are around $0.005$), and every portfolio collapses to "the top 10 stocks at the 10% cap". An early version of this project did exactly that.

The fix is Grinold & Kahn's standard conversion:

```math
\alpha_{i,T} = \text{IC} \times \sigma_{i,T} \times z_{i,T},
\qquad
z_{i,T} = \frac{s_{i,T} - \bar{s}_T}{\operatorname{sd}(s_T)}
```

- $z$ is the cross-sectional z-score of the model's scores (unit-free, so any model's output works).
- $\sigma_{i,T}$ is the stock's monthly volatility from the risk model.
- $\text{IC} = 0.05$ is the *assumed* forecasting skill, a typical figure for a decent equity signal.

The assumed IC sets how aggressively the optimizer tilts towards the signal. It is an input, not a result. The *realized* IC is measured separately (§9), and here it turned out to be about zero.

---

## 5. Risk model

*Code: [`risk_model.py`](../src/risk_model.py)*

1. Daily log returns $r_{i,t} = \ln(P_{i,t}/P_{i,t-1})$ for the scored stocks, using all days up to $T$. Days with any missing value are dropped.
2. Ledoit-Wolf shrinkage (Ledoit & Wolf, 2004) of the sample covariance $S$ towards a scaled identity:

   ```math
   \hat{\Sigma}_{\text{daily}} = (1 - \delta^{*})\, S + \delta^{*} \mu I,
   \qquad
   \mu = \operatorname{tr}(S) / N
   ```

   where $\delta^{*} \in [0, 1]$ is the analytically optimal shrinkage intensity (it minimizes expected squared error against the true covariance).
3. Scale to monthly units: $\hat{\Sigma} = 21 \, \hat{\Sigma}_{\text{daily}}$ (≈ 21 trading days per month), matching the monthly alphas.
4. Check positive semi-definiteness (minimum eigenvalue ≥ −1e-8) before every optimization.

**What shrinkage actually did here.** Mean-variance optimizers amplify covariance errors, which is why shrinkage is the standard default. It is worth being precise about its effect in this backtest, though. With 49 stocks and 274 to 1,254 daily observations, the optimal intensity was only **2–3%**. The condition number fell from about 400 to 270 at the first rebalance, and from 170 to 140 at the last. The sample covariance was already reasonably conditioned, so shrinkage is insurance here rather than a rescue. It would matter much more with hundreds of stocks or a short estimation window.

---

## 6. Portfolio construction

*Code: [`optimizer.py`](../src/optimizer.py)*

```math
\max_{w}\; \alpha^{\top} w \;-\; \lambda\, w^{\top} \hat{\Sigma}\, w
\quad \text{subject to} \quad
\mathbf{1}^{\top} w = 1,\quad 0 \le w_i \le 0.10
```

- **Fully invested, long-only, at most 10% per stock**, so at least 10 holdings.
- **Risk aversion** $\lambda = 1$, fixed in advance and *not* tuned on the backtest; tuning it on the same data used to report results would be data snooping.
- Solved with cvxpy (default QP solver: OSQP). If the problem is infeasible (fewer than 10 scored stocks), the loop falls back to equal weights over the scored stocks.
- **What it produced:** Rank-Average held 12.0 stocks on average, 8.3 of them at the 10% cap, with an average monthly one-way turnover of 65% (XGBoost: 12.3 holdings, 71% turnover).

---

## 7. Backtest mechanics

For each rebalance date $T$, with next rebalance $T_{+1}$:

1. Slice prices to dates $\le T$.
2. Compute signals on the slice.
3. Refit the model on all (signal, next-month return) pairs whose outcome is known at $T$.
4. Score the cross-section at $T$ and mask stocks with missing signals.
5. Estimate $\hat{\Sigma}$ from returns up to $T$ and convert scores to $\alpha$.
6. Optimize for weights $w_T$.
7. Hold them to $T_{+1}$. The period return is $R_{p} = \sum_i w_{i,T}\,\big(P_i(T_{+1})/P_i(T) - 1\big)$, which is the exact buy-and-hold return of that portfolio (weights drift within the month; nothing is rebalanced mid-month).

**Benchmark.** The equal-weight (1/N) portfolio holds every stock with a price at $T$ at weight $1/N$, on the same dates. It uses no signal and no risk model, so it isolates whether stock selection adds anything. It is a surprisingly hard benchmark to beat (DeMiguel, Garlappi & Uppal, 2009).

**Not modelled:** transaction costs, market impact, and fills other than month-end closes. A 65% one-way turnover means about 130% of the portfolio is bought or sold each month. At a modest 10 bp per trade that costs about 1.6% a year, more than half of the rank-average strategy's 2.6% edge over 1/N (which only trades to undo each month's price drift).

---

## 8. Look-ahead audit

Look-ahead bias, using information in the backtest that wasn't available at the time, is the most common way a backtest lies. Here is how each stage prevents it, and where the tests check it:

| Stage | How future information could leak | How it is prevented | Tested in |
|---|---|---|---|
| Signals | a lookback lands on the wrong date, or missing history is filled | calendar `DateOffset` + `asof`; `NaN` before enough history exists | `TestPricesAsOf`, `TestMomentum::test_nan_before_12_months`, `TestValidateNoLookahead` |
| Model training | training on returns not yet realized at $T$ | pairs only up to $T$; the last pair's outcome is the return *into* $T$ | `TestBuildTrainingDataset::test_all_but_last_date_in_X` |
| Train/test split | random shuffling mixes future and past | chronological expanding window, never shuffled | by construction in `run_backtest` |
| Risk model | covariance estimated with later returns | prices sliced to $\le T$ before any computation | by construction in `run_backtest` |
| Universe | selecting stocks using later information | filters use the full window (**a known leak**, together with current index membership) | documented as a limitation |
| **End to end** | anything above | **scramble every price after a cutoff and rerun: weights and closed-period returns up to the cutoff must not change** | `test_future_prices_cannot_change_past_decisions` (both models) |

The end-to-end test is the strongest check, because it doesn't trust any single stage's reasoning. It was also verified to *fail* when a deliberate leak is injected (signals computed one month ahead), so it really does detect look-ahead.

The universe row is honest about the remaining leak. The liquidity and history filters, and index membership itself, are evaluated with information from the whole five-year window. This is standard for a study of this scope but should be named.

---

## 9. Evaluation metrics

*Code: [`evaluation.py`](../src/evaluation.py): all written from first principles and unit-tested against hand-computed examples.*

All metrics use the $n = 47$ monthly returns $R_t$. The risk-free rate is a constant $r_f = 2\%$ a year, or $r_f/12$ a month.

| Metric | Definition | Notes |
|---|---|---|
| Sharpe ratio | $\sqrt{12}\;\dfrac{\operatorname{mean}(R_t - r_f/12)}{\operatorname{sd}(R_t - r_f/12)}$ | annualized with $\sqrt{12}$ because returns are monthly |
| Sharpe standard error | $\sqrt{12}\,\sqrt{\big(1 + \tfrac{1}{2}\mathrm{SR}_m^2\big)/n}$ | Lo (2002), iid returns; $\mathrm{SR}_m$ is the monthly Sharpe |
| Annual return (CAGR) | $\big(\prod_t (1 + R_t)\big)^{12/n} - 1$ | |
| Volatility | $\sqrt{12}\,\operatorname{sd}(R_t)$ | |
| Drawdown | $W_t / \max(1, \max_{s \le t} W_s) - 1$, where $W_t = \prod_{s \le t}(1 + R_s)$ | the starting capital counts as the first peak |
| Information coefficient | $\mathrm{IC}_T = \operatorname{corr}\big(\operatorname{rank}(s_{\cdot,T}),\, \operatorname{rank}(R_{\cdot,T \to T_{+1}})\big)$ | Spearman: Pearson correlation of ranks, across all scored stocks |
| Mean IC and its t-statistic | $\overline{\mathrm{IC}}$, $\;t = \overline{\mathrm{IC}} / \big(\operatorname{sd}(\mathrm{IC}) / \sqrt{n}\big)$ | is the ranking skill distinguishable from zero? |
| IC information ratio | $\sqrt{12}\;\overline{\mathrm{IC}} / \operatorname{sd}(\mathrm{IC})$ | consistency of the skill |
| Excess return vs 1/N | $12 \cdot \operatorname{mean}(R_t - R^{1/N}_t)$, with its t-statistic | does the strategy beat the benchmark? |

---

## 10. Reading the results

| Portfolio | Sharpe (± s.e.) | Annual return | Volatility | Worst drawdown | Mean IC (t) | Excess vs 1/N (t) |
|---|---|---|---|---|---|---|
| Rank-Average | 1.19 ± 0.52 | 18.6% | 13.5% | −6.8% | +0.001 (0.03) | +2.6% / yr (0.85) |
| Equal-weight 1/N | 0.99 ± 0.52 | 15.6% | 13.6% | −10.0% | — | — |
| XGBoost | 0.69 ± 0.51 | 10.8% | 13.3% | −8.7% | −0.034 (−1.52) | −4.4% / yr (−1.18) |

**1. The edge over 1/N is not statistically significant.** The rank-average strategy beat the benchmark in 24 of 47 months, a coin flip, with t = 0.85. Each Sharpe ratio has a standard error of about 0.5, so the 0.2 gap between Rank-Average and 1/N is well inside the noise. Forty-seven months is simply too short to separate a modest edge from luck.

**2. Positive Sharpe, zero IC: the return is mostly market, not skill.** Every portfolio here is long-only and fully invested in large US stocks during a strong market, so all three earn the market's return. IC isolates *ranking* skill, the part a stock-selection model is responsible for, and it is approximately zero.

**3. Signal decay.** The rank-average IC was +0.036 in the first half of the sample (Oct 2022 – Sep 2024) and −0.032 in the second half. Neither half is significant on its own, but the direction is consistent with the well-documented weakening of simple price signals in large caps.

**4. XGBoost's rejection is not a cold-start artifact.** It starts with only 49 training rows, so a natural objection is that it never had a fair chance. But its IC got *worse* as its training set grew: −0.019 in the first half and −0.048 in the second, while its excess return fell from −1.9% to −6.7% a year. With only two features that carry little information, extra flexibility mostly fits noise.

**5. IC and portfolio returns measure different things.** IC is computed across all ~49 scored stocks; the portfolio holds only about 12. A signal can be useless on average across the whole cross-section yet occasionally right about its top picks, or the reverse. This is one reason the two can disagree month to month.

**What would make the result convincing:** a longer history (at least 10 years, spanning more market regimes), a point-in-time universe, a larger cross-section, transaction costs, and a pre-registered test of the strategy against 1/N rather than an eyeballed comparison.

---

## 11. References

- Chen, T. & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System.* KDD.
- DeMiguel, V., Garlappi, L. & Uppal, R. (2009). *Optimal Versus Naive Diversification: How Inefficient is the 1/N Portfolio Strategy?* Review of Financial Studies.
- Grinold, R. & Kahn, R. (2000). *Active Portfolio Management*, 2nd ed. McGraw-Hill.
- Jegadeesh, N. (1990). *Evidence of Predictable Behavior of Security Returns.* Journal of Finance.
- Jegadeesh, N. & Titman, S. (1993). *Returns to Buying Winners and Selling Losers.* Journal of Finance.
- Ledoit, O. & Wolf, M. (2004). *A Well-Conditioned Estimator for Large-Dimensional Covariance Matrices.* Journal of Multivariate Analysis.
- Lo, A. (2002). *The Statistics of Sharpe Ratios.* Financial Analysts Journal.
