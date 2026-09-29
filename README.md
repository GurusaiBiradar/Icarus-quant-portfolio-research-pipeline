# Icarus

**An end-to-end quantitative equity research pipeline.** It builds a stock universe, computes momentum and reversal signals, turns them into forecasts with two competing models, estimates risk, optimizes a portfolio, and then tests the whole process month by month on data it had not seen yet.

[![tests](https://github.com/GurusaiBiradar/Icarus-Quant-Portfolio-Research-Pipeline/actions/workflows/tests.yml/badge.svg)](https://github.com/GurusaiBiradar/Icarus-Quant-Portfolio-Research-Pipeline/actions/workflows/tests.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

![Icarus dashboard: headline result, metric tiles and growth-of-$1 chart](docs/images/dashboard_overview.png)

| | |
|---|---|
| **Universe** | 50 randomly sampled S&P 500 stocks across 10 sectors, 5 years of daily prices (Sep 2021 – Sep 2026) |
| **Signals** | 12-1 month momentum and 1-month reversal |
| **Models** | Rank-average baseline vs an XGBoost challenger |
| **Portfolio** | Ledoit-Wolf risk model → long-only mean-variance optimizer, at most 10% per stock |
| **Test** | Walk-forward: 47 monthly rebalances, each using only data available on that date |
| **Evaluation** | Sharpe ratio with its standard error, drawdown, information coefficient, t-statistics — all hand-written |

---

## Results

Out of sample, October 2022 – September 2026 (47 monthly rebalances):

| Portfolio | Growth of \$1 | Sharpe (± s.e.) | Annual return | Volatility | Worst drawdown | Mean IC (t-stat) |
|---|---|---|---|---|---|---|
| **Rank-Average** (retained) | **\$1.95** | **1.19 ± 0.52** | **18.6%** | 13.5% | **−6.8%** | +0.001 (0.03) |
| Equal-weight 1/N (benchmark) | \$1.77 | 0.99 ± 0.52 | 15.6% | 13.6% | −10.0% | — |
| XGBoost (rejected) | \$1.49 | 0.69 ± 0.51 | 10.8% | 13.3% | −8.7% | −0.034 (−1.52) |

**What this shows, and what it doesn't**

- The rank-average strategy beat an equal-weight portfolio of the same 50 stocks by **+2.6% a year at the same volatility**, with a shallower worst drawdown.
- **That edge is not statistically significant.** It won in only 24 of 47 months (t = 0.85, where about 2 is the usual bar), and a Sharpe ratio estimated from 47 monthly returns has a standard error of about ±0.5. Its mean IC (the rank correlation between forecasts and what happened next) is indistinguishable from zero.
- **XGBoost was rejected.** It would only have been kept if it beat the simple baseline out of sample. It lost on IC, on Sharpe, and against 1/N (−4.4% a year). With two factors and 50 stocks there is too little signal to learn before overfitting.
- **Why a positive Sharpe with an IC of zero?** A long-only portfolio earns the market's return. Most of the 18.6% is equity-market exposure during a strong period, not stock-picking skill. IC measures ranking skill; Sharpe measures total risk-adjusted return.

The conclusion is a sound, look-ahead-free research process whose signal is unproven on this sample, which is what most honest backtests look like.

<details>
<summary><b>More from the dashboard</b> — signal quality and holdings</summary>

![Information coefficient per month and the XGBoost verdict](docs/images/dashboard_signal.png)

![Current portfolio and a heatmap of weights over time](docs/images/dashboard_holdings.png)

</details>

---

## How it works

```mermaid
flowchart LR
    U["Universe<br/>50 S&P 500 stocks"] --> D["Clean prices<br/>5 years, daily"]
    subgraph LOOP["Every month, using only data up to that date"]
        direction LR
        F["Signals<br/>momentum · reversal"] --> A["Alpha model<br/>rank-average or XGBoost"]
        R["Risk model<br/>Ledoit-Wolf"]
        A --> O["Optimizer<br/>mean-variance, ≤ 10% per stock"]
        R --> O
    end
    D --> F
    D --> R
    O --> E["Evaluation<br/>Sharpe · drawdown · IC"]
    E --> S["Streamlit dashboard"]
```

| Stage | Module | What it does |
|---|---|---|
| Universe | [`universe.py`](src/universe.py) | Scrapes the S&P 500 list, samples 150 candidates, keeps those with price ≥ \$5, liquidity ≥ \$5M a day and ≥ 3 years of history, then samples 50 |
| Data | [`data_pipeline.py`](src/data_pipeline.py) | Cleans prices and pivots them into date × stock panels |
| Signals | [`factors.py`](src/factors.py) | 12-1 month momentum and 1-month reversal, with calendar-exact lookbacks |
| Alpha | [`alpha_model.py`](src/alpha_model.py) | Rank-average baseline and XGBoost behind one interface; converts scores to expected returns |
| Risk | [`risk_model.py`](src/risk_model.py) | Ledoit-Wolf shrinkage covariance from daily returns |
| Portfolio | [`optimizer.py`](src/optimizer.py) | Maximizes expected return minus a risk penalty: long-only, fully invested, ≤ 10% per stock (cvxpy) |
| Backtest | [`backtest_loop.py`](src/backtest_loop.py) | Re-runs signals → model → risk → optimizer every month on the data available then, plus a 1/N benchmark on the same dates |
| Evaluation | [`evaluation.py`](src/evaluation.py) | Sharpe and its standard error, drawdown, IC, t-statistics |
| Dashboard | [`app.py`](app.py) | Streamlit app over the precomputed results |

**The maths behind every stage, a look-ahead audit and a deeper reading of the results are in [docs/METHODOLOGY.md](docs/METHODOLOGY.md).**

---

## Design decisions

**No look-ahead bias, by construction.** Signals at date T use calendar-exact lookbacks (`DateOffset` + `asof()`), which return nothing until enough history exists instead of quietly reading the wrong row the way `shift(21)` can. Models train only on months whose outcome was already known at T, in date order, never shuffled. The covariance matrix at T sees returns up to T only. An end-to-end test scrambles every price after a cutoff date and checks that no earlier decision changes; it was verified to catch a deliberately injected leak.

**Reversal instead of P/E.** yfinance only provides *today's* P/E. Using it in a backtest would copy current valuations into every past month and leak the future. Reversal is built from the same price history as momentum, so it is automatically point-in-time.

**Ledoit-Wolf shrinkage.** Optimizers amplify errors in the covariance matrix. Ledoit-Wolf shrinks the sample estimate towards a structured target by an analytically optimal amount and always returns the positive semi-definite matrix the solver needs. I measured what it does here: with 49 stocks and 270 to 1,250 days of returns, the optimal shrinkage is only 2–3%, so it is a safe default rather than a rescue. It would matter far more with a larger universe or a shorter window.

**One scale for every model.** The rank-average model outputs percentile ranks (0 to 1); XGBoost outputs predicted returns (around ±0.01). Fed straight into the optimizer, the ranks overwhelmed the risk term and every portfolio became "top 10 stocks at the cap". Converting any model's scores to expected returns with Grinold & Kahn's **α = IC × σ × z** makes the risk model matter and makes the two models directly comparable.

**A challenger has to earn its place.** XGBoost was only going to replace the rank-average baseline if it won out of sample. It did not, and the result is reported rather than tuned away.

**Fail loudly.** An early version silently fell back to a hardcoded list of 30 mega-caps whenever the S&P 500 scrape failed, which quietly produced a far more biased backtest. It now warns, and the ticker list is sorted before seeded sampling so the universe is reproducible.

**Metrics written from first principles.** Sharpe ratio, its standard error (Lo, 2002), drawdown, Spearman IC and t-statistics are implemented and unit-tested in [`evaluation.py`](src/evaluation.py) rather than imported from a performance library.

---

## Limitations

- **Survivorship bias.** The universe is today's S&P 500 applied to past prices. Companies that were removed or went bankrupt are missing, which flatters returns.
- **Short sample.** 47 monthly periods give wide confidence intervals: every Sharpe above is ±0.5.
- **No transaction costs.** Turnover averages about 65% a month. At just 10 bp per trade that would cost roughly 1.6% a year, more than half of the +2.6% edge.
- **Execution is out of scope.** Trades fill at month-end closing prices with no market impact. That is deliberate: the project targets research, not trading infrastructure.
- **Simple conventions.** A constant 2% annual risk-free rate; Sharpe is computed from monthly returns and annualized by √12. The training window only expands (no rolling window) and model hyperparameters are fixed.

---

## Run it yourself

```bash
git clone https://github.com/GurusaiBiradar/Icarus-Quant-Portfolio-Research-Pipeline.git
cd Icarus-Quant-Portfolio-Research-Pipeline
pip install -r requirements.txt       # Python 3.11

streamlit run app.py                  # open the dashboard on the committed results
python run_pipeline.py --refresh      # download fresh prices and rerun everything
```

`--refresh` pulls the latest five years of prices, so the numbers will differ from the ones above.

To run the tests:

```bash
pip install -r requirements-dev.txt
pytest                                           # full suite (~5 min, includes an end-to-end backtest)
pytest --ignore=tests/test_backtest_loop.py      # fast suite (~10 s)
```

<details>
<summary><b>Project structure</b></summary>

```
src/
  universe.py         S&P 500 scrape, liquidity and history filters, sampling
  data_pipeline.py    cleaning, date × stock panels, Parquet I/O
  factors.py          momentum and reversal signals
  alpha_model.py      rank-average and XGBoost models, scores → expected returns
  risk_model.py       Ledoit-Wolf covariance
  optimizer.py        mean-variance optimizer (cvxpy)
  backtest_loop.py    monthly walk-forward loop and 1/N benchmark
  evaluation.py       Sharpe, standard error, drawdown, IC, t-statistics
tests/                one test file per module, plus a headless dashboard test
results/              backtest outputs the dashboard reads (committed)
data/                 downloaded prices (not committed; rebuilt by run_pipeline.py)
run_pipeline.py       runs every stage and writes results/
app.py                Streamlit dashboard
```

</details>

---

## Next steps

Rolling training window · walk-forward hyperparameter tuning · quality and value factors · sector constraints · transaction-cost model · point-in-time index membership · risk parity, Black-Litterman and HRP portfolios · VaR/CVaR limits.

## Author

**Gurusai Biradar** · [GitHub](https://github.com/GurusaiBiradar)

Licensed under the [MIT License](LICENSE).
