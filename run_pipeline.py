"""
Full pipeline runner — downloads price data, runs both backtests and the
equal-weight benchmark, and writes the outputs the Streamlit dashboard reads:

    data/     downloaded + cleaned prices (gitignored, regenerable)
    results/  weights, returns, scores, IC, metrics.csv, universe.csv (committed)

Usage:
    conda activate icarus
    python run_pipeline.py             # reuse cached prices if present
    python run_pipeline.py --refresh   # re-download prices and rebuild the universe

Close data is cached after the first run, so re-running skips the download.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from src.alpha_model import RankAverageModel, XGBoostAlphaModel
from src.backtest_loop import generate_rebalance_dates, run_backtest, run_equal_weight_benchmark
from src.data_pipeline import build_pipeline, load_processed_panel
from src.evaluation import build_realized_returns, ic_ir, ic_series, sharpe_ratio, summarize
from src.universe import UniverseConfig, build_universe

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"          # downloaded prices — large, regenerable, gitignored
RESULTS_DIR = ROOT / "results"    # backtest outputs — small, committed, read by app.py
DATA_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_or_build_close(refresh: bool) -> pd.DataFrame:
    """Return the close panel, downloading via yfinance if not cached."""
    cache = DATA_DIR / "processed_close.parquet"
    if cache.exists() and not refresh:
        print("  Loading cached close panel from data/processed_close.parquet")
        return load_processed_panel("close")

    print("  Downloading price data (~1 min) …")
    cfg = UniverseConfig(
        min_avg_dollar_volume=5_000_000,
        min_price=5.0,
        min_history_days=756,
        lookback_window=1260,
    )
    universe, price_long, filter_report = build_universe(n_sample=50, config=cfg, period="5y")
    # Every candidate's filter stats, plus which ones were sampled into the universe
    filter_report["selected"] = filter_report["ticker"].isin(universe)
    filter_report.sort_values("ticker").to_csv(
        RESULTS_DIR / "universe.csv", index=False, float_format="%.2f"
    )

    panels = build_pipeline(price_long)   # also writes raw + processed Parquet
    print(f"  Universe: {panels['close'].shape[1]} tickers × "
          f"{panels['close'].shape[0]} trading days")
    return panels["close"]


def _run_model(close_wide: pd.DataFrame, model, label: str) -> dict:
    print(f"  Running backtest [{label}] …")
    t0 = time.time()
    result = run_backtest(
        close_wide,
        model,
        burn_in_months=13,
        max_weight=0.10,
        capture_scores=True,
    )
    elapsed = time.time() - t0
    n = len(result["portfolio_returns"])
    sr = sharpe_ratio(result["portfolio_returns"])
    print(f"    {n} periods  |  annualised Sharpe = {sr:.2f}  |  {elapsed:.0f}s")

    result["weights"].to_parquet(RESULTS_DIR / f"backtest_weights_{label}.parquet")
    result["portfolio_returns"].to_frame().to_parquet(
        RESULTS_DIR / f"portfolio_returns_{label}.parquet"
    )
    if "scores" in result:
        result["scores"].to_parquet(RESULTS_DIR / f"backtest_scores_{label}.parquet")
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Icarus research pipeline.")
    parser.add_argument(
        "--refresh", action="store_true",
        help="re-download prices and rebuild the universe instead of using the cache",
    )
    args = parser.parse_args()

    print("\n=== Icarus pipeline ===\n")

    # ── Stage 1: universe + data ─────────────────────────────────────────────
    print("[1/4] Universe & data")
    close_wide = _load_or_build_close(refresh=args.refresh)

    # ── Stage 2: realized returns (for IC) ───────────────────────────────────
    print("[2/4] Realized returns")
    all_rebal  = generate_rebalance_dates(close_wide)
    realized   = build_realized_returns(close_wide, all_rebal)
    realized.to_parquet(DATA_DIR / "realized_returns.parquet")
    print(f"  {len(realized)} rebalance periods")

    # ── Stage 3: backtests ───────────────────────────────────────────────────
    print("[3/4] Backtests")
    results = {
        "rank": _run_model(close_wide, RankAverageModel(),   "rank"),
        "xgb":  _run_model(close_wide, XGBoostAlphaModel(),  "xgb"),
    }

    ew_returns = run_equal_weight_benchmark(close_wide, burn_in_months=13)
    ew_returns.to_frame().to_parquet(RESULTS_DIR / "portfolio_returns_ew.parquet")
    print(f"  Equal-weight benchmark: {len(ew_returns)} periods  |  "
          f"annualised Sharpe = {sharpe_ratio(ew_returns):.2f}")

    # ── Stage 4: IC + summary metrics ────────────────────────────────────────
    print("[4/4] IC & metrics")
    metrics_rows: dict[str, dict] = {}

    for label, result in results.items():
        port_ret = result["portfolio_returns"]
        scores   = result.get("scores")

        # IC — align scores and realized returns on common dates
        ic: pd.Series | None = None
        if scores is not None:
            common = scores.index.intersection(realized.index)
            if len(common) > 0:
                ic = ic_series(scores.loc[common], realized.loc[common])
                ic.to_frame().to_parquet(RESULTS_DIR / f"ic_{label}.parquet")
                print(f"  [{label}] mean IC = {ic.mean():.4f}  |  IC IR = {ic_ir(ic):.2f}")

        metrics_rows[label] = summarize(
            port_ret,
            scores.loc[common] if (scores is not None and ic is not None) else None,
            realized.loc[common] if ic is not None else None,
        )

    # Benchmark has no scores, so no IC — those columns stay NaN
    metrics_rows["ew"] = summarize(ew_returns)

    metrics_df = pd.DataFrame(metrics_rows).T
    metrics_df.index.name = "model"
    metrics_df.to_csv(RESULTS_DIR / "metrics.csv", float_format="%.4f")

    # ── XGBoost decision ─────────────────────────────────────────────────────
    if "mean_ic" in metrics_df.columns:
        rank_ic = metrics_df.loc["rank", "mean_ic"]
        xgb_ic  = metrics_df.loc["xgb",  "mean_ic"]
        winner  = "XGBoost" if xgb_ic > rank_ic else "Rank-Average (baseline)"
        print(f"\n  Alpha model decision: {winner} wins on IC "
              f"({rank_ic:.4f} vs {xgb_ic:.4f})")

    print("\n=== Done.  Launch dashboard with: streamlit run app.py ===\n")


if __name__ == "__main__":
    main()
