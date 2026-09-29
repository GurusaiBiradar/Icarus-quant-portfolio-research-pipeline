"""
Universe construction.

Scrapes the S&P 500 list from Wikipedia, downloads price history via
yfinance, and applies three liquidity/history filters to produce a clean
investment universe.

Known limitation: uses *current* S&P 500 membership applied to historical
prices, not true point-in-time membership → survivorship bias. Document in README.
"""

from __future__ import annotations

import random
import urllib.request
import warnings
from dataclasses import dataclass
from io import StringIO

import pandas as pd
import yfinance as yf

_SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
# Wikipedia returns 403 Forbidden to requests without a User-Agent header.
_USER_AGENT = "Mozilla/5.0 (Icarus quant research pipeline)"

# Fallback used when Wikipedia is unreachable.
_FALLBACK_TICKERS: list[str] = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "BRK-B", "LLY", "JPM",
    "V", "XOM", "UNH", "MA", "JNJ", "PG", "HD", "MRK", "AVGO", "CVX", "PEP",
    "ABBV", "KO", "COST", "ADBE", "WMT", "MCD", "CRM", "BAC", "TMO", "ACN",
]


@dataclass
class UniverseConfig:
    min_avg_dollar_volume: float = 5_000_000   # $5M/day ADV
    min_price: float = 5.0                     # $5 minimum average close
    min_history_days: int = 756                # ~3 years of trading days
    lookback_window: int = 1260                # ~5 years downloaded, filters on 3


def get_sp500_constituents() -> pd.DataFrame:
    """
    Scrape the current S&P 500 list from Wikipedia: ticker, company name, sector.

    Returned sorted by ticker, so seeded sampling downstream is reproducible
    regardless of the row order on the Wikipedia page. On failure it falls back
    to a hardcoded list (name and sector unknown) and warns loudly: those are
    30 hand-picked mega-caps, a far more biased universe than a random sample.
    """
    try:
        req = urllib.request.Request(_SP500_URL, headers={"User-Agent": _USER_AGENT})
        with urllib.request.urlopen(req, timeout=30) as resp:
            html = resp.read().decode("utf-8")
        table = pd.read_html(StringIO(html))[0]
        table = table.rename(columns={"Symbol": "ticker", "Security": "name",
                                      "GICS Sector": "sector"})[["ticker", "name", "sector"]]
        # yfinance uses hyphens; Wikipedia uses dots (e.g. BRK.B → BRK-B)
        table["ticker"] = table["ticker"].str.replace(".", "-", regex=False)
    except Exception as exc:
        warnings.warn(
            f"S&P 500 scrape failed ({exc!r}); falling back to "
            f"{len(_FALLBACK_TICKERS)} hardcoded mega-caps. Results will be biased.",
            stacklevel=2,
        )
        table = pd.DataFrame({"ticker": _FALLBACK_TICKERS, "name": pd.NA, "sector": pd.NA})
    return table.sort_values("ticker").reset_index(drop=True)


def get_sp500_tickers() -> list[str]:
    """Current S&P 500 tickers, sorted. See get_sp500_constituents()."""
    return get_sp500_constituents()["ticker"].tolist()


def fetch_price_history(tickers: list[str], period: str = "5y") -> pd.DataFrame:
    """
    Download OHLCV data for all tickers via yfinance.

    Returns a long-format DataFrame with columns:
        date, ticker, close, volume
    Only rows where both close and volume are present are kept.
    """
    raw = yf.download(
        tickers,
        period=period,
        auto_adjust=True,
        progress=False,
        threads=True,
    )

    # yfinance returns a MultiIndex (field, ticker) when len(tickers) > 1.
    # .copy() defragments the frame yfinance builds column-by-column.
    close = raw["Close"].copy()
    volume = raw["Volume"].copy()

    # Melt each wide panel to long format then merge
    close_long = close.reset_index().melt(id_vars="Date", var_name="ticker", value_name="close")
    volume_long = volume.reset_index().melt(id_vars="Date", var_name="ticker", value_name="volume")

    price_long = close_long.merge(volume_long, on=["Date", "ticker"])
    price_long = price_long.rename(columns={"Date": "date"})
    price_long = price_long.dropna(subset=["close", "volume"])
    price_long["date"] = pd.to_datetime(price_long["date"])

    return price_long.reset_index(drop=True)


def apply_universe_filters(
    price_long: pd.DataFrame,
    config: UniverseConfig,
) -> tuple[list[str], pd.DataFrame]:
    """
    Apply three filters to the long-format price DataFrame.

    Filters:
        1. Minimum average closing price ≥ config.min_price
        2. Minimum average dollar volume ≥ config.min_avg_dollar_volume
        3. Minimum trading history ≥ config.min_history_days

    Returns:
        passing_tickers: list of tickers that pass all three filters
        filter_report: DataFrame summarising each ticker's stats and pass/fail
    """
    df = price_long.copy()
    df["dollar_volume"] = df["close"] * df["volume"]

    stats = (
        df.groupby("ticker")
        .agg(
            avg_price=("close", "mean"),
            avg_dollar_volume=("dollar_volume", "mean"),
            n_days=("date", "count"),
        )
        .reset_index()
    )

    stats["pass_price"] = stats["avg_price"] >= config.min_price
    stats["pass_adv"] = stats["avg_dollar_volume"] >= config.min_avg_dollar_volume
    stats["pass_history"] = stats["n_days"] >= config.min_history_days
    stats["pass_all"] = stats["pass_price"] & stats["pass_adv"] & stats["pass_history"]

    passing_tickers = stats.loc[stats["pass_all"], "ticker"].tolist()
    return passing_tickers, stats


def build_universe(
    n_sample: int = 50,
    config: UniverseConfig | None = None,
    period: str = "5y",
    seed: int = 42,
) -> tuple[list[str], pd.DataFrame, pd.DataFrame]:
    """
    End-to-end orchestration: scrape → download → filter → sample.

    Returns:
        universe_tickers: final sampled list of passing tickers
        price_long: long-format price/volume DataFrame for universe tickers
        filter_report: per-candidate company name, sector and filter stats
    """
    if config is None:
        config = UniverseConfig()

    constituents = get_sp500_constituents()
    all_tickers = constituents["ticker"].tolist()

    # Sample a larger pool to account for filter drop-off
    random.seed(seed)
    pool = random.sample(all_tickers, min(len(all_tickers), n_sample * 3))

    price_long = fetch_price_history(pool, period=period)
    passing_tickers, filter_report = apply_universe_filters(price_long, config)
    filter_report = constituents.merge(filter_report, on="ticker", how="inner")

    # Sample down to n_sample from passing tickers
    random.seed(seed)
    universe_tickers = random.sample(passing_tickers, min(len(passing_tickers), n_sample))

    # Keep only universe tickers in price_long
    price_long = price_long[price_long["ticker"].isin(universe_tickers)].reset_index(drop=True)

    return universe_tickers, price_long, filter_report
