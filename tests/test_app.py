"""
Smoke test for app.py — runs the real dashboard script headless against the
committed results/ and checks it renders without errors.

Charts are not rendered by Streamlit's AppTest (no browser), so this guards
the data loading, metric computation and page structure, not the visuals.
"""

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.evaluation import sharpe_ratio


@pytest.fixture(scope="module")
def app() -> AppTest:
    return AppTest.from_file("app.py", default_timeout=60).run()


def test_renders_without_exceptions(app):
    assert not app.exception


def test_no_missing_data_warning(app):
    assert not app.warning


def test_headline_sharpe_matches_results(app):
    """The Sharpe tile must show the Sharpe of the committed rank-average returns."""
    returns = pd.read_parquet("results/portfolio_returns_rank.parquet")["portfolio_return"]
    tile = next(m for m in app.metric if m.label == "Sharpe ratio")
    assert tile.value == f"{sharpe_ratio(returns):.2f}"


def test_xgboost_view_renders(app):
    app.segmented_control[0].set_value("xgb").run()
    assert not app.exception
