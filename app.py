"""
Icarus — Streamlit dashboard.

Reads only the precomputed files in results/ (written by run_pipeline.py):
no live API calls and no model training, so the app loads instantly and can't
break mid-demo. Every metric is computed on the fly with the hand-rolled
functions in src/evaluation.py.

Launch:
    streamlit run app.py
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from src.evaluation import (
    RISK_FREE_ANNUAL,
    annualized_return,
    annualized_volatility,
    drawdown_series,
    ic_ir,
    max_drawdown,
    mean_ic,
    sharpe_ratio,
    sharpe_standard_error,
    t_stat,
)

RESULTS_DIR = Path(__file__).parent / "results"
REPO_URL = "https://github.com/GurusaiBiradar/Icarus-Quant-Portfolio-Research-Pipeline"
METHODOLOGY_URL = f"{REPO_URL}/blob/main/docs/METHODOLOGY.md"

# Each portfolio keeps one label and one colour everywhere in the app.
# Blue and orange are the first two slots of a colour-blind-validated
# categorical palette; the benchmark is a neutral grey reference line.
PORTFOLIOS: dict[str, dict[str, str]] = {
    # name: tables and tooltips · legend: chart legends (fits a phone) · short: end labels
    "rank": {"name": "Rank-Average", "legend": "Rank-Average", "short": "Rank-Avg",
             "color": "#2a78d6"},
    "xgb":  {"name": "XGBoost", "legend": "XGBoost", "short": "XGBoost", "color": "#eb6834"},
    "ew":   {"name": "Equal-weight (1/N)", "legend": "Equal-weight", "short": "1/N",
             "color": "#898781"},
}
MODELS = ["rank", "xgb"]   # the two alpha models; the benchmark has no signal
MODEL_ROLE = {"rank": "retained", "xgb": "rejected"}

SURFACE       = "#fcfcfb"
INK_SECONDARY = "#52514e"
INK_MUTED     = "#898781"
SEQ_LOW, SEQ_HIGH = "#cde2fb", "#0d366b"   # one-hue blue ramp for magnitudes
Y_AXIS_WIDTH  = 56    # px reserved for y-axis labels, identical on stacked line charts


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def results_fingerprint() -> tuple:
    """Name, size and modification time of every file in results/."""
    return tuple(sorted((p.name, p.stat().st_size, p.stat().st_mtime_ns)
                        for p in RESULTS_DIR.glob("*") if p.is_file()))


@st.cache_data
def load_results(fingerprint: tuple) -> dict | None:
    """
    Load every precomputed output, or None if the pipeline hasn't run.

    *fingerprint* (from results_fingerprint()) is only there to key the
    cache: Streamlit caches on the function's arguments and code, not on the
    files it reads, so without it a long-running server keeps serving stale
    results after they are regenerated or pulled.
    """
    if not (RESULTS_DIR / "portfolio_returns_rank.parquet").exists():
        return None

    def returns(code: str) -> pd.Series:
        path = RESULTS_DIR / f"portfolio_returns_{code}.parquet"
        return pd.read_parquet(path)["portfolio_return"]

    return {
        "returns":  {code: returns(code) for code in PORTFOLIOS},
        "weights":  {m: pd.read_parquet(RESULTS_DIR / f"backtest_weights_{m}.parquet")
                     for m in MODELS},
        "ic":       {m: pd.read_parquet(RESULTS_DIR / f"ic_{m}.parquet")["ic"] for m in MODELS},
        "universe": pd.read_csv(RESULTS_DIR / "universe.csv"),
    }


def portfolio_stats(returns: pd.Series, benchmark: pd.Series) -> dict[str, float]:
    """Headline statistics for one portfolio, plus its record against 1/N."""
    active = returns - benchmark
    return {
        "sharpe":    sharpe_ratio(returns),
        "sharpe_se": sharpe_standard_error(returns),
        "cagr":      annualized_return(returns),
        "vol":       annualized_volatility(returns),
        "mdd":       max_drawdown(returns),
        "best":      returns.max(),
        "worst":     returns.min(),
        "positive":  (returns > 0).mean(),
        "excess":    active.mean() * 12,
        "excess_t":  t_stat(active),
        "beat":      int((active > 0).sum()),
    }


def on_rebalance_dates(values: pd.Series, dates: pd.DatetimeIndex, start: float) -> pd.Series:
    """
    Re-date a per-period series to the END of each period.

    Returns are stored against the rebalance date that opens each period
    (dates[:-1]); wealth and drawdown are observed when the period closes
    (dates[1:]). Prepends *start* at the first rebalance date.
    """
    return pd.concat([
        pd.Series([start], index=dates[:1]),
        pd.Series(values.to_numpy(), index=dates[1:]),
    ])


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

def pct(x: float, digits: int = 1, signed: bool = False) -> str:
    return f"{x:+.{digits}%}" if signed else f"{x:.{digits}%}"


def dollars(x: float) -> str:
    return f"${x:.2f}"


def significance(t: float) -> str:
    return "significant" if abs(t) >= 2 else "not significant"


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def _month_axis() -> alt.Axis:
    """Monthly ordinal axis labelled only at January and July."""
    return alt.Axis(
        title=None, labelAngle=0, ticks=False,
        labelExpr="month(datum.value) % 6 == 0 ? timeFormat(datum.value, '%b %Y') : ''",
    )


def line_chart(
    df: pd.DataFrame,
    y_title: str,
    y_format: str,
    height: int,
    end_label: Callable[[float], str] | None = None,
    gutter_text: str | None = None,
) -> alt.LayerChart:
    """
    One line per portfolio with a hover crosshair that reads out every series.

    df:          index = date, columns = portfolio codes (keys of PORTFOLIOS).
    y_format:    d3 format string for the axis and tooltip, e.g. "$.2f".
    end_label:   if given, formats each line's final value into a direct label
                 at the right-hand end, so identity never relies on colour alone.
    gutter_text: invisible text drawn where end labels would go. Vega shrinks
                 the plot to fit overflowing labels, so a chart stacked under
                 one with end labels passes its longest label here to get the
                 exact same plot width, keeping the two time axes aligned.
    """
    codes = list(df.columns)
    long = df.rename_axis("date").reset_index().melt("date", var_name="code", value_name="value")
    long["portfolio"] = long["code"].map(lambda c: PORTFOLIOS[c]["legend"])

    color = alt.Color(
        "portfolio:N",
        scale=alt.Scale(domain=[PORTFOLIOS[c]["legend"] for c in codes],
                        range=[PORTFOLIOS[c]["color"] for c in codes]),
        legend=alt.Legend(title=None, orient="top", direction="horizontal", labelFontSize=12,
                          symbolSize=60, columnPadding=10, offset=6),
    )
    x = alt.X("date:T", title=None, axis=alt.Axis(format="%b %Y", tickCount=8))
    y = alt.Y("value:Q", title=y_title, axis=alt.Axis(format=y_format, minExtent=Y_AXIS_WIDTH),
              scale=alt.Scale(zero=False))

    hover = alt.selection_point(fields=["date"], nearest=True, on="pointerover",
                                empty=False, clear="pointerout")
    lines = alt.Chart(long).mark_line(strokeWidth=2).encode(x=x, y=y, color=color)
    dots = (
        alt.Chart(long)
        .mark_point(filled=True, size=70, stroke=SURFACE, strokeWidth=2)
        .encode(x=x, y=y, color=color,
                opacity=alt.condition(hover, alt.value(1), alt.value(0)))
    )
    crosshair = (
        alt.Chart(df.rename_axis("date").reset_index())
        .mark_rule(color=INK_MUTED, strokeWidth=1)
        .encode(
            x="date:T",
            opacity=alt.condition(hover, alt.value(0.8), alt.value(0)),
            tooltip=[alt.Tooltip("date:T", title="Date", format="%d %b %Y")] + [
                alt.Tooltip(f"{c}:Q", title=PORTFOLIOS[c]["name"], format=y_format)
                for c in codes
            ],
        )
        .add_params(hover)
    )
    layers = [lines, dots, crosshair]

    last = long[long["date"] == long["date"].max()].copy()
    if end_label is not None:
        last["label"] = [end_label_text(c, end_label(v))
                         for c, v in zip(last["code"], last["value"])]
        opacity = 1.0
    else:
        last["label"] = gutter_text or ""
        opacity = 0.0
    layers.append(
        alt.Chart(last).mark_text(align="left", dx=8, fontSize=12, color=INK_SECONDARY,
                                  opacity=opacity)
        .encode(x="date:T", y="value:Q", text="label:N")
    )

    return alt.layer(*layers).properties(height=height)


def end_label_text(code: str, value: str) -> str:
    """Direct label at the end of a line, e.g. 'Rank-Avg  $1.95'."""
    return f"{PORTFOLIOS[code]['short']}  {value}"


def monthly_bars(series: pd.Series, color: str, y_title: str, y_format: str) -> alt.LayerChart:
    """
    One bar per month, rounded at the data end, on a zero baseline. Positive
    and negative bars are separate layers so each rounds the end away from
    zero. (The mean is stated in the text above the chart: at ≈ 0 a mean line
    would sit on top of the baseline.)
    """
    df = series.rename("value").rename_axis("date").reset_index()
    x = alt.X("yearmonth(date):O", axis=_month_axis(), scale=alt.Scale(paddingInner=0.2))
    y = alt.Y("value:Q", title=y_title, axis=alt.Axis(format=y_format))
    tooltip = [alt.Tooltip("yearmonth(date):T", title="Month", format="%b %Y"),
               alt.Tooltip("value:Q", title=y_title, format=y_format)]
    base = alt.Chart(df).encode(x=x, y=y, tooltip=tooltip)
    up = base.transform_filter("datum.value >= 0").mark_bar(
        color=color, cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
    down = base.transform_filter("datum.value < 0").mark_bar(
        color=color, cornerRadiusBottomLeft=3, cornerRadiusBottomRight=3)
    zero = alt.Chart(pd.DataFrame({"y": [0.0]})).mark_rule(color="#c3c2b7").encode(y="y:Q")
    return alt.layer(up, down, zero).properties(height=280)


def display_name(name: str) -> str:
    """Company name without legal suffixes: 'Fox Corporation (Class A)' → 'Fox Corporation'."""
    return re.sub(r"\s*\(.*?\)|,?\s+Inc\.?$", "", name).strip()


STOCK_TOOLTIP = [alt.Tooltip("company:N", title="Company"),
                 alt.Tooltip("ticker:N", title="Ticker"),
                 alt.Tooltip("sector:N", title="Sector")]


def holdings_bar(weights: pd.Series, info: pd.DataFrame, color: str) -> alt.LayerChart:
    """Horizontal bars of the current portfolio, largest position first, by company name."""
    df = weights[weights > 1e-4].sort_values(ascending=False).rename("weight")
    df = df.rename_axis("ticker").reset_index().join(info, on="ticker")
    y = alt.Y("company:N", sort="-x", title=None,
              axis=alt.Axis(labelOverlap=False, labelFlush=False, ticks=False, labelLimit=180))
    x = alt.X("weight:Q", title="Portfolio weight", axis=alt.Axis(format=".0%"),
              scale=alt.Scale(domain=[0, 0.12]))
    bars = alt.Chart(df).mark_bar(color=color, cornerRadiusEnd=3, height=16).encode(
        x=x, y=y,
        tooltip=STOCK_TOOLTIP + [alt.Tooltip("weight:Q", title="Weight", format=".1%")])
    labels = alt.Chart(df).mark_text(align="left", dx=4, color=INK_SECONDARY, fontSize=12).encode(
        x=x, y=y, text=alt.Text("weight:Q", format=".1%"))
    return alt.layer(bars, labels).properties(height=28 * len(df))


def weights_heatmap(weights: pd.DataFrame, info: pd.DataFrame, top_n: int) -> alt.Chart:
    """The *top_n* most-held stocks × month; darker = larger weight, blank = not held."""
    order = weights.mean().sort_values(ascending=False).index[:top_n].tolist()
    held = weights[order]
    df = held.rename_axis("date").reset_index().melt("date", var_name="ticker", value_name="weight")
    df = df[df["weight"] > 0.0005].join(info, on="ticker")
    return (
        alt.Chart(df)
        .mark_rect(stroke=SURFACE, strokeWidth=1)
        .encode(
            x=alt.X("yearmonth(date):O", axis=_month_axis()),
            # labelFlush off: Streamlit's chart theme pushes the end labels inward
            y=alt.Y("ticker:N", sort=order, title=None,
                    axis=alt.Axis(labelOverlap=False, labelFlush=False, ticks=False)),
            color=alt.Color("weight:Q", title="Weight",
                            scale=alt.Scale(domain=[0, 0.10], range=[SEQ_LOW, SEQ_HIGH]),
                            legend=alt.Legend(format=".0%", orient="top", gradientLength=180)),
            tooltip=STOCK_TOOLTIP + [
                alt.Tooltip("yearmonth(date):T", title="Month", format="%b %Y"),
                alt.Tooltip("weight:Q", title="Weight", format=".1%")],
        )
        .properties(height=22 * len(order))
    )


def sector_bar(stocks: pd.DataFrame) -> alt.LayerChart:
    """Number of universe stocks per sector, largest first."""
    df = stocks["sector"].value_counts().rename_axis("sector").reset_index(name="stocks")
    y = alt.Y("sector:N", sort="-x", title=None,
              axis=alt.Axis(labelOverlap=False, labelFlush=False, ticks=False, labelLimit=200))
    x = alt.X("stocks:Q", title="Stocks", axis=alt.Axis(tickMinStep=1),
              scale=alt.Scale(domain=[0, int(df["stocks"].max()) + 2]))
    bars = alt.Chart(df).mark_bar(color=PORTFOLIOS["rank"]["color"], cornerRadiusEnd=3,
                                  height=16).encode(
        x=x, y=y, tooltip=[alt.Tooltip("sector:N", title="Sector"),
                           alt.Tooltip("stocks:Q", title="Stocks")])
    labels = alt.Chart(df).mark_text(align="left", dx=4, color=INK_SECONDARY, fontSize=12).encode(
        x=x, y=y, text="stocks:Q")
    return alt.layer(bars, labels).properties(height=28 * len(df))


# Top-to-bottom so the diagram stays legible at phone width.
PIPELINE_DOT = """
digraph {
  rankdir=TB; bgcolor="transparent"; nodesep=0.3; ranksep=0.28;
  node [shape=box, style="rounded,filled", fillcolor="#f3f2ef", color="#c3c2b7",
        fontname="Helvetica", fontsize=11, fontcolor="#0b0b0b", margin="0.15,0.07", width=1.9];
  edge [color="#898781", arrowsize=0.6];
  U [label="Universe\\n50 S&P 500 stocks"];
  D [label="Clean prices\\n5 years, daily"];
  subgraph cluster_loop {
    label=""; color="#c3c2b7"; style="rounded,dashed"; margin=12;
    F [label="Signals\\nmomentum · reversal"];
    A [label="Alpha model\\nrank-average or XGBoost"];
    R [label="Risk model\\nLedoit-Wolf"];
    O [label="Optimizer\\nmean-variance, ≤ 10% each"];
    { rank=same; A; R; }
  }
  E [label="Evaluation\\nSharpe · drawdown · IC"];
  U -> D -> F -> A -> O; D -> R -> O; O -> E;
}
"""


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

st.set_page_config(page_title="Icarus · Quant Research Pipeline", page_icon="📈", layout="wide")

data = load_results(results_fingerprint())
if data is None:
    st.warning("No precomputed results found in `results/`. "
               "Run `python run_pipeline.py` first, then reload this page.")
    st.stop()

returns   = data["returns"]
dates     = data["weights"]["rank"].index          # every rebalance date
n_periods = len(returns["rank"])
n_stocks  = int(data["universe"]["selected"].sum())
stats     = {code: portfolio_stats(returns[code], returns["ew"]) for code in PORTFOLIOS}
growth    = pd.DataFrame({c: on_rebalance_dates((1 + returns[c]).cumprod(), dates, 1.0)
                          for c in PORTFOLIOS})
drawdown  = pd.DataFrame({c: on_rebalance_dates(drawdown_series(returns[c]), dates, 0.0)
                          for c in PORTFOLIOS})

# Ticker → readable company name and sector (the scrape fallback has neither)
universe  = data["universe"]
info      = pd.DataFrame({
    "company": [display_name(n) if isinstance(n, str) else t
                for t, n in zip(universe["ticker"], universe["name"])],
    "sector":  universe["sector"].fillna("Unknown").to_numpy(),
}, index=universe["ticker"])
chosen    = universe[universe["selected"]]
n_sectors = chosen["sector"].nunique()

# ── Header ──────────────────────────────────────────────────────────────────
head, link = st.columns([5, 1], vertical_alignment="bottom")
with head:
    st.title("Icarus")
    st.markdown("##### An end-to-end quantitative equity research pipeline — "
                "from raw prices to an optimized, walk-forward-tested portfolio.")
with link:
    st.link_button("View the code on GitHub", REPO_URL, icon=":material/code:", width="stretch")

st.caption(
    f"**{n_stocks} S&P 500 stocks across {n_sectors} sectors** · "
    f"12-1 month momentum + 1-month reversal factors · "
    f"Ledoit-Wolf risk model · mean-variance optimizer · "
    f"**{n_periods} monthly out-of-sample rebalances** "
    f"({dates[0]:%b %Y} – {dates[-1]:%b %Y})"
)

# ── Headline ────────────────────────────────────────────────────────────────
s, b = stats["rank"], stats["ew"]
wealth = growth.iloc[-1]
with st.container(border=True):
    # "\$" — Streamlit markdown renders text between two bare dollar signs as LaTeX
    st.markdown(
        f"**\\$1 invested in the Rank-Average factor strategy grew to \\${wealth['rank']:.2f}, "
        f"versus \\${wealth['ew']:.2f} for an equal-weight portfolio of the same stocks** — "
        f"a Sharpe ratio of {s['sharpe']:.2f} vs {b['sharpe']:.2f}, with a "
        f"{'shallower' if s['mdd'] > b['mdd'] else 'deeper'} worst drawdown."
    )
    st.markdown(
        f"**Honest caveat:** the edge over 1/N is **{significance(s['excess_t'])}** — "
        f"the strategy beat it in {s['beat']} of {n_periods} months (t = {s['excess_t']:.2f}; "
        f"about 2 is the usual bar). An XGBoost challenger was tested and rejected. "
        f"Treat this as a well-built research process, not a proven money-maker."
    )

tile1, tile2, tile3, tile4 = st.columns(4)
tile1.metric(
    "Sharpe ratio", f"{s['sharpe']:.2f}", f"{s['sharpe'] - b['sharpe']:+.2f} vs 1/N", border=True,
    help=f"Annualized return per unit of risk, over a {RISK_FREE_ANNUAL:.0%} risk-free rate. "
         f"Standard error ±{s['sharpe_se']:.2f} from {n_periods} monthly returns.",
)
tile2.metric(
    "Annual return", pct(s["cagr"]), f"{(s['cagr'] - b['cagr']) * 100:+.1f} pp vs 1/N",
    border=True, help="Compound annual growth rate over the out-of-sample period.",
)
dd_gap = (s["mdd"] - b["mdd"]) * 100    # > 0: strategy's worst loss was smaller
tile3.metric(
    "Worst drawdown", pct(s["mdd"]),
    f"{dd_gap:.1f} pp shallower than 1/N" if dd_gap >= 0 else f"{dd_gap:.1f} pp deeper than 1/N",
    border=True, help="Largest peak-to-trough loss. Closer to zero is better.",
)
tile4.metric(
    "Excess return vs 1/N", f"{pct(s['excess'], signed=True)} / yr",
    f"t = {s['excess_t']:.2f} · {significance(s['excess_t'])}",
    delta_color="off", delta_arrow="off", border=True,
    help="Average monthly return above the equal-weight benchmark, annualized. "
         "The t-statistic tests whether it is distinguishable from zero.",
)

# ── Performance charts ──────────────────────────────────────────────────────
st.subheader("Growth of $1")
longest_label = max((end_label_text(c, dollars(v)) for c, v in growth.iloc[-1].items()), key=len)
st.altair_chart(line_chart(growth, "Portfolio value", "$.2f", 360, end_label=dollars),
                width="stretch")
st.markdown("**Drawdown** — how far each portfolio sat below its previous peak")
st.altair_chart(line_chart(drawdown, "Below peak", ".0%", 180, gutter_text=longest_label),
                width="stretch")

with st.expander("Full scorecard — all three portfolios"):
    rows = {
        "Sharpe ratio (± std. error)": lambda x: f"{x['sharpe']:.2f} ± {x['sharpe_se']:.2f}",
        "Annual return (CAGR)":        lambda x: pct(x["cagr"]),
        "Annual volatility":           lambda x: pct(x["vol"]),
        "Worst drawdown":              lambda x: pct(x["mdd"]),
        "Best / worst month":          lambda x: f"{pct(x['best'])} / {pct(x['worst'])}",
        "Months with a gain":          lambda x: pct(x["positive"], 0),
        "Excess return vs 1/N (ann.)": lambda x: pct(x["excess"], signed=True),
        "Months beating 1/N":          lambda x: f"{x['beat']} of {n_periods}",
    }
    scorecard = pd.DataFrame({
        PORTFOLIOS[c]["name"]: {label: fmt(stats[c]) for label, fmt in rows.items()}
        for c in PORTFOLIOS
    })
    scorecard.loc[["Excess return vs 1/N (ann.)", "Months beating 1/N"], PORTFOLIOS["ew"]["name"]] = "—"
    st.dataframe(scorecard, width="stretch")
    st.caption(f"Monthly returns, {RISK_FREE_ANNUAL:.0%} constant risk-free rate, "
               "Sharpe annualized ×√12. No transaction costs.")

with st.expander("Monthly returns — table view"):
    table = pd.DataFrame({PORTFOLIOS[c]["name"]: returns[c] for c in PORTFOLIOS})
    table.index = [f"{d:%b %Y}" for d in table.index]
    st.dataframe(
        table, width="stretch",
        column_config={name: st.column_config.NumberColumn(format="percent")
                       for name in table.columns},
    )

# ── Model deep dive ─────────────────────────────────────────────────────────
st.divider()
st.subheader("Inside the models")
model = st.segmented_control(
    "Model", MODELS, default="rank", required=True, label_visibility="collapsed",
    format_func=lambda m: f"{PORTFOLIOS[m]['name']} · {MODEL_ROLE[m]}",
)
name, color = PORTFOLIOS[model]["name"], PORTFOLIOS[model]["color"]
m_stats, weights, ic = stats[model], data["weights"][model], data["ic"][model]

tab_excess, tab_ic, tab_hold = st.tabs(["Monthly excess return", "Signal quality (IC)", "Holdings"])

with tab_excess:
    active = returns[model] - returns["ew"]
    avg    = active.mean()
    st.markdown(
        f"Each bar is one month's return of **{name}** minus the equal-weight portfolio. "
        f"It beat 1/N in **{m_stats['beat']} of {n_periods}** months and on average "
        f"**{'beat' if avg >= 0 else 'trailed'} it by {pct(abs(avg), 2)} a month** "
        f"(t = {m_stats['excess_t']:.2f}, {significance(m_stats['excess_t'])})."
    )
    st.altair_chart(
        monthly_bars(active, color, "Excess return", ".1%"),
        width="stretch",
    )

with tab_ic:
    st.markdown(
        "The **information coefficient (IC)** asks: *did the model rank the stocks in the right "
        "order?* Each month it is the rank correlation between the model's scores and the "
        "returns that followed, across all stocks. 0 means no skill; a real equity signal "
        "typically averages 0.02–0.05."
    )
    chart_col, table_col = st.columns([2, 1])
    with chart_col:
        st.altair_chart(monthly_bars(ic, color, "IC", ".2f"), width="stretch")
    with table_col:
        ic_table = pd.DataFrame({
            PORTFOLIOS[m]["name"]: {
                "Mean IC": f"{mean_ic(data['ic'][m]):+.3f}",
                "t-statistic": f"{t_stat(data['ic'][m]):.2f}",
                "IC IR (ann.)": f"{ic_ir(data['ic'][m]):.2f}",
                "Months IC > 0": pct((data["ic"][m] > 0).mean(), 0),
            }
            for m in MODELS
        })
        st.dataframe(ic_table, width="stretch")
        xgb_ics = data["ic"]["xgb"]
        rank_ic, xgb_ic = mean_ic(data["ic"]["rank"]), mean_ic(xgb_ics)
        half = len(xgb_ics) // 2
        early, late = xgb_ics.iloc[:half].mean(), xgb_ics.iloc[half:].mean()
        comparison = (f"Mean IC {xgb_ic:+.3f} vs {rank_ic:+.3f}, Sharpe "
                      f"{stats['xgb']['sharpe']:.2f} vs {stats['rank']['sharpe']:.2f}.")
        if xgb_ic <= rank_ic:
            verdict = (
                "**XGBoost rejected.** The rule, set before the results: keep it only if it "
                f"beats the simple baseline out of sample. It didn't. {comparison} "
                f"More training data didn't rescue it: its IC went from {early:+.3f} in the "
                f"first half to {late:+.3f} in the second. Two signals and {n_stocks} stocks "
                "leave too little to learn before overfitting."
            )
        else:
            verdict = f"**XGBoost retained.** It beat the simple baseline out of sample. {comparison}"
        st.info(verdict, icon=":material/science:")

with tab_hold:
    held      = (weights > 1e-4).sum(axis=1)
    at_cap    = (weights > 0.0999).sum(axis=1)
    turnover  = (weights.diff().abs().sum(axis=1) / 2).iloc[1:]
    h1, h2, h3 = st.columns(3)
    h1.metric("Stocks held (avg.)", f"{held.mean():.1f}", border=True,
              help="Positions above 0.01% weight, averaged over all rebalances.")
    h2.metric("At the 10% cap (avg.)", f"{at_cap.mean():.1f}", border=True,
              help="The optimizer may not put more than 10% in any one stock.")
    h3.metric("Monthly turnover (avg.)", pct(turnover.mean(), 0), border=True,
              help="Share of the portfolio traded each month (one-way). Transaction costs "
                   "are not modelled, so a real implementation would earn less.")

    now_col, grid_col = st.columns([1, 2])
    with now_col:
        st.markdown(f"**Current portfolio** (set {dates[-1]:%d %b %Y})")
        st.altair_chart(holdings_bar(weights.iloc[-1], info, color), width="stretch")
    with grid_col:
        st.markdown("**Weights over time** — the 25 most-held stocks; darker = larger "
                    "position, blank = not held")
        st.altair_chart(weights_heatmap(weights, info, top_n=25), width="stretch")

# ── Data & method ───────────────────────────────────────────────────────────
st.divider()
st.subheader("The data and the method")
tab_how, tab_universe = st.tabs(["How it works", "Stock universe"])

with tab_how:
    diagram, text = st.columns([2, 3], gap="large")
    with diagram:
        st.graphviz_chart(PIPELINE_DOT, width="content")
        st.caption("Everything inside the dashed box is re-run every month, "
                   "using only data available on that date.")
        st.link_button("Full methodology: formulas, look-ahead audit, results",
                       METHODOLOGY_URL, icon=":material/menu_book:")
    with text:
        st.markdown(
            "**Key design choices**\n"
            "- **Reversal, not P/E.** yfinance only has *today's* P/E; using it historically "
            "would leak the future into the past.\n"
            "- **Ledoit-Wolf shrinkage.** Optimizers amplify covariance errors; shrinkage "
            "picks the optimal pull towards a stable target and guarantees a valid matrix.\n"
            "- **Alpha = IC × volatility × z-score** (Grinold & Kahn) puts every model's "
            "scores on one expected-return scale before optimizing.\n"
            "- **XGBoost had to earn its place** by beating the simple baseline out of sample. "
            "It didn't."
        )
        st.markdown(
            "**No look-ahead bias**\n"
            "- Signals use calendar-exact lookbacks (`DateOffset` + `asof`), never "
            "row shifts that drift over missing days.\n"
            "- Models train only on months whose outcome was known at each rebalance, "
            "in date order, never shuffled.\n"
            "- The risk model at each date sees only returns up to that date.\n"
            "- **Audit test:** scramble every price after a cutoff date and rerun; no earlier "
            "decision may change. It catches a deliberately injected leak."
        )
        rank_turnover = (data["weights"]["rank"].diff().abs().sum(axis=1) / 2).iloc[1:].mean()
        st.markdown(
            "**Known limitations**\n"
            "- **Survivorship bias:** today's S&P 500 members, applied to past prices.\n"
            f"- **Short sample:** {n_periods} months, so every metric is noisy "
            f"(Sharpe ±{s['sharpe_se']:.2f}).\n"
            f"- **No trading costs:** turnover averages {pct(rank_turnover, 0)} a month; at "
            f"10 bp a trade that is ≈ {pct(rank_turnover * 2 * 0.001 * 12)} a year.\n"
            f"- **Constant risk-free rate** of {RISK_FREE_ANNUAL:.0%} a year."
        )

with tab_universe:
    passed = universe[universe["pass_all"]]
    u1, u2, u3 = st.columns(3)
    u1.metric("Candidates", len(universe), border=True,
              help="Randomly drawn from the current S&P 500 list on Wikipedia.")
    u2.metric("Passed filters", len(passed), border=True,
              help="Average price ≥ \\$5, average daily dollar volume ≥ \\$5M, and at least "
                   "756 trading days (~3 years) of history.")
    u3.metric("In the universe", len(chosen), border=True,
              help="Randomly sampled from the stocks that passed (seed 42, reproducible).")
    failed = universe.loc[~universe["pass_all"], "ticker"].tolist()
    if failed:
        st.caption(f"Filtered out for too little price history: {', '.join(failed)}.")

    sectors_col, table_col = st.columns([2, 3], gap="large")
    with sectors_col:
        st.markdown(f"**{n_stocks} stocks across {n_sectors} sectors**")
        st.altair_chart(sector_bar(chosen), width="stretch")
    with table_col:
        st.markdown("**The stocks**")
        st.dataframe(
            chosen.join(info["company"], on="ticker")[
                ["company", "ticker", "sector", "avg_price", "avg_dollar_volume"]],
            hide_index=True, width="stretch", height=320,
            column_config={
                "company": st.column_config.TextColumn("Company"),
                "ticker": st.column_config.TextColumn("Ticker", width="small"),
                "sector": st.column_config.TextColumn("Sector"),
                "avg_price": st.column_config.NumberColumn("Avg. price", format="dollar"),
                "avg_dollar_volume": st.column_config.NumberColumn(
                    "Avg. daily $ volume", format="compact"),
            },
        )

st.divider()
st.caption(
    f"Built by Gurusai Biradar · [Source code]({REPO_URL}) · All figures are precomputed by "
    "`run_pipeline.py`; this page makes no live data calls."
)
