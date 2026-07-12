"""
Plotly figure builders. Every chart in the app is built here, not inline in
app.py -- keeps app.py focused on layout/state and makes each chart
independently testable with synthetic data (no Streamlit runtime needed).
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from src import config

_LAYOUT_DEFAULTS = dict(
    template=config.PLOTLY_TEMPLATE,
    paper_bgcolor=config.COLOR_BG_SECONDARY,
    plot_bgcolor=config.COLOR_BG_SECONDARY,
    font=dict(family=config.FONT_FAMILY, color=config.COLOR_TEXT, size=12),
    margin=dict(l=10, r=10, t=40, b=10),
    legend=dict(bgcolor="rgba(0,0,0,0)"),
)


def price_chart(history: pd.DataFrame, ticker: str) -> go.Figure:
    """Candlestick price chart for one ticker. Expects yfinance-style
    columns: Date/Datetime, Open, High, Low, Close, Volume."""
    date_col = "Date" if "Date" in history.columns else history.columns[0]

    fig = go.Figure(
        data=[
            go.Candlestick(
                x=history[date_col],
                open=history["Open"],
                high=history["High"],
                low=history["Low"],
                close=history["Close"],
                increasing_line_color=config.COLOR_GAIN,
                decreasing_line_color=config.COLOR_LOSS,
                name=ticker,
            )
        ]
    )
    fig.update_layout(
        **_LAYOUT_DEFAULTS,
        title=dict(text=f"{ticker}", font=dict(size=14)),
        xaxis_rangeslider_visible=False,
        height=360,
    )
    return fig


def allocation_donut(allocation: pd.DataFrame, label_col: str, title: str) -> go.Figure:
    """Donut chart for sector or asset-class allocation. Expects columns
    [label_col, market_value, weight_pct] as returned by
    portfolio.compute_allocation()."""
    fig = go.Figure(
        data=[
            go.Pie(
                labels=allocation[label_col],
                values=allocation["market_value"],
                hole=0.55,
                textinfo="label+percent",
                marker=dict(line=dict(color=config.COLOR_BG_SECONDARY, width=2)),
            )
        ]
    )
    fig.update_layout(
        **_LAYOUT_DEFAULTS,
        title=dict(text=title, font=dict(size=14)),
        showlegend=False,
        height=320,
    )
    return fig


def pnl_bar(positions: pd.DataFrame) -> go.Figure:
    """Per-position unrealized P&L, colour-coded gain/loss, sorted so the
    biggest winners and losers anchor the two ends of the chart."""
    ordered = positions.sort_values("unrealized_pnl")
    colors = [config.COLOR_GAIN if v >= 0 else config.COLOR_LOSS for v in ordered["unrealized_pnl"]]

    fig = go.Figure(
        data=[
            go.Bar(
                x=ordered["unrealized_pnl"],
                y=ordered["ticker"],
                orientation="h",
                marker_color=colors,
            )
        ]
    )
    fig.update_layout(
        **_LAYOUT_DEFAULTS,
        title=dict(text="Unrealized P&L by Position", font=dict(size=14)),
        height=max(240, 28 * len(ordered)),
    )
    return fig


def cumulative_return_overlay(comparison: pd.DataFrame, benchmark_label: str) -> go.Figure:
    """Portfolio vs. benchmark cumulative return, from the DataFrame
    analytics.performance.benchmark_comparison() returns. Benchmark is
    drawn dotted/muted so the portfolio line (solid accent colour) is
    always the visual foreground."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=comparison.index,
            y=comparison["portfolio_cum_return"] * 100,
            mode="lines",
            name="Portfolio",
            line=dict(color=config.COLOR_ACCENT, width=2.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=comparison.index,
            y=comparison["benchmark_cum_return"] * 100,
            mode="lines",
            name=benchmark_label,
            line=dict(color=config.COLOR_TEXT_MUTED, width=1.75, dash="dot"),
        )
    )
    fig.update_layout(
        **_LAYOUT_DEFAULTS,
        title=dict(text="Cumulative Return vs Benchmark", font=dict(size=14)),
        yaxis_title="Cumulative return (%)",
        height=360,
        hovermode="x unified",
    )
    return fig


def rolling_metric_chart(series: pd.Series, label: str) -> go.Figure:
    """Generic single-line time series chart, reused for both rolling
    volatility and rolling returns (Risk tab) -- same shape, different
    metric and title, so one chart function covers both."""
    fig = go.Figure(
        data=[
            go.Scatter(
                x=series.index,
                y=series * 100,
                mode="lines",
                line=dict(color=config.COLOR_ACCENT, width=2),
                fill="tozeroy",
                fillcolor="rgba(232, 163, 61, 0.12)",
            )
        ]
    )
    fig.update_layout(
        **_LAYOUT_DEFAULTS,
        title=dict(text=label, font=dict(size=14)),
        yaxis_title="%",
        height=320,
    )
    return fig


def drawdown_chart(drawdown: pd.Series) -> go.Figure:
    """Underwater equity chart -- always <= 0, shaded red, shows how deep
    and how long each drawdown from a running peak lasted."""
    fig = go.Figure(
        data=[
            go.Scatter(
                x=drawdown.index,
                y=drawdown * 100,
                mode="lines",
                line=dict(color=config.COLOR_LOSS, width=1.5),
                fill="tozeroy",
                fillcolor="rgba(248, 81, 73, 0.18)",
            )
        ]
    )
    fig.update_layout(
        **_LAYOUT_DEFAULTS,
        title=dict(text="Drawdown from Running Peak", font=dict(size=14)),
        yaxis_title="Drawdown (%)",
        height=280,
    )
    return fig


def correlation_heatmap(corr: pd.DataFrame) -> go.Figure:
    """Ticker-vs-ticker correlation matrix. Diverging red/amber/green so
    negative correlation (genuine diversification) reads as visually
    distinct from positive, not just a lighter shade of the same color."""
    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=corr.columns.tolist(),
            y=corr.index.tolist(),
            zmin=-1,
            zmax=1,
            colorscale=[
                [0.0, config.COLOR_LOSS],
                [0.5, config.COLOR_BG_SECONDARY],
                [1.0, config.COLOR_GAIN],
            ],
            text=corr.round(2).values,
            texttemplate="%{text}",
            textfont=dict(size=10),
            colorbar=dict(title="ρ"),
        )
    )
    fig.update_layout(
        **_LAYOUT_DEFAULTS,
        title=dict(text="Correlation Matrix", font=dict(size=14)),
        height=max(320, 40 * len(corr)),
    )
    return fig
