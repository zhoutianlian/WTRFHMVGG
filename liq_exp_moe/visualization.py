from __future__ import annotations

import os
from typing import Dict, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go

DEFAULT_OUTPUT_DIR = "outputs"

def _range_ui() -> dict:
    return dict(
        rangeselector=dict(
            buttons=list(
                [
                    dict(count=1, label="1d", step="day", stepmode="backward"),
                    dict(count=3, label="3d", step="day", stepmode="backward"),
                    dict(count=7, label="7d", step="day", stepmode="backward"),
                    dict(count=90, label="90d", step="day", stepmode="backward"),
                    dict(count=30, label="30d", step="day", stepmode="backward"),
                    dict(step="all"),
                ]
            )
        ),
        rangeslider=dict(visible=True),
        type="date",
    )


def plot_expected_vs_real_return(df: pd.DataFrame, output_html: Optional[str] = None) -> go.Figure:
    """
    Interactive plot of price (left axis) and return diff (real - expected) on right axis, with HMM state shading.
    Diff is a single line colored green for positive and red for negative. Threshold lines mark 2.5%/97.5% tails.
    """
    plot_df = df.dropna(subset=["time", "price", "mu_mix", "y_fwd", "hmm_state"]).sort_values("time")
    plot_df["diff"] = plot_df["y_fwd"] - plot_df["mu_mix"]
    upper_thr = plot_df["diff"].quantile(0.975)
    lower_thr = plot_df["diff"].quantile(0.025)
    diff_pos = plot_df["diff"].where(plot_df["diff"] >= 0)
    diff_neg = plot_df["diff"].where(plot_df["diff"] < 0)

    colors = _state_colors()
    times = plot_df["time"].reset_index(drop=True)
    states = plot_df["hmm_state"].astype(int).reset_index(drop=True)

    fig = go.Figure()

    # legend swatches for states
    for state, color in colors.items():
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker=dict(size=10, color=color, line=dict(width=0)),
                name=f"State {state}",
                showlegend=True,
            )
        )

    fig.add_trace(
        go.Scatter(
            x=plot_df["time"],
            y=plot_df["price"],
            mode="lines",
            name="Price",
            line=dict(color="#111", width=2),
            yaxis="y1",
        )
    )
    fig.add_trace(
        go.Scattergl(
            x=plot_df["time"],
            y=diff_pos,
            mode="lines",
            name="Diff (real - expected, >=0)",
            line=dict(width=2, color="#2ca02c"),
            yaxis="y2",
            showlegend=True,
            legendgroup="diff",
        )
    )
    fig.add_trace(
        go.Scattergl(
            x=plot_df["time"],
            y=diff_neg,
            mode="lines",
            name="Diff (real - expected, <0)",
            line=dict(width=2, color="#d62728"),
            yaxis="y2",
            showlegend=True,
            legendgroup="diff",
        )
    )
    # threshold lines
    fig.add_trace(
        go.Scatter(
            x=[plot_df["time"].iloc[0], plot_df["time"].iloc[-1]],
            y=[upper_thr, upper_thr],
            mode="lines",
            name="Upper threshold",
            line=dict(color="#17becf", width=1, dash="dot"),
            yaxis="y2",
            showlegend=True,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[plot_df["time"].iloc[0], plot_df["time"].iloc[-1]],
            y=[lower_thr, lower_thr],
            mode="lines",
            name="Lower threshold",
            line=dict(color="#e377c2", width=1, dash="dot"),
            yaxis="y2",
            showlegend=True,
        )
    )

    # add state shading as vrects
    start_idx = 0
    for idx in range(1, len(states)):
        if states.iloc[idx] != states.iloc[start_idx]:
            fig.add_vrect(
                x0=times.iloc[start_idx],
                x1=times.iloc[idx - 1],
                fillcolor=colors.get(int(states.iloc[start_idx]), "rgba(0,0,0,0.05)"),
                opacity=0.4,
                layer="below",
                line_width=0,
                yref="paper",
                y0=0,
                y1=1,
            )
            start_idx = idx
    if len(states) > 0:
        fig.add_vrect(
            x0=times.iloc[start_idx],
            x1=times.iloc[len(states) - 1],
            fillcolor=colors.get(int(states.iloc[start_idx]), "rgba(0,0,0,0.05)"),
            opacity=0.4,
            layer="below",
            line_width=0,
            yref="paper",
            y0=0,
            y1=1,
        )

    fig.update_layout(
        title="Price and Return Diff (real - expected)",
        xaxis=_range_ui(),
        yaxis=dict(title="Price", side="left", showgrid=True),
        yaxis2=dict(
            title="Return diff (real - expected)",
            overlaying="y",
            side="right",
            showgrid=False,
            zeroline=True,
            zerolinecolor="#666",
            zerolinewidth=1,
        ),
        hovermode="x unified",
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    if output_html:
        os.makedirs(os.path.dirname(output_html) or DEFAULT_OUTPUT_DIR, exist_ok=True)
        fig.write_html(output_html, include_plotlyjs="cdn", full_html=True)
    return fig


def _state_colors() -> Dict[int, str]:
    return {
        1: "rgba(33, 150, 243, 0.30)",   # blue
        2: "rgba(76, 175, 80, 0.30)",    # green
        3: "rgba(158, 158, 158, 0.30)",  # gray
        4: "rgba(244, 67, 54, 0.30)",    # red
        5: "rgba(255, 193, 7, 0.30)",    # amber
    }


def plot_price_expected_with_states(df: pd.DataFrame, output_html: Optional[str] = None) -> go.Figure:
    """
    Interactive plot of price and expected return with hmm_state background shading.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain columns: time, price, mu_mix, hmm_state.
    output_html : str, optional
        If provided, writes the figure to this HTML path.
    """
    plot_df = df.dropna(subset=["time", "price", "mu_mix", "hmm_state"]).sort_values("time")
    fig = go.Figure()

    # add dummy traces for legend of states
    for state, color in _state_colors().items():
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker=dict(size=10, color=color, line=dict(width=0)),
                name=f"State {state}",
                showlegend=True,
            )
        )

    fig.add_trace(
        go.Scatter(
            x=plot_df["time"],
            y=plot_df["price"],
            mode="lines",
            name="Price",
            line=dict(color="#222", width=2),
            yaxis="y1",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=plot_df["time"],
            y=plot_df["mu_mix"],
            mode="lines",
            name="Expected return (mu_mix)",
            line=dict(color="#1f77b4", width=2, dash="dash"),
            yaxis="y2",
        )
    )

    colors = _state_colors()
    times = plot_df["time"].reset_index(drop=True)
    states = plot_df["hmm_state"].astype(int).reset_index(drop=True)
    start_idx = 0
    for idx in range(1, len(states)):
        if states.iloc[idx] != states.iloc[start_idx]:
            fig.add_vrect(
                x0=times.iloc[start_idx],
                x1=times.iloc[idx - 1],
                fillcolor=colors.get(int(states.iloc[start_idx]), "rgba(0,0,0,0.05)"),
                opacity=0.35,
                layer="below",
                line_width=0,
                yref="paper",
                y0=0,
                y1=1,
            )
            start_idx = idx
    if len(states) > 0:
        fig.add_vrect(
            x0=times.iloc[start_idx],
            x1=times.iloc[len(states) - 1],
            fillcolor=colors.get(int(states.iloc[start_idx]), "rgba(0,0,0,0.05)"),
            opacity=0.35,
            layer="below",
            line_width=0,
            yref="paper",
            y0=0,
            y1=1,
        )

    fig.update_layout(
        title="Price, Expected Return, and HMM State",
        xaxis=_range_ui(),
        yaxis=dict(title="Price", side="left"),
        yaxis2=dict(title="Expected 30m return", overlaying="y", side="right"),
        hovermode="x unified",
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    if output_html:
        os.makedirs(os.path.dirname(output_html) or DEFAULT_OUTPUT_DIR, exist_ok=True)
        fig.write_html(output_html, include_plotlyjs="cdn", full_html=True)
    return fig

def load_input():
    df = pd.read_csv('predictions/moe_exp.csv')
    df['time'] = pd.to_datetime(df['time'])
    print("Loaded input/hmm_state.csv with shape", df.shape)
    return df


if __name__ == "__main__":
    df = load_input()
    plot_price_expected_with_states(df, 'outputs/price_expected_with_states.html')
    plot_expected_vs_real_return(df, 'outputs/expected_vs_real_return.html')
