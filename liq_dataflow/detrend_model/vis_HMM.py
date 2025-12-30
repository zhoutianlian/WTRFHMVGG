

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch
import pandas as pd
import numpy as np

def plot_price_with_hmm_states(df, output_path="hmm_price_states.png"):
    """
    df: DataFrame with DateTimeIndex, columns: 'price', 'hmm_state'
    output_path: where to save the figure
    """
    # Ensure index is datetime
    # if not np.issubdtype(df.index.dtype, np.datetime64):
    #     df = df.copy()
    df.index = pd.to_datetime(df.index)

    # Drop rows without state or price, just in case
    df = df.dropna(subset=["price", "hmm_state"])

    # Sort by time (safety)
    df = df.sort_index()

    # Prepare colors for each unique state
    unique_states = np.sort(df["hmm_state"].unique())
    cmap = plt.cm.get_cmap("tab20", len(unique_states))  # N distinct colors
    state_to_color = {state: cmap(i) for i, state in enumerate(unique_states)}

    fig, ax = plt.subplots(figsize=(14, 6))

    # --- Background bands by contiguous hmm_state ---
    # Group consecutive rows with same state
    state_change_id = (df["hmm_state"] != df["hmm_state"].shift()).cumsum()
    patches = []
    for _, grp in df.groupby(state_change_id):
        state = grp["hmm_state"].iloc[0]
        color = state_to_color[state]
        start = grp.index[0]
        end = grp.index[-1]
        ax.axvspan(start, end, facecolor=color, alpha=0.65, linewidth=0)

    # --- Price line ---
    price_line, = ax.plot(
        df.index, df["price"],
        linewidth=1.5,
        label="Price"
    )

    # --- Time axis: make long periods readable ---
    locator = mdates.AutoDateLocator(minticks=5, maxticks=10)
    formatter = mdates.ConciseDateFormatter(locator)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(formatter)

    # --- Styling ---
    ax.set_ylabel("Price")
    ax.set_xlabel("Time")
    ax.grid(True, linestyle="--", alpha=0.3)

    # Clean up spines a bit
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    # --- Legend: price + states ---
    state_patches = [
        Patch(
            facecolor=state_to_color[s],
            edgecolor="none",
            alpha=0.3,
            label=f"State {s}"
        )
        for s in unique_states
    ]

    handles = [price_line] + state_patches
    ax.legend(
        handles=handles,
        loc="upper left",
        frameon=True,
        fontsize=9,
        ncol=2
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# Example usage:
# plot_price_with_hmm_states(df, "hmm_price_states_diag.png")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch


def plot_price_and_exp_ret_with_hmm_states(
    df,
    output_path="hmm_price_exp_ret_30m.png",
    time_col: str | None = None,
):
    """
    df: DataFrame containing at least:
        - 'price'
        - 'exp_ret_30m'
        - 'hmm_state' (1..N)
        - index is time OR `time_col` is provided.
    time_col: if not None, use df[time_col] as time axis.
    output_path: path to save the figure
    """

    # --- Work on a copy to avoid mutating caller's df ---
    df = df.copy()

    # --- Ensure we have a proper DateTimeIndex ---
    if time_col is not None:
        # Use an explicit time column if provided
        df[time_col] = pd.to_datetime(df[time_col])
        df = df.set_index(time_col)
    else:
        # If index is not already datetime, try to interpret it
        if not isinstance(df.index, pd.DatetimeIndex):
            # Common case: numeric UNIX timestamps (seconds / ms)
            if np.issubdtype(df.index.dtype, np.number):
                idx_vals = df.index.to_numpy()
                max_val = float(np.nanmax(idx_vals))

                # Heuristic: decide seconds vs ms by magnitude
                # ~1e9: seconds since epoch, ~1e12: ms since epoch
                if max_val > 1e11:
                    # treat as milliseconds since UNIX epoch
                    df.index = pd.to_datetime(df.index, unit="ms", origin="unix")
                elif max_val > 1e9:
                    # treat as seconds since UNIX epoch
                    df.index = pd.to_datetime(df.index, unit="s", origin="unix")
                else:
                    # fallback: let pandas guess
                    df.index = pd.to_datetime(df.index)
            else:
                # string-like index: let pandas parse
                df.index = pd.to_datetime(df.index)

    # --- Basic sanity & preprocessing ---
    df = df.sort_index()
    df = df.dropna(subset=["price", "exp_ret_30m", "hmm_state"])

    if df.empty:
        raise ValueError("DataFrame is empty after dropping NaNs.")

    # make sure hmm_state is usable as dict key (e.g. int instead of float)
    df["hmm_state"] = df["hmm_state"].astype(int)

    # --- Colors for states ---
    unique_states = np.sort(df["hmm_state"].unique())
    cmap = plt.cm.get_cmap("tab20", len(unique_states))
    state_to_color = {state: cmap(i) for i, state in enumerate(unique_states)}

    # --- Figure & axes (dual y-axis) ---
    fig, ax_price = plt.subplots(figsize=(14, 6))
    ax_exp = ax_price.twinx()

    # --- Background bands: one interval per row, no gaps ---
    # Convert datetimes to matplotlib float days for easy midpoint math
    x_num = mdates.date2num(df.index.to_pydatetime())
    states = df["hmm_state"].to_numpy()

    if len(x_num) == 1:
        # only one point: make a small band around it
        left_edges = np.array([x_num[0] - 0.5])
        right_edges = np.array([x_num[0] + 0.5])
    else:
        mids = (x_num[:-1] + x_num[1:]) / 2.0

        left_edges = np.empty_like(x_num)
        right_edges = np.empty_like(x_num)

        # left edge of first interval: reflect first distance
        left_edges[0] = x_num[0] - (mids[0] - x_num[0])
        # left edge of others: previous midpoints
        left_edges[1:] = mids

        # right edge of all but last: midpoints
        right_edges[:-1] = mids
        # right edge of last interval: reflect last distance
        right_edges[-1] = x_num[-1] + (x_num[-1] - mids[-1])

    # draw the bands
    for left, right, state in zip(left_edges, right_edges, states):
        color = state_to_color[state]
        ax_price.axvspan(left, right, facecolor=color, alpha=0.15, linewidth=0)

    # --- Lines: price (left) & exp_ret_30m (right) ---
    price_line, = ax_price.plot(
        df.index,
        df["price"],
        linewidth=1.5,
        label="Price",
    )

    exp_line, = ax_exp.plot(
        df.index,
        df["exp_ret_30m"],
        linewidth=1.2,
        linestyle="--",
        label="Exp. Return 30m",
    )

    # --- Time axis: make long periods readable ---
    locator = mdates.AutoDateLocator(minticks=5, maxticks=10)
    formatter = mdates.ConciseDateFormatter(locator)
    ax_price.xaxis.set_major_locator(locator)
    ax_price.xaxis.set_major_formatter(formatter)

    # Ensure the x-limits line up with the filled bands
    ax_price.set_xlim(mdates.num2date(left_edges[0]), mdates.num2date(right_edges[-1]))

    # --- Labels & grid ---
    ax_price.set_xlabel("Time")
    ax_price.set_ylabel("Price")
    ax_exp.set_ylabel("Exp. Return (30m)")

    ax_price.grid(True, linestyle="--", alpha=0.3)

    # clean up spines for a more modern look
    for spine in ["top"]:
        ax_price.spines[spine].set_visible(False)
        ax_exp.spines[spine].set_visible(False)

    # --- Legend: price + exp_ret_30m + states ---
    state_patches = [
        Patch(
            facecolor=state_to_color[s],
            edgecolor="none",
            alpha=0.3,
            label=f"State {s}",
        )
        for s in unique_states
    ]

    handles = [price_line, exp_line] + state_patches
    ax_price.legend(
        handles=handles,
        loc="upper left",
        frameon=True,
        fontsize=9,
        ncol=2,
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

