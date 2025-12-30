import numpy as np
import pandas as pd


def analyze_situation_periods(
    df: pd.DataFrame,
    target_situation,
    *,
    bar_minutes: int = 10,
    require_time_continuity: bool = False,
    print_results: bool = True,
):
    """
    Find continuous (consecutive-row) runs where df['situation'] equals `target_situation`,
    compute per-run returns, and print + return per-run results and descriptive stats.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain columns: ['time', 'price', 'situation'].
    target_situation : tuple[int, int] | str
        Either a tuple like (a, b) or a string like "(a,b)" / "(a, b)".
    bar_minutes : int
        Minutes per bar (default 10).
    require_time_continuity : bool
        If True, a run is also broken when the time gap between consecutive rows
        is not exactly `bar_minutes`. If False, continuity is strictly by consecutive rows.
    print_results : bool
        If True, prints the per-period table and statistics.

    Returns
    -------
    periods : pd.DataFrame
        One row per continuous run.
    overall_stats : pd.DataFrame
        describe() stats for pct_change and avg_pct_change (and per-bar avg).
    length_grouped_stats : pd.DataFrame
        Stats grouped by length_bars.
    """
    required_cols = {"time", "price", "situation"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"df is missing required columns: {sorted(missing)}")

    def _normalize_situation_str(x) -> str:
        # Remove all whitespace so "(1, 2)" and "(1,2)" match
        return "".join(str(x).split())

    def _target_to_str(t) -> str:
        if isinstance(t, (tuple, list)) and len(t) == 2:
            a, b = int(t[0]), int(t[1])
            return f"({a},{b})"
        return _normalize_situation_str(t)

    target_str = _target_to_str(target_situation)

    d = df.loc[:, ["time", "price", "situation"]].copy()
    d["time"] = pd.to_datetime(d["time"], errors="coerce")
    d["price"] = pd.to_numeric(d["price"], errors="coerce")
    d["situation_clean"] = d["situation"].map(_normalize_situation_str)

    # Drop rows we can't use
    d = d.dropna(subset=["time", "price", "situation_clean"]).sort_values("time").reset_index(drop=True)

    if d.empty:
        periods = pd.DataFrame(
            columns=[
                "start_time", "end_time", "length_bars", "length_minutes",
                "start_price", "end_price", "pct_change", "avg_pct_change",
                "avg_pct_change_per_bar",
            ]
        )
        overall_stats = pd.DataFrame()
        length_grouped_stats = pd.DataFrame()
        if print_results:
            print("Input DataFrame has no usable rows after cleaning.")
        return periods, overall_stats, length_grouped_stats

    # Identify run boundaries (run-length encoding)
    situation_changed = d["situation_clean"].ne(d["situation_clean"].shift())

    if require_time_continuity:
        expected = pd.Timedelta(minutes=bar_minutes)
        time_gap_bad = d["time"].diff().ne(expected)
        run_start = situation_changed | time_gap_bad
    else:
        run_start = situation_changed

    d["run_id"] = run_start.cumsum()

    # Filter to target situation, but keep run_id from full data so runs don't get merged
    mask = d["situation_clean"].eq(target_str)
    if not mask.any():
        periods = pd.DataFrame(
            columns=[
                "start_time", "end_time", "length_bars", "length_minutes",
                "start_price", "end_price", "pct_change", "avg_pct_change",
                "avg_pct_change_per_bar",
            ]
        )
        overall_stats = pd.DataFrame()
        length_grouped_stats = pd.DataFrame()
        if print_results:
            print(f'No periods found for situation == "{target_str}".')
        return periods, overall_stats, length_grouped_stats

    periods = (
        d.loc[mask]
        .groupby("run_id", sort=True)
        .agg(
            start_time=("time", "first"),
            end_time=("time", "last"),
            length_bars=("time", "size"),
            start_price=("price", "first"),
            end_price=("price", "last"),
        )
        .reset_index(drop=True)
    )

    periods["length_minutes"] = periods["length_bars"] * bar_minutes

    # Total period pct change: end/start - 1
    sp = periods["start_price"].to_numpy(dtype=float)
    ep = periods["end_price"].to_numpy(dtype=float)

    with np.errstate(divide="ignore", invalid="ignore"):
        pct_change = np.where(sp != 0, (ep / sp) - 1.0, np.nan)

    periods["pct_change"] = pct_change

    # Per your example: avg_pct_change = pct_change for the whole period
    periods["avg_pct_change"] = periods["pct_change"]

    # Optional: per-bar geometric average return
    # There are (length_bars - 1) intervals between prices.
    intervals = (periods["length_bars"] - 1).to_numpy(dtype=float)
    growth = np.where(sp != 0, ep / sp, np.nan)

    with np.errstate(divide="ignore", invalid="ignore"):
        avg_per_bar = np.where(
            intervals > 0,
            np.power(growth, 1.0 / intervals) - 1.0,
            0.0,  # single-bar run: no interval, define as 0
        )

    # If growth is non-positive (shouldn't happen for typical prices), mark as NaN
    avg_per_bar = np.where(growth > 0, avg_per_bar, np.nan)
    periods["avg_pct_change_per_bar"] = avg_per_bar

    # Reorder columns neatly
    periods = periods[
        [
            "start_time",
            "end_time",
            "length_bars",
            "length_minutes",
            "start_price",
            "end_price",
            "pct_change",
            "avg_pct_change",
            "avg_pct_change_per_bar",
        ]
    ]

    # ---------- Descriptive statistics ----------
    overall_stats = periods[["pct_change", "avg_pct_change", "avg_pct_change_per_bar"]].describe().T

    def q25(x): return x.quantile(0.25)
    def q75(x): return x.quantile(0.75)

    length_grouped_stats = (
        periods.groupby("length_bars")
        .agg(
            periods=("pct_change", "size"),
            pct_mean=("pct_change", "mean"),
            pct_std=("pct_change", "std"),
            pct_min=("pct_change", "min"),
            pct_q25=("pct_change", q25),
            pct_median=("pct_change", "median"),
            pct_q75=("pct_change", q75),
            pct_max=("pct_change", "max"),
            avg_mean=("avg_pct_change", "mean"),
            avg_std=("avg_pct_change", "std"),
            avg_min=("avg_pct_change", "min"),
            avg_q25=("avg_pct_change", q25),
            avg_median=("avg_pct_change", "median"),
            avg_q75=("avg_pct_change", q75),
            avg_max=("avg_pct_change", "max"),
        )
        .sort_index()
    )

    # ---------- Pretty printing ----------
    if print_results:
        def _pct_fmt(x):
            if pd.isna(x):
                return "NaN"
            return f"{x*100:,.4f}%"

        print("\n" + "=" * 90)
        print(f'Continuous periods where situation == "{target_str}"'
              + (" (time-gap enforced)" if require_time_continuity else ""))
        print("=" * 90)

        # Print per-period table (returns as % for readability)
        periods_print = periods.copy()
        print(
            periods_print.to_string(
                index=False,
                formatters={
                    "start_price": lambda x: f"{x:,.6f}",
                    "end_price": lambda x: f"{x:,.6f}",
                    "pct_change": _pct_fmt,
                    "avg_pct_change": _pct_fmt,
                    "avg_pct_change_per_bar": _pct_fmt,
                },
            )
        )

        print("\n" + "=" * 90)
        print("Overall descriptive statistics (returns shown as decimals in the table below)")
        print("=" * 90)
        print(overall_stats.to_string(float_format=lambda x: f"{x:,.6f}"))

        # Also show the same overall stats but with % formatting (except count)
        overall_stats_pct = overall_stats.copy()
        for col in overall_stats_pct.columns:
            if col != "count":
                overall_stats_pct[col] = overall_stats_pct[col] * 100.0

        print("\n" + "=" * 90)
        print("Overall descriptive statistics (returns shown as %)")
        print("=" * 90)
        print(overall_stats_pct.to_string(float_format=lambda x: f"{x:,.4f}"))

        print("\n" + "=" * 90)
        print("Grouped statistics by length_bars (returns shown as %; std included)")
        print("=" * 90)
        length_grouped_pct = length_grouped_stats.copy()
        for c in length_grouped_pct.columns:
            if c != "periods":
                length_grouped_pct[c] = length_grouped_pct[c] * 100.0
        print(length_grouped_pct.to_string(float_format=lambda x: f"{x:,.4f}"))

    return periods, overall_stats, length_grouped_stats



# =======================
# Example usage
# =======================
if __name__ == "__main__":

    df_data = pd.read_csv('hmm_situation.csv')

    periods_df, overall_stats_df, grouped_stats_df = analyze_situation_periods(
        df_data.iloc[-360*24*6:],
        target_situation=(5, 1),  # or "(1,3)" or "(1, 3)"
        bar_minutes=10,
        require_time_continuity=False,  # set True to break runs on missing/irregular timestamps
        print_results=True,
    )

