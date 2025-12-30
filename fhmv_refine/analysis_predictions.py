from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .regime_mapping import forward_returns

EPS = 1e-12


def _infer_freq_min(times: pd.Series) -> int:
    ts = pd.to_datetime(times, utc=True, errors="coerce").dropna().sort_values()
    if len(ts) < 3:
        raise ValueError("Need at least 3 timestamps to infer frequency.")
    diffs = ts.diff().dropna().dt.total_seconds().to_numpy(dtype=float)
    sec = float(np.median(diffs))
    minutes = int(round(sec / 60.0))
    if minutes <= 0:
        raise ValueError("Could not infer a positive frequency.")
    return minutes


def _ensure_sorted(df: pd.DataFrame, time_col: str) -> pd.DataFrame:
    out = df.copy()
    out[time_col] = pd.to_datetime(out[time_col], utc=True, errors="coerce")
    out = out.dropna(subset=[time_col]).sort_values(time_col)
    out = out.drop_duplicates(subset=[time_col], keep="last")
    return out


def _status_segments(df: pd.DataFrame, time_col: str, status_col: str, freq_min: int) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["start", "end", "status", "n_bars", "duration_min"])

    times = pd.to_datetime(df[time_col], utc=True)
    statuses = df[status_col].astype(str).to_list()
    step = pd.Timedelta(minutes=int(freq_min))

    segments: List[Dict[str, Any]] = []
    start = times.iloc[0]
    cur = statuses[0]
    n = 1
    for i in range(1, len(df)):
        if statuses[i] == cur:
            n += 1
            continue
        end = times.iloc[i]
        segments.append(
            {
                "start": start,
                "end": end,
                "status": cur,
                "n_bars": int(n),
                "duration_min": int(n * freq_min),
            }
        )
        start = times.iloc[i]
        cur = statuses[i]
        n = 1

    segments.append(
        {
            "start": start,
            "end": times.iloc[-1] + step,
            "status": cur,
            "n_bars": int(n),
            "duration_min": int(n * freq_min),
        }
    )
    return pd.DataFrame(segments)


def _transition_matrix(statuses: pd.Series) -> pd.DataFrame:
    s = statuses.astype(str).to_list()
    if len(s) < 2:
        return pd.DataFrame()
    uniq = sorted(set(s))
    mat = pd.DataFrame(0, index=uniq, columns=uniq, dtype=int)
    for a, b in zip(s[:-1], s[1:]):
        mat.loc[a, b] += 1
    return mat


def _nan_safe_corr(a: pd.Series, b: pd.Series, method: str = "pearson") -> float:
    aa = a.astype(float)
    bb = b.astype(float)
    mask = np.isfinite(aa.to_numpy()) & np.isfinite(bb.to_numpy())
    if mask.sum() < 50:
        return float("nan")
    return float(pd.Series(aa.to_numpy()[mask]).corr(pd.Series(bb.to_numpy()[mask]), method=method))


@dataclass(frozen=True)
class PredictionAnalysis:
    summary: Dict[str, Any]
    status_counts: pd.DataFrame
    status_segments: pd.DataFrame
    transition_matrix: pd.DataFrame
    regime_summary: pd.DataFrame
    performance: pd.DataFrame


def analyze_predictions(
    df_pred: pd.DataFrame,
    *,
    time_col: str = "time",
    price_col: str = "price",
    status_col: str = "status",
    pos_col: str = "pos",
    score_col: str = "score",
    horizon_min: int = 30,
    freq_min: Optional[int] = None,
    fee_bps: float = 0.0,
    slippage_bps: float = 0.0,
) -> PredictionAnalysis:
    df = _ensure_sorted(df_pred, time_col=time_col)
    if price_col not in df.columns:
        raise ValueError(f"Predictions must contain '{price_col}'.")
    if status_col not in df.columns:
        raise ValueError(f"Predictions must contain '{status_col}'.")

    inferred_freq = int(freq_min or _infer_freq_min(df[time_col]))
    if horizon_min <= 0:
        raise ValueError("horizon_min must be positive.")
    if horizon_min % inferred_freq != 0:
        raise ValueError(f"horizon_min={horizon_min} must be a multiple of inferred freq_min={inferred_freq}.")
    horizon_steps = int(horizon_min // inferred_freq)

    df = df.set_index(pd.to_datetime(df[time_col], utc=True)).copy()
    df.index.name = "time"
    df = df.drop(columns=[time_col], errors="ignore")
    df[price_col] = df[price_col].astype(float)

    # --- Status summaries ---
    status_counts = (
        df[status_col]
        .astype(str)
        .value_counts(dropna=False)
        .rename_axis("status")
        .reset_index(name="count")
    )
    total = int(status_counts["count"].sum()) if not status_counts.empty else 0
    if total > 0:
        status_counts["share"] = status_counts["count"] / float(total)

    segments = _status_segments(df.reset_index(), time_col="time", status_col=status_col, freq_min=inferred_freq)
    trans = _transition_matrix(df[status_col])

    # --- Regime probability summaries ---
    p_cols = [c for c in df.columns if c.startswith("p_")]
    regime_summary = pd.DataFrame()
    if p_cols:
        probs = df[p_cols].astype(float).clip(lower=0.0)
        probs = probs.div(probs.sum(axis=1) + EPS, axis=0)
        entropy = -(probs * np.log(probs + EPS)).sum(axis=1)
        maxp = probs.max(axis=1)
        dom = probs.idxmax(axis=1).astype(str).str.replace(r"^p_", "", regex=True)
        regime_summary = pd.DataFrame(
            {
                "metric": ["mean_maxp", "mean_entropy", "mean_entropy_norm"],
                "value": [
                    float(np.nanmean(maxp.to_numpy(dtype=float))),
                    float(np.nanmean(entropy.to_numpy(dtype=float))),
                    float(np.nanmean((entropy / np.log(len(p_cols) + EPS)).to_numpy(dtype=float))),
                ],
            }
        )
        dom_counts = dom.value_counts().rename_axis("dominant_regime").reset_index(name="count")
        dom_counts["share"] = dom_counts["count"] / float(len(dom)) if len(dom) else np.nan
        regime_summary = pd.concat(
            [regime_summary, dom_counts.rename(columns={"dominant_regime": "metric"})],
            ignore_index=True,
        )

    # --- Performance at horizon ---
    r_fwd = forward_returns(df[price_col], horizon_steps=horizon_steps, log=True).rename("r_fwd")

    perf = pd.DataFrame(index=df.index)
    perf["price"] = df[price_col]
    perf["r_fwd"] = r_fwd
    perf["status"] = df[status_col].astype(str)
    if score_col in df.columns:
        perf["score"] = df[score_col].astype(float)
    if "score_raw" in df.columns:
        perf["score_raw"] = df["score_raw"].astype(float)
    if "risk" in df.columns:
        perf["risk"] = df["risk"].astype(float)
    if "conf" in df.columns:
        perf["conf"] = df["conf"].astype(float)
    if "risk_override" in df.columns:
        perf["risk_override"] = df["risk_override"].astype(bool)
    if pos_col in df.columns:
        pos = df[pos_col].astype(float).clip(lower=0.0, upper=1.0).rename("pos")
    else:
        pos = pd.Series(1.0, index=df.index, name="pos")  # fallback
    perf["pos"] = pos

    dpos = pos.diff().abs().fillna(pos.abs()).rename("dpos")
    perf["dpos"] = dpos

    cost_bps = float(fee_bps) + float(slippage_bps)
    perf["cost"] = (cost_bps / 1e4) * dpos
    perf["pnl_gross"] = pos * perf["r_fwd"]
    perf["pnl_net"] = perf["pnl_gross"] - perf["cost"]
    perf["equity_gross"] = perf["pnl_gross"].fillna(0.0).cumsum()
    perf["equity_net"] = perf["pnl_net"].fillna(0.0).cumsum()

    # Non-overlapping evaluation (every horizon_steps)
    perf["is_non_overlapping"] = False
    perf.iloc[::horizon_steps, perf.columns.get_loc("is_non_overlapping")] = True

    # --- Summary metrics ---
    valid = perf.dropna(subset=["r_fwd"])
    valid_no = valid[valid["is_non_overlapping"]].copy()
    equity_no = valid_no["pnl_net"].fillna(0.0).cumsum() if len(valid_no) else pd.Series(dtype=float)

    def _sharpe_daily(pnl: pd.Series) -> float:
        daily = pnl.resample("1D").sum().dropna()
        if len(daily) < 5:
            return float("nan")
        return float(daily.mean() / (daily.std() + EPS) * np.sqrt(365.0))

    def _max_dd(equity: pd.Series) -> float:
        if equity.empty:
            return float("nan")
        dd = equity - equity.cummax()
        return float(dd.min())

    score = df[score_col].astype(float) if score_col in df.columns else None
    score_arr = score.to_numpy(dtype=float) if score is not None else None
    score_valid = np.isfinite(score_arr).any() if score_arr is not None and len(score_arr) else False
    summary: Dict[str, Any] = {
        "n_rows": int(len(df)),
        "start": str(df.index.min()) if len(df) else None,
        "end": str(df.index.max()) if len(df) else None,
        "freq_min": int(inferred_freq),
        "horizon_min": int(horizon_min),
        "horizon_steps": int(horizon_steps),
        "cost_bps": float(cost_bps),
        "unique_statuses": sorted(df[status_col].astype(str).unique().tolist()),
        "status_counts": {r["status"]: int(r["count"]) for _, r in status_counts.iterrows()} if not status_counts.empty else {},
        "risk_override_rate": float(df.get("risk_override", pd.Series(False, index=df.index)).astype(bool).mean()) if len(df) else float("nan"),
        "pos_mean": float(np.nanmean(pos.to_numpy(dtype=float))) if len(df) else float("nan"),
        "pos_turnover_mean": float(np.nanmean(dpos.to_numpy(dtype=float))) if len(df) else float("nan"),
        "score_mean": float(np.nanmean(score.to_numpy(dtype=float))) if score is not None else float("nan"),
        "score_std": float(np.nanstd(score.to_numpy(dtype=float))) if score is not None else float("nan"),
        "score_min": float(np.nanmin(score_arr)) if score_valid else float("nan"),
        "score_max": float(np.nanmax(score_arr)) if score_valid else float("nan"),
        "score_p05": float(np.nanquantile(score_arr, 0.05)) if score_valid else float("nan"),
        "score_p95": float(np.nanquantile(score_arr, 0.95)) if score_valid else float("nan"),
        "ic_pearson_score": _nan_safe_corr(score.loc[valid.index], valid["r_fwd"], method="pearson") if score is not None else float("nan"),
        "ic_spearman_score": _nan_safe_corr(score.loc[valid.index], valid["r_fwd"], method="spearman") if score is not None else float("nan"),
        "sharpe_daily_overlapping": _sharpe_daily(valid["pnl_net"]),
        "sharpe_daily_non_overlapping": _sharpe_daily(valid_no["pnl_net"]) if len(valid_no) else float("nan"),
        "max_drawdown_log_overlapping": _max_dd(valid["equity_net"]),
        "max_drawdown_log_non_overlapping": _max_dd(equity_no) if len(valid_no) else float("nan"),
    }

    warnings: List[str] = []
    if len(summary["unique_statuses"]) <= 1:
        msg = f"Only one status observed: {summary['unique_statuses']}."
        if score_valid:
            msg += (
                f" score range=[{summary['score_min']:.6g}, {summary['score_max']:.6g}]."
                " Consider adjusting MarketStatusConfig.enter_* thresholds or status.score_scale."
            )
        warnings.append(msg)
    if int(inferred_freq) != 10:
        warnings.append(f"Inferred frequency is {inferred_freq} minutes (expected 10m in your workflow).")
    if np.isfinite(summary["score_std"]) and float(summary["score_std"]) < 1e-6:
        warnings.append("Score std is near zero; status/pos may be nearly constant.")
    if warnings:
        summary["warnings"] = warnings

    # Conditional forward returns by status (if enough samples)
    by_status = []
    for st, g in valid.groupby(df.loc[valid.index, status_col].astype(str)):
        by_status.append(
            {
                "status": st,
                "n": int(len(g)),
                "mean_r_fwd": float(np.nanmean(g["r_fwd"].to_numpy(dtype=float))),
                "mean_pnl_net": float(np.nanmean(g["pnl_net"].to_numpy(dtype=float))),
            }
        )
    if by_status:
        summary["forward_return_by_status"] = by_status

    return PredictionAnalysis(
        summary=summary,
        status_counts=status_counts,
        status_segments=segments,
        transition_matrix=trans,
        regime_summary=regime_summary,
        performance=perf.reset_index(),
    )


def write_analysis(analysis: PredictionAnalysis, out_dir: str) -> Dict[str, str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    paths: Dict[str, str] = {}
    summary_path = out / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(analysis.summary, f, ensure_ascii=False, indent=2)
    paths["summary_json"] = str(summary_path)

    status_counts_path = out / "status_counts.csv"
    analysis.status_counts.to_csv(status_counts_path, index=False)
    paths["status_counts_csv"] = str(status_counts_path)

    segments_path = out / "status_segments.csv"
    analysis.status_segments.to_csv(segments_path, index=False)
    paths["status_segments_csv"] = str(segments_path)

    if not analysis.transition_matrix.empty:
        trans_path = out / "status_transitions.csv"
        analysis.transition_matrix.to_csv(trans_path)
        paths["status_transitions_csv"] = str(trans_path)

    if not analysis.regime_summary.empty:
        reg_path = out / "regime_summary.csv"
        analysis.regime_summary.to_csv(reg_path, index=False)
        paths["regime_summary_csv"] = str(reg_path)

    perf_path = out / "performance.parquet"
    analysis.performance.to_parquet(perf_path, index=False)
    paths["performance_parquet"] = str(perf_path)

    return paths
