from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Optional, List, Tuple

from .config import PipelineConfig
from .trainer import train_once, ModelArtifact
from .inference import predict_market_status

EPS = 1e-12

@dataclass
class BacktestResult:
    equity: pd.Series
    daily_stats: pd.DataFrame
    trades: pd.DataFrame
    signals: pd.DataFrame
    summary: dict

def _compute_pnl(signals: pd.DataFrame, horizon_steps: int, fee_bps: float, slippage_bps: float) -> Tuple[pd.Series, pd.DataFrame]:
    """Compute long-only PnL using position held for one horizon.

    Trading convention:
      - decide at time t (bar close)
      - execute at close price P_t
      - hold pos_t until t+horizon_steps
      - realized return = log(P_{t+h}/P_t)
      - PnL_t = pos_t * return - cost(|Δpos|)
    """
    P = signals["price"].astype(float)
    r_fwd = np.log(P.shift(-horizon_steps) / P)

    pos = signals["pos"].astype(float)
    dpos = pos.diff().abs().fillna(pos.abs())
    # cost in return units
    cost = (fee_bps + slippage_bps) / 1e4 * dpos

    pnl = pos * r_fwd - cost
    pnl = pnl.fillna(0.0)

    trades = pd.DataFrame(index=signals.index)
    trades["pos"] = pos
    trades["dpos"] = dpos
    trades["cost"] = cost
    trades["r_fwd"] = r_fwd
    trades["pnl"] = pnl
    return pnl, trades

def backtest_monthly_retrain(
    raw_df: pd.DataFrame,
    cfg: PipelineConfig,
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
) -> BacktestResult:
    """Walk-forward backtest with retraining every N days (default 30).

    Robustness properties:
    - Each model is trained only on data strictly prior to its as-of date.
    - Scaling is fit only on the training window.
    - Inference uses filtered probabilities (no smoothing).
    - PnL uses next-horizon return; no overlap if you trade at decision cadence.
    """
    # Determine date range
    df = raw_df.copy()
    df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
    df = df.dropna(subset=["time"]).sort_values("time")
    if start_time is None:
        start_time = str(df["time"].min())
    if end_time is None:
        end_time = str(df["time"].max())
    start = pd.to_datetime(start_time, utc=True)
    end = pd.to_datetime(end_time, utc=True)

    # Retrain schedule in days
    retrain_days = int(cfg.training.retrain_every_days)
    refit_times = []
    t = start
    while t <= end:
        refit_times.append(t)
        t = t + pd.Timedelta(days=retrain_days)

    artifacts: List[Tuple[pd.Timestamp, ModelArtifact]] = []
    prev_art: Optional[ModelArtifact] = None

    # Train models
    for asof in refit_times:
        try:
            art = train_once(raw_df=df, cfg=cfg, asof_time=asof, prev_artifact=prev_art)
            artifacts.append((asof, art))
            prev_art = art
        except Exception as e:
            # If not enough history early on, skip
            continue

    if not artifacts:
        raise RuntimeError("No models trained. Check start_time/lookback.")

    # Inference + concatenate signals for each interval
    all_signals = []
    for i, (asof, art) in enumerate(artifacts):
        seg_start = asof
        seg_end = artifacts[i+1][0] - pd.Timedelta(minutes=art.decision_minutes) if i+1 < len(artifacts) else end
        sig = predict_market_status(raw_df=df, artifact=art, start_time=seg_start, end_time=seg_end)
        sig["model_asof"] = asof
        all_signals.append(sig)

    signals = pd.concat(all_signals).sort_index()
    signals = signals[~signals.index.duplicated(keep="last")]

    # Compute PnL
    horizon_steps = int(round(cfg.feature.horizon_minutes / cfg.feature.decision_minutes))
    pnl, trades = _compute_pnl(
        signals=signals,
        horizon_steps=horizon_steps,
        fee_bps=cfg.backtest.fee_bps,
        slippage_bps=cfg.backtest.slippage_bps,
    )

    equity = (pnl.cumsum()).rename("equity_log")
    # Daily stats (approx)
    daily = pnl.resample("1D").sum().dropna()
    sharpe = float(daily.mean() / (daily.std() + EPS) * np.sqrt(365.0)) if len(daily) > 5 else float("nan")
    mdd = float((equity - equity.cummax()).min())

    summary = {
        "start": str(signals.index.min()),
        "end": str(signals.index.max()),
        "n_steps": int(len(signals)),
        "sharpe_daily": sharpe,
        "max_drawdown_log": mdd,
        "avg_pos": float(signals["pos"].mean()),
        "turnover": float(trades["dpos"].mean()),
    }

    daily_stats = pd.DataFrame({
        "pnl": daily,
        "equity": daily.cumsum(),
    })

    return BacktestResult(
        equity=equity,
        daily_stats=daily_stats,
        trades=trades,
        signals=signals,
        summary=summary,
    )
