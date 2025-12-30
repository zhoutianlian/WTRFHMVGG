from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
import json
from typing import Any, Dict, Iterable, Literal, Optional

from .thresholds import ThresholdQuantiles


ThresholdMode = Literal["rolling", "train_test"]
StateAlignment = Literal["signal", "event"]


@dataclass(frozen=True)
class PipelineConfig:
    # --- Columns ---
    time_col: str = "time"
    price_col: str = "price"
    expected_return_col: str = "mu_mix"
    state_col: str = "hmm_state"

    # --- Horizon (10m grid; 30m target => 3 steps) ---
    horizon_steps: int = 3

    # --- State alignment for conditional thresholds ---
    # signal: use hmm_state at forecast time (shift by horizon)
    # event : use hmm_state at event time (no shift)
    state_alignment: StateAlignment = "signal"

    # --- Robust scaling (MAD) for err -> z ---
    mad_window: int = 144
    mad_min_periods: int = 144

    # --- Heavy-tail robust Kalman on z ---
    kalman_q: float = 0.001
    kalman_r: float = 1.0
    kalman_nu: float = 5.0     # Student-t degrees of freedom (>2)
    kalman_P0: float = 1.0
    kalman_x0: Optional[float] = None

    # --- Threshold mode (causal) ---
    threshold_mode: ThresholdMode = "rolling"

    # rolling mode: thresholds recomputed periodically from a trailing window
    threshold_lookback_points: int = 1440         # 10 days on 10m grid
    threshold_recalibration_points: int = 144     # 1 day

    # train_test mode: thresholds fit on train, applied to test only
    train_end_time_utc: Optional[str] = None      # ISO string, e.g. "2023-01-01T00:00:00Z"
    train_fraction: float = 0.5

    min_count_per_state: int = 200

    # --- Hysteresis quantiles on filtered x ---
    enter_hi_q: float = 0.995
    exit_hi_q: float = 0.99
    enter_lo_q: float = 0.005
    exit_lo_q: float = 0.01
    # Optional per-state quantile overrides: {"0": {"enter_hi_q": 0.97, ...}, ...}
    state_quantile_overrides: Optional[Dict[str, Dict[str, float]]] = None

    # --- Period extraction ---
    min_len_points: int = 6
    merge_gap_points: int = 2

    # --- Output ---
    write_features: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, path: str | Path) -> None:
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")

    @staticmethod
    def from_json(path: str | Path) -> "PipelineConfig":
        path = Path(path)
        d = json.loads(path.read_text(encoding="utf-8"))
        return PipelineConfig(**d)

    def quantiles_by_state(self, states: Iterable[int]) -> Dict[int, ThresholdQuantiles]:
        """
        Resolve per-state quantile settings with overrides and validation.

        Args:
            states: unique hmm_state values that will appear in the pipeline.
        Returns:
            dict[state] -> ThresholdQuantiles with hysteresis quantiles.
        """
        overrides = self.state_quantile_overrides or {}
        default_override = overrides.get("default", {})
        if default_override and not isinstance(default_override, dict):
            raise ValueError("state_quantile_overrides['default'] must be a dict of quantiles.")
        state_overrides: Dict[int, Dict[str, float]] = {}
        for k, v in overrides.items():
            if k == "default":
                continue
            try:
                state_key = int(k)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"state_quantile_overrides keys must be ints (as strings). Got {k!r}") from exc
            if not isinstance(v, dict):
                raise ValueError(f"state_quantile_overrides[{k!r}] must be a dict of quantiles.")
            state_overrides[state_key] = v

        uniq_states = sorted(set(int(s) for s in states))
        out: Dict[int, ThresholdQuantiles] = {}
        for s in uniq_states:
            merged = dict(default_override)
            merged.update(state_overrides.get(s, {}))

            def _resolve(name: str, base: float) -> float:
                raw = merged.get(name, base)
                try:
                    val = float(raw)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid {name} for state {s}: {raw!r}") from exc
                if not (0.0 < val < 1.0):
                    raise ValueError(f"{name} for state {s} must be between 0 and 1. Got {val}")
                return val

            qspec = ThresholdQuantiles(
                enter_hi_q=_resolve("enter_hi_q", self.enter_hi_q),
                exit_hi_q=_resolve("exit_hi_q", self.exit_hi_q),
                enter_lo_q=_resolve("enter_lo_q", self.enter_lo_q),
                exit_lo_q=_resolve("exit_lo_q", self.exit_lo_q),
            )
            if qspec.enter_hi_q < qspec.exit_hi_q:
                raise ValueError(f"enter_hi_q must be >= exit_hi_q for state {s} to preserve hysteresis.")
            if qspec.enter_lo_q > qspec.exit_lo_q:
                raise ValueError(f"enter_lo_q must be <= exit_lo_q for state {s} to preserve hysteresis.")
            out[s] = qspec

        return out
