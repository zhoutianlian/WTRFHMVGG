from __future__ import annotations
from liq_dataflow.detrend_model.vis_HMM import *


import heapq
import math
from dataclasses import dataclass
from collections import deque
from datetime import datetime, timedelta
from typing import Any, Deque, Dict, List, Optional, Tuple, Union


class RollingWinsorizedMean:
    """
    Maintain a two-sided winsorized mean over a multiset of float samples
    under insertions and deletions, with O(log n) amortized updates.

    Winsorization definition:
        Sort samples x[0..n-1]. Let k = floor(p*n), but cap so that mid is non-empty.
        Replace:
            x[0..k-1]     -> x[k]
            x[n-k..n-1]   -> x[n-k-1]
        winsor_mean = mean(clipped samples)

    Data structure:
        Maintain three partitions:
            low  = k smallest values
            mid  = remaining values (non-empty when n>0)
            high = k largest values

        winsor_sum = min(mid)*len(low) + sum(mid) + max(mid)*len(high)
    """

    __slots__ = (
        "winsor_pct",
        "_next_id",
        "_active_loc",
        "_active_val",
        "_n_low",
        "_n_mid",
        "_n_high",
        "_sum_mid",
        "_low_max",
        "_mid_min",
        "_mid_max",
        "_high_min",
    )

    def __init__(self, winsor_pct: float):
        if not (0.0 <= winsor_pct < 0.5):
            raise ValueError("winsor_pct must be in [0, 0.5).")
        self.winsor_pct = float(winsor_pct)

        self._next_id: int = 1
        self._active_loc: Dict[int, str] = {}  # id -> 'low'|'mid'|'high'
        self._active_val: Dict[int, float] = {}

        self._n_low = 0
        self._n_mid = 0
        self._n_high = 0
        self._sum_mid = 0.0

        # Heaps store (value, id) or (-value, id)
        self._low_max: List[Tuple[float, int]] = []   # max-heap via negative values
        self._mid_min: List[Tuple[float, int]] = []   # min-heap
        self._mid_max: List[Tuple[float, int]] = []   # max-heap via negative values
        self._high_min: List[Tuple[float, int]] = []  # min-heap

    def __len__(self) -> int:
        return self._n_low + self._n_mid + self._n_high

    def add(self, value: float) -> int:
        """Insert value and return internal sample id."""
        if value is None or not math.isfinite(value):
            raise ValueError(f"Value must be finite, got {value!r}")

        sid = self._next_id
        self._next_id += 1

        # Heuristic placement based on current boundaries to reduce swaps.
        loc = "mid"
        if self._n_low > 0:
            low_max = self._peek_low_max()
            if low_max is not None and value <= low_max:
                loc = "low"
        if loc == "mid" and self._n_high > 0:
            high_min = self._peek_high_min()
            if high_min is not None and value >= high_min:
                loc = "high"

        self._active_loc[sid] = loc
        self._active_val[sid] = value

        if loc == "low":
            self._n_low += 1
            heapq.heappush(self._low_max, (-value, sid))
        elif loc == "high":
            self._n_high += 1
            heapq.heappush(self._high_min, (value, sid))
        else:
            self._n_mid += 1
            self._sum_mid += value
            heapq.heappush(self._mid_min, (value, sid))
            heapq.heappush(self._mid_max, (-value, sid))

        self._rebalance()
        return sid

    def remove(self, sid: int) -> None:
        """Remove sample by id; no-op if unknown."""
        loc = self._active_loc.pop(sid, None)
        if loc is None:
            return
        val = self._active_val.pop(sid)

        if loc == "low":
            self._n_low -= 1
        elif loc == "high":
            self._n_high -= 1
        else:
            self._n_mid -= 1
            self._sum_mid -= val

        self._rebalance()

    def mean(self) -> Optional[float]:
        """Current winsorized mean, or None if empty."""
        n = len(self)
        if n == 0:
            return None
        lb = self._peek_mid_min()
        ub = self._peek_mid_max()
        if lb is None or ub is None:
            return None
        winsor_sum = lb * self._n_low + self._sum_mid + ub * self._n_high
        return winsor_sum / n

    # ---------- internal helpers ----------

    def _target_k(self) -> int:
        n = len(self)
        if n <= 1:
            return 0
        k = int(math.floor(self.winsor_pct * n))
        # enforce mid non-empty: 2k < n => k <= (n-1)//2
        return min(k, (n - 1) // 2)

    def _prune_low_max(self) -> None:
        while self._low_max:
            _, sid = self._low_max[0]
            if self._active_loc.get(sid) != "low":
                heapq.heappop(self._low_max)
            else:
                return

    def _prune_high_min(self) -> None:
        while self._high_min:
            _, sid = self._high_min[0]
            if self._active_loc.get(sid) != "high":
                heapq.heappop(self._high_min)
            else:
                return

    def _prune_mid_min(self) -> None:
        while self._mid_min:
            _, sid = self._mid_min[0]
            if self._active_loc.get(sid) != "mid":
                heapq.heappop(self._mid_min)
            else:
                return

    def _prune_mid_max(self) -> None:
        while self._mid_max:
            _, sid = self._mid_max[0]
            if self._active_loc.get(sid) != "mid":
                heapq.heappop(self._mid_max)
            else:
                return

    def _peek_low_max(self) -> Optional[float]:
        self._prune_low_max()
        if not self._low_max:
            return None
        return -self._low_max[0][0]

    def _peek_high_min(self) -> Optional[float]:
        self._prune_high_min()
        if not self._high_min:
            return None
        return self._high_min[0][0]

    def _peek_mid_min(self) -> Optional[float]:
        self._prune_mid_min()
        if not self._mid_min:
            return None
        return self._mid_min[0][0]

    def _peek_mid_max(self) -> Optional[float]:
        self._prune_mid_max()
        if not self._mid_max:
            return None
        return -self._mid_max[0][0]

    def _pop_low_max(self) -> Tuple[float, int]:
        self._prune_low_max()
        neg_val, sid = heapq.heappop(self._low_max)
        return -neg_val, sid

    def _pop_high_min(self) -> Tuple[float, int]:
        self._prune_high_min()
        val, sid = heapq.heappop(self._high_min)
        return val, sid

    def _pop_mid_min(self) -> Tuple[float, int]:
        self._prune_mid_min()
        val, sid = heapq.heappop(self._mid_min)
        return val, sid

    def _pop_mid_max(self) -> Tuple[float, int]:
        self._prune_mid_max()
        neg_val, sid = heapq.heappop(self._mid_max)
        return -neg_val, sid

    def _move_low_to_mid(self) -> None:
        val, sid = self._pop_low_max()
        self._active_loc[sid] = "mid"
        self._n_low -= 1
        self._n_mid += 1
        self._sum_mid += val
        heapq.heappush(self._mid_min, (val, sid))
        heapq.heappush(self._mid_max, (-val, sid))

    def _move_mid_to_low(self) -> None:
        val, sid = self._pop_mid_min()
        self._active_loc[sid] = "low"
        self._n_mid -= 1
        self._sum_mid -= val
        self._n_low += 1
        heapq.heappush(self._low_max, (-val, sid))

    def _move_high_to_mid(self) -> None:
        val, sid = self._pop_high_min()
        self._active_loc[sid] = "mid"
        self._n_high -= 1
        self._n_mid += 1
        self._sum_mid += val
        heapq.heappush(self._mid_min, (val, sid))
        heapq.heappush(self._mid_max, (-val, sid))

    def _move_mid_to_high(self) -> None:
        val, sid = self._pop_mid_max()
        self._active_loc[sid] = "high"
        self._n_mid -= 1
        self._sum_mid -= val
        self._n_high += 1
        heapq.heappush(self._high_min, (val, sid))

    def _rebalance(self) -> None:
        n = len(self)
        if n == 0:
            return

        k = self._target_k()

        # 1) Fix sizes (low/high should each have size k)
        while self._n_low > k:
            self._move_low_to_mid()
        while self._n_low < k and self._n_mid > 0:
            self._move_mid_to_low()

        while self._n_high > k:
            self._move_high_to_mid()
        while self._n_high < k and self._n_mid > 0:
            self._move_mid_to_high()

        # 2) Fix ordering violations via swaps
        for _ in range(10):  # safety cap
            changed = False
            if self._n_low > 0 and self._n_mid > 0:
                if (self._peek_low_max() or -math.inf) > (self._peek_mid_min() or math.inf):
                    self._move_low_to_mid()
                    self._move_mid_to_low()
                    changed = True
            if self._n_high > 0 and self._n_mid > 0:
                if (self._peek_mid_max() or -math.inf) > (self._peek_high_min() or math.inf):
                    self._move_mid_to_high()
                    self._move_high_to_mid()
                    changed = True
            if not changed:
                break


@dataclass
class _TimedSample:
    ts: datetime
    sid: int


class RollingRobustStats:
    """Rolling window wrapper around RollingWinsorizedMean with timestamped eviction."""
    __slots__ = ("winsor", "samples", "lookback")

    def __init__(self, winsor_pct: float, lookback: timedelta):
        self.winsor = RollingWinsorizedMean(winsor_pct)
        self.samples: Deque[_TimedSample] = deque()
        self.lookback = lookback

    def add_sample(self, ts: datetime, value: float) -> None:
        if value is None or not math.isfinite(value):
            return
        sid = self.winsor.add(value)
        self.samples.append(_TimedSample(ts=ts, sid=sid))

    def expire_older_than(self, cutoff: datetime) -> int:
        evicted = 0
        while self.samples and self.samples[0].ts < cutoff:
            smp = self.samples.popleft()
            self.winsor.remove(smp.sid)
            evicted += 1
        return evicted

    def count(self) -> int:
        return len(self.winsor)

    def mean(self) -> Optional[float]:
        return self.winsor.mean()


@dataclass
class _PendingBar:
    ts: datetime
    price: float
    situation: Optional[Tuple[int, int]]
    curr_state: int


class RollingSituationReturnEstimator:
    """
    Online, no-lookahead estimator of E[30m log-return | (prev_distinct_state, curr_state)].

    Fallback hierarchy:
        situation (prev,curr)  -> state-only (curr) -> global -> None

    Optional:
        - shrinkage_strength: pseudo-count shrinkage of situation mean toward state/global mean
        - ewma_alpha: smooth the per-situation output to reduce jitter
    """

    def __init__(
        self,
        lookback_days: int = 365,
        horizon_bars: int = 3,
        winsor_pct: float = 0.01,
        min_samples: int = 50,
        ewma_alpha: float | None = None,
        shrinkage_strength: float = 0.0,
    ):
        if lookback_days <= 0:
            raise ValueError("lookback_days must be positive.")
        if horizon_bars <= 0:
            raise ValueError("horizon_bars must be positive.")
        if not (0.0 <= winsor_pct < 0.5):
            raise ValueError("winsor_pct must be in [0, 0.5).")
        if min_samples < 1:
            raise ValueError("min_samples must be >= 1.")
        if ewma_alpha is not None and not (0.0 < ewma_alpha <= 1.0):
            raise ValueError("ewma_alpha must be in (0, 1] or None.")
        if shrinkage_strength < 0.0:
            raise ValueError("shrinkage_strength must be >= 0.")

        self.lookback_days = int(lookback_days)
        self.horizon_bars = int(horizon_bars)
        self.winsor_pct = float(winsor_pct)
        self.min_samples = int(min_samples)
        self.ewma_alpha = float(ewma_alpha) if ewma_alpha is not None else None
        self.shrinkage_strength = float(shrinkage_strength)

        self._lookback = timedelta(days=self.lookback_days)

        # Rolling stats (rolling by base-time of the return y_t)
        self._situation_stats: Dict[Tuple[int, int], RollingRobustStats] = {}
        self._state_stats: Dict[int, RollingRobustStats] = {
            s: RollingRobustStats(winsor_pct=self.winsor_pct, lookback=self._lookback) for s in range(1, 6)
        }
        self._global_stats = RollingRobustStats(winsor_pct=self.winsor_pct, lookback=self._lookback)

        # Pending queue for strict H-bar delay
        self._pending: Deque[_PendingBar] = deque()

        # Last-distinct-state tracking
        self._last_state: Optional[int] = None
        self._prev_distinct_state: Optional[int] = None

        # EWMA cache per situation (including None)
        self._ewma_cache: Dict[Optional[Tuple[int, int]], float] = {}

        # Time tracking for gap detection
        self._last_ts: Optional[datetime] = None
        self._expected_bar_seconds: Optional[float] = None

    def update(self, timestamp: Union[datetime, str], price: float, state: int) -> tuple[Optional[float], dict]:
        """
        Ingest one new bar (10m) with its HMM state.

        Returns
        -------
        exp_ret_30m:
            Expected 30m log return for this bar’s situation, or None if insufficient data.
        diagnostics:
            Rich dict: situation, counts, fallback level, and intermediate estimates.
        """
        ts = self._coerce_ts(timestamp)

        diag: Dict[str, Any] = {"time": ts, "price": price, "hmm_state": state}

        # Validate
        if not (isinstance(state, int) and 1 <= state <= 5):
            diag["error"] = f"Invalid state {state!r}; expected int in [1,5]."
            return None, diag

        if price is None or not math.isfinite(price) or price <= 0:
            diag["error"] = f"Invalid price {price!r}; expected finite positive."
            self._handle_gap()
            return None, diag

        # Detect time issues / gaps
        if self._last_ts is not None:
            if ts <= self._last_ts:
                diag["warning"] = f"Non-monotonic timestamp: {ts} <= {self._last_ts}; resetting pending + state tracker."
                self._handle_gap()
            else:
                self._maybe_set_expected_delta(ts)
                if self._expected_bar_seconds is not None:
                    gap_seconds = (ts - self._last_ts).total_seconds()
                    if gap_seconds > 2.0 * self._expected_bar_seconds + 1.0:
                        diag["warning"] = (
                            f"Gap detected ({gap_seconds/60:.1f} min). "
                            "Clearing pending horizon queue and resetting prev-distinct state."
                        )
                        self._handle_gap()

        self._last_ts = ts

        # Compute prev-distinct-state and situation for this bar
        prev_distinct = self._compute_prev_distinct(state)
        situation: Optional[Tuple[int, int]] = (prev_distinct, state) if prev_distinct is not None else None
        diag["prev_distinct_state"] = prev_distinct
        diag["situation"] = situation

        # Finalize y_{t-H} if possible (strictly no-lookahead)
        matured = self._finalize_matured_return(price_current=price)
        if matured is not None:
            diag["matured_sample"] = matured

        # Evict old samples from all stats (rolling by base time)
        cutoff = ts - self._lookback
        self._expire_all(cutoff=cutoff)

        # Estimate expected return for current situation
        exp_ret, est_diag = self._estimate(situation=situation, curr_state=state)
        diag.update(est_diag)

        # Enqueue current bar for future y_t computation
        self._pending.append(_PendingBar(ts=ts, price=price, situation=situation, curr_state=state))

        return exp_ret, diag

    # ---------------- internal ----------------

    @staticmethod
    def _coerce_ts(timestamp: Union[datetime, str]) -> datetime:
        if isinstance(timestamp, datetime):
            return timestamp
        if isinstance(timestamp, str):
            return datetime.fromisoformat(timestamp)
        raise TypeError(f"timestamp must be datetime or ISO string, got {type(timestamp)!r}")

    def _maybe_set_expected_delta(self, ts: datetime) -> None:
        if self._last_ts is None or self._expected_bar_seconds is not None:
            return
        delta = (ts - self._last_ts).total_seconds()
        if delta > 0:
            self._expected_bar_seconds = delta

    def _handle_gap(self) -> None:
        """Clear pending queue and reset prev-distinct tracking. Stats remain."""
        self._pending.clear()
        self._last_state = None
        self._prev_distinct_state = None

    def _compute_prev_distinct(self, curr_state: int) -> Optional[int]:
        """
        Returns prev_distinct_state for this bar, updating internal tracker.
        """
        if self._last_state is None:
            self._last_state = curr_state
            self._prev_distinct_state = None
            return None

        if curr_state == self._last_state:
            return self._prev_distinct_state

        # state changed
        prev = self._last_state
        self._prev_distinct_state = prev
        self._last_state = curr_state
        return prev

    def _finalize_matured_return(self, price_current: float) -> Optional[dict]:
        """
        If pending has >= H bars, pop the oldest (t-H) and compute y_{t-H} using current price.
        """
        H = self.horizon_bars
        if len(self._pending) < H:
            return None

        base = self._pending.popleft()
        if base.price <= 0 or not math.isfinite(base.price):
            return None

        y = math.log(price_current / base.price)

        # Situation-level stats (if situation defined)
        if base.situation is not None:
            st = self._situation_stats.get(base.situation)
            if st is None:
                st = RollingRobustStats(winsor_pct=self.winsor_pct, lookback=self._lookback)
                self._situation_stats[base.situation] = st
            st.add_sample(base.ts, y)

        # State-only + global priors
        self._state_stats[base.curr_state].add_sample(base.ts, y)
        self._global_stats.add_sample(base.ts, y)

        return {"base_time": base.ts, "base_state": base.curr_state, "base_situation": base.situation, "y": y}

    def _expire_all(self, cutoff: datetime) -> None:
        self._global_stats.expire_older_than(cutoff)
        for st in self._state_stats.values():
            st.expire_older_than(cutoff)
        for st in self._situation_stats.values():
            st.expire_older_than(cutoff)

    def _estimate(self, situation: Optional[Tuple[int, int]], curr_state: int) -> tuple[Optional[float], dict]:
        # Situation
        sit_mean = None
        sit_n = 0
        if situation is not None:
            st_sit = self._situation_stats.get(situation)
            if st_sit is not None:
                sit_n = st_sit.count()
                sit_mean = st_sit.mean()

        # State-only prior
        st_state = self._state_stats[curr_state]
        state_n = st_state.count()
        state_mean = st_state.mean()

        # Global prior
        global_n = self._global_stats.count()
        global_mean = self._global_stats.mean()

        # Fallback selection
        fallback = "none"
        raw = None
        if sit_mean is not None and sit_n >= self.min_samples:
            raw = sit_mean
            fallback = "situation"
        elif state_mean is not None and state_n >= self.min_samples:
            raw = state_mean
            fallback = "state"
        elif global_mean is not None and global_n >= self.min_samples:
            raw = global_mean
            fallback = "global"

        # Shrinkage (only meaningful when we have a situation estimate)
        shrunk = raw
        prior_level = None
        if raw is not None and fallback == "situation" and self.shrinkage_strength > 0.0:
            if state_mean is not None and state_n >= self.min_samples:
                prior = state_mean
                prior_level = "state"
            elif global_mean is not None and global_n >= self.min_samples:
                prior = global_mean
                prior_level = "global"
            else:
                prior = 0.0
                prior_level = "zero"

            lam = self.shrinkage_strength
            shrunk = (sit_n * sit_mean + lam * prior) / (sit_n + lam)

        # EWMA smoothing per situation key (causal)
        ewma_val = shrunk
        if shrunk is not None and self.ewma_alpha is not None:
            alpha = self.ewma_alpha
            prev = self._ewma_cache.get(situation)
            ewma_val = shrunk if prev is None else (1.0 - alpha) * prev + alpha * shrunk
            self._ewma_cache[situation] = ewma_val

        diag = {
            "sit_count": sit_n,
            "state_count": state_n,
            "global_count": global_n,
            "fallback_level": fallback,
            "raw_estimate": raw,
            "shrunk_estimate": shrunk,
            "ewma_estimate": ewma_val,
            "prior_level": prior_level,
        }
        return ewma_val, diag

def load_data():
    df = pd.read_csv("hmm_state.csv")
    df['time'] = pd.to_datetime(df['time'])
    df = df.dropna(subset=['hmm_state'])
    return df


if __name__ == "__main__":
    """
    Load Data
    """
    df = load_data()
    df = df.iloc[6*24*365:]


    est = RollingSituationReturnEstimator(
        lookback_days=360,
        horizon_bars=3,  # 30 minutes
        winsor_pct=0.05,  # 2% winsor
        min_samples=100,  # small for demo; in prod you might keep 50+
        ewma_alpha=0.005,  # smooth to avoid bar-to-bar jitter
        shrinkage_strength=50,  # shrink situation mean toward state/global
    )

    exp = []
    prev_dist = []
    sit = []
    fallback = []
    sit_n = []
    matured_base_time = []

    for row in df.itertuples(index=False):
        e, d = est.update(row.time, row.price, int(row.hmm_state))
        exp.append(e)
        prev_dist.append(d.get("prev_distinct_state"))
        sit.append(d.get("situation"))
        fallback.append(d.get("fallback_level"))
        sit_n.append(d.get("sit_count"))

        # Demonstrate no-lookahead: matured sample (if any) is from exactly H bars ago
        m = d.get("matured_sample")
        matured_base_time.append(m["base_time"] if m else None)

    df_out = df.copy()
    df_out["prev_distinct_state"] = prev_dist
    df_out["situation"] = sit
    df_out["exp_ret_30m"] = exp
    df_out["fallback_level"] = fallback
    df_out["sit_count"] = sit_n
    df_out["matured_base_time"] = matured_base_time

    # 1) Show stability during constant situation segment (2 -> 3 run)
    print(df_out.loc[80:110, ["time", "hmm_state", "situation", "exp_ret_30m", "fallback_level", "sit_count"]])

    # 2) Show different expectations for different transitions into state 3:
    #    (2,3) vs (5,3) later in the series
    print(df_out[df_out["situation"].isin([(2, 3), (5, 3)])]
          .loc[:, ["time", "situation", "exp_ret_30m", "fallback_level", "sit_count"]]
          .head(20))

    # 3) No-lookahead check (spot-check a few rows):
    # At index i, the matured_base_time should equal time[i - H] whenever it exists.
    H = 3
    check_rows = df_out.dropna(subset=["matured_base_time"]).head(5).copy()
    check_rows["expected_base_time"] = df_out["time"].shift(H).loc[check_rows.index]
    print(check_rows[["time", "matured_base_time", "expected_base_time"]])
    


    """
    Visualize
    """
    plot_price_and_exp_ret_with_hmm_states(df_out.iloc[-180*24*6:], "hmm_price_exp_ret_30m.png",'time')
    df_out.to_csv('hmm_situation.csv')



