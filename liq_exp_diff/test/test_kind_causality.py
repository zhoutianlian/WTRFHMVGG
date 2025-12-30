import unittest

import numpy as np

from btc_diff.segments import (
    extract_segments_state_conditional_hysteresis,
    label_points_from_segments,
    label_points_state_conditional_hysteresis_online,
)


def _const_thr(n: int, v: float) -> np.ndarray:
    return np.full(int(n), float(v), dtype=float)


class TestKindCausality(unittest.TestCase):
    def test_online_kind_is_prefix_invariant(self) -> None:
        x = np.array([0.0, 1.2, 1.1, 0.4, 0.0, -1.2, -1.1, -0.4, 0.0], dtype=float)
        state = np.zeros(len(x), dtype=int)
        thr = {
            "enter_hi": {0: _const_thr(len(x), 1.0)},
            "exit_hi": {0: _const_thr(len(x), 0.5)},
            "enter_lo": {0: _const_thr(len(x), -1.0)},
            "exit_lo": {0: _const_thr(len(x), -0.5)},
        }

        full = label_points_state_conditional_hysteresis_online(x=x, state_used=state, thr_arrays=thr, start_index=0)

        m = len(x) - 3
        thr_prefix = {k: {0: v[0][:m].copy()} for k, v in thr.items()}
        prefix = label_points_state_conditional_hysteresis_online(
            x=x[:m], state_used=state[:m], thr_arrays=thr_prefix, start_index=0
        )

        self.assertTrue(np.array_equal(full[:m], prefix))

    def test_offline_postprocessing_can_remove_short_segments(self) -> None:
        x = np.array([0.0, 1.2, 1.1, 0.4, 0.0], dtype=float)
        state = np.zeros(len(x), dtype=int)
        thr = {
            "enter_hi": {0: _const_thr(len(x), 1.0)},
            "exit_hi": {0: _const_thr(len(x), 0.5)},
            "enter_lo": {0: _const_thr(len(x), -1.0)},
            "exit_lo": {0: _const_thr(len(x), -0.5)},
        }

        labels_online = label_points_state_conditional_hysteresis_online(x=x, state_used=state, thr_arrays=thr, start_index=0)
        self.assertIn("high", labels_online.tolist())

        segs = extract_segments_state_conditional_hysteresis(
            x=x,
            state_used=state,
            thr_arrays=thr,
            min_len_points=4,  # longer than the high run, so it's dropped offline
            merge_gap_points=0,
            start_index=0,
        )
        labels_offline = label_points_from_segments(n_points=len(x), segments=segs, default_kind="medium")
        self.assertNotIn("high", labels_offline.tolist())


if __name__ == "__main__":
    unittest.main()

