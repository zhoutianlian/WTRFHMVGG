import unittest

import numpy as np
import pandas as pd

from fhmv_refine.vendor.fhmv_core_engine import FHMVCoreEngine


class TestVendorEngineTransitions(unittest.TestCase):
    def test_leverage_transition_prob_is_valid_distribution(self) -> None:
        eng = FHMVCoreEngine(
            {
                "num_features": 3,
                "num_persistence_chains": 1,
                "num_jump_states": 2,
                "num_leverage_states": 2,
                "num_stmm_mix_components": 1,
            }
        )
        eng._initialize_fhmv_component_parameters()

        # Neutral trend -> "unfavored" stay probability for whichever state you're in.
        for prev in (0, 1):
            p0 = eng._get_leverage_transition_prob(prev_l_state=prev, next_l_state=0, current_trend_feature=0.0)
            p1 = eng._get_leverage_transition_prob(prev_l_state=prev, next_l_state=1, current_trend_feature=0.0)
            self.assertGreaterEqual(p0, 0.0)
            self.assertLessEqual(p0, 1.0)
            self.assertGreaterEqual(p1, 0.0)
            self.assertLessEqual(p1, 1.0)
            self.assertAlmostEqual(p0 + p1, 1.0, places=12)

        # Positive trend -> favor state 0.
        p0 = eng._get_leverage_transition_prob(prev_l_state=0, next_l_state=0, current_trend_feature=1.0)
        p1 = eng._get_leverage_transition_prob(prev_l_state=0, next_l_state=1, current_trend_feature=1.0)
        self.assertAlmostEqual(p0, eng.leverage_prob_stay_favored, places=12)
        self.assertAlmostEqual(p1, 1.0 - eng.leverage_prob_stay_favored, places=12)

        # Negative trend -> favor state 1.
        p0 = eng._get_leverage_transition_prob(prev_l_state=1, next_l_state=0, current_trend_feature=-1.0)
        p1 = eng._get_leverage_transition_prob(prev_l_state=1, next_l_state=1, current_trend_feature=-1.0)
        self.assertAlmostEqual(p1, eng.leverage_prob_stay_favored, places=12)
        self.assertAlmostEqual(p0, 1.0 - eng.leverage_prob_stay_favored, places=12)

    def test_combined_transition_matrix_rows_sum_to_one(self) -> None:
        eng = FHMVCoreEngine(
            {
                "num_features": 3,
                "num_persistence_chains": 2,
                "num_jump_states": 2,
                "num_leverage_states": 2,
                "num_stmm_mix_components": 1,
            }
        )
        eng._initialize_fhmv_component_parameters()

        feats = pd.DataFrame({"T": [0.0, 0.2, -0.2]})
        A0 = eng._get_combined_transition_matrix_A_t(0, feats)
        A1 = eng._get_combined_transition_matrix_A_t(1, feats)

        for A in (A0, A1):
            row_sums = A.sum(axis=1)
            self.assertTrue((np.abs(row_sums - 1.0) < 1e-12).all())


if __name__ == "__main__":
    unittest.main()
