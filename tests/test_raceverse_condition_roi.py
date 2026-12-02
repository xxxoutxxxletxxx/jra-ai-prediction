import unittest

import pandas as pd

from scripts.raceverse_condition_roi import expected_value_analysis


class ExpectedValueAnalysisTest(unittest.TestCase):
    def test_ev_bands_and_thresholds_use_probability_times_final_odds(self):
        top = pd.DataFrame(
            {
                "race_id": ["r1", "r2", "r3", "r4", "r5"],
                "p_cal": [0.79, 0.4, 0.5, 0.4, 0.75],
                "win_odds_reference": [1.0, 2.0, 2.0, 3.0, 2.0],
                "win_payout": [0, 0, 100, 0, 200],
            }
        )

        result = expected_value_analysis({"base": top})
        bands = result[result["selection"] == "band"].set_index("ev_band")
        thresholds = result[result["selection"] == "threshold"].set_index("threshold")

        self.assertEqual(bands.loc["EV<0.8", "bets"], 1)
        self.assertEqual(bands.loc["0.8≤EV<1.0", "bets"], 1)
        self.assertEqual(bands.loc["1.0≤EV<1.2", "bets"], 1)
        self.assertEqual(bands.loc["1.2≤EV<1.5", "bets"], 1)
        self.assertEqual(bands.loc["1.5≤EV<2.0", "bets"], 1)
        self.assertEqual(thresholds.loc[1.0, "bets"], 3)
        self.assertEqual(thresholds.loc[1.0, "win_hits"], 2)
        self.assertAlmostEqual(thresholds.loc[1.0, "win_roi_pct"], 100.0)


if __name__ == "__main__":
    unittest.main()
