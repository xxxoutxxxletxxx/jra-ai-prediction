import unittest

from scripts.build_model_condition_roi_site_data import aggregate_conditions


class ModelConditionRoiSiteDataTest(unittest.TestCase):
    def test_requires_sample_threshold_and_win_roi_above_100(self):
        metadata = {}
        picks = []
        wins = {}
        places = {}
        for index in range(30):
            race_id = f"r{index}"
            metadata[race_id] = {
                "class_key": "class2",
                "class": "2勝クラス",
                "track": "中山",
                "surface": "芝",
                "distance": "1200〜1600m",
                "going": "良",
            }
            picks.append({"race_id": race_id, "umaban": 1})
        wins[("r0", 1)] = 3100

        rows = aggregate_conditions(picks, metadata, wins, places, "ranker_b0_115")

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["bets"], 30)
        self.assertAlmostEqual(rows[0]["win_roi_pct"], 103.3333333333)

    def test_graded_conditions_use_the_lower_minimum_bet_count(self):
        metadata = {}
        picks = []
        wins = {}
        for index in range(10):
            race_id = f"g{index}"
            metadata[race_id] = {
                "class_key": "g1",
                "class": "G1",
                "track": "阪神",
                "surface": "芝",
                "distance": "1200〜1600m",
                "going": "良",
            }
            picks.append({"race_id": race_id, "umaban": 2})
        wins[("g0", 2)] = 1100

        rows = aggregate_conditions(picks, metadata, wins, {}, "raceverse_formation_bias")

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["bets"], 10)
        self.assertEqual(rows[0]["class"], "G1")


if __name__ == "__main__":
    unittest.main()
