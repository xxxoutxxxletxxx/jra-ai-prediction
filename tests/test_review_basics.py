import unittest

import numpy as np
import pandas as pd

from raceverse.review.classes import add_class_columns, class_label
from raceverse.review.incident_normalizer import incident_features, normalize_incidents
from raceverse.review.lap_reference import build_section_table, section_lengths, standardize_sections
from raceverse.review.position_analyzer import front_pack_congestion, horse_positions, parse_corner_string
from raceverse.review.race_analyzer import analyze_race_laps
from raceverse.review.stats import past_only_moments, shrink, weighted_median


class ClassDictionaryTest(unittest.TestCase):
    def test_grade_overrides_condition_code(self):
        self.assertEqual(class_label("A", ("999", "000")), "g1")
        self.assertEqual(class_label("E", ("010",)), "class2")
        self.assertEqual(class_label("", ("000", "016")), "class3")

    def test_unknown_code_is_not_guessed(self):
        self.assertIsNone(class_label("", ("123",)))

    def test_add_class_columns(self):
        frame = pd.DataFrame({"GradeCD": ["", "C"], "JyokenInfoSyubetuCD": ["12", "13"],
                              **{f"JyokenInfoJyokenCD{i}": ["005", "999"] for i in range(5)}})
        out = add_class_columns(frame)
        self.assertEqual(list(out["class_label"]), ["class1", "g3"])
        self.assertEqual(list(out["age_cond"]), ["3yo", "3up"])
        self.assertTrue(out["is_graded"].iloc[1])


class StatsTest(unittest.TestCase):
    def test_past_only_excludes_current_and_future_months(self):
        frame = pd.DataFrame({"k": ["a"] * 4, "v": [1.0, 3.0, 5.0, 100.0]})
        month = pd.Series(pd.to_datetime(["2024-01-05", "2024-01-20", "2024-02-03", "2024-03-01"]))
        out = past_only_moments(frame, ["k"], month, "v")
        self.assertTrue(np.isnan(out["mean"].iloc[0]) and np.isnan(out["mean"].iloc[1]))  # 同月の行は互いに使わない
        self.assertAlmostEqual(out["mean"].iloc[2], 2.0)
        self.assertAlmostEqual(out["mean"].iloc[3], 3.0)
        self.assertEqual(out["n"].iloc[3], 3)

    def test_shrink_and_weighted_median(self):
        self.assertAlmostEqual(float(shrink(np.array([10.0]), np.array([10.0]), np.array([0.0]), 10.0)[0]), 5.0)
        self.assertAlmostEqual(float(shrink(np.array([np.nan]), np.array([0.0]), np.array([2.0]), 5.0)[0]), 2.0)
        self.assertEqual(weighted_median(np.array([1.0, 2.0, 100.0]), np.array([1.0, 1.0, 1.0])), 2.0)
        self.assertEqual(weighted_median(np.array([1.0, 5.0]), np.array([10.0, 1.0])), 1.0)


class LapStructureTest(unittest.TestCase):
    def test_section_lengths_use_partial_first_section(self):
        self.assertEqual(list(section_lengths(1200)), [200] * 6)
        self.assertEqual(list(section_lengths(1700)), [100] + [200] * 8)
        self.assertAlmostEqual(section_lengths(2500).sum(), 2500)

    def _race(self, laps, distance, race_id="R"):
        races = pd.DataFrame({"race_id": [race_id], "distance_m": [distance]})
        padded = np.zeros((1, 25))
        padded[0, :len(laps)] = laps
        return build_section_table(races, padded)

    def test_invalid_laps_are_dropped_not_filled(self):
        self.assertEqual(len(self._race([12.0, 11.0, 0.0, 12.0, 12.0, 12.0], 1200)), 0)
        self.assertEqual(len(self._race([12.0] * 6, 1200)), 6)

    def test_late_features_signs(self):
        # 1600m: 前半ゆっくり、終盤3区間が速い -> 終盤再加速>0、中盤緩和<0
        sections = self._race([13.4, 13.4, 13.4, 13.0, 13.0, 11.5, 11.4, 11.6], 1600)
        sections["z"] = (sections["speed_mps"] - 15.5) / 0.4
        sections["n_ref"] = 100
        features = analyze_race_laps(sections, 1600)
        self.assertGreater(features["late_reacceleration_mps"], 0)
        self.assertLess(features["mid_relaxation_mps"], 0)
        self.assertGreater(features["late_pace_z"], features["early_pace_z"])
        self.assertEqual(features["long_spurt_m"], 600)  # 終盤側から連続して基準より速い区間

    def test_short_race_has_no_middle(self):
        sections = self._race([12.0] * 6, 1200)
        sections["z"] = 0.1
        sections["n_ref"] = 100
        features = analyze_race_laps(sections, 1200)
        self.assertTrue(np.isnan(features["middle_pace_z"]))
        self.assertTrue(np.isnan(features["mid_relaxation_mps"]))

    def test_z_positive_is_faster_than_reference(self):
        races = pd.DataFrame({
            "race_id": ["a", "b", "c"], "date": pd.to_datetime(["2023-01-07", "2023-03-04", "2023-05-06"]),
            "track": "05", "surface": "turf", "distance_m": 1200, "track_cd": "11"})
        laps = np.zeros((3, 25))
        laps[:, :6] = [[12.0] * 6, [12.0] * 6, [11.0] + [12.0] * 5]
        z = standardize_sections(build_section_table(races, laps), races)
        first = z[(z["race_id"] == "c") & (z["section"] == 0)].iloc[0]
        self.assertGreater(first["speed_mps"], first["mu_mps"])
        self.assertGreater(first["z"], 0)
        a = z[z["race_id"] == "a"]
        self.assertTrue(a["mu_mps"].isna().all())  # 過去が無い最初の月は基準なし


class PositionTest(unittest.TestCase):
    def test_parser_gap_ordinals(self):
        parsed = parse_corner_string("(*3,5)(1,7)4(8,10)-12")
        self.assertEqual([p["umaban"] for p in parsed], [3, 5, 1, 7, 4, 8, 10, 12])
        self.assertEqual([p["gap_before"] for p in parsed], [None, 0, 1, 0, 1, 1, 0, 2])
        self.assertEqual(parse_corner_string("")[:1], [])
        value, n = front_pack_congestion(parsed, front_n=5)
        self.assertEqual((value, n), (1.0, 4))

    def test_relative_position_and_gain(self):
        runs = pd.DataFrame({"race_id": ["r"] * 3, "horse_id": list("abc"), "umaban": [1, 2, 3], "field_size": [10, 10, 10],
                             "c1": [0, 1, 10], "c2": [0, 2, 10], "c3": [10, 3, 5], "c4": [4, 3, 1]})
        out = horse_positions(runs, pd.DataFrame(columns=["race_id", "corner", "text"]))
        self.assertAlmostEqual(out.loc[2, "first_corner_relative_position"], 1.0)
        self.assertAlmostEqual(out.loc[2, "position_gain"], 1.0)  # 最後方→先頭で前進(正)
        self.assertAlmostEqual(out.loc[1, "position_gain"], (0.0 - 2 / 9))
        self.assertTrue(np.isnan(out.loc[0, "corner_gap_min_lengths"]))
        self.assertEqual(out.loc[0, "position_data_quality"], "partial")


class IncidentTest(unittest.TestCase):
    def test_no_source_is_null_not_zero(self):
        runs = pd.DataFrame({"race_id": ["r"], "horse_id": ["h"]})
        self.assertTrue(incident_features(runs, normalize_incidents(None), source_available=False)["incident_count"].isna().all())

    def test_source_without_record_is_zero_and_loss_is_not_set(self):
        runs = pd.DataFrame({"race_id": ["r", "r"], "horse_id": ["h1", "h2"]})
        raw = pd.DataFrame({"race_id": ["r"], "horse_id": ["h1"], "incident_type": ["unknown_type"], "estimated_loss_seconds": [0.5]})
        norm = normalize_incidents(raw)
        self.assertEqual(norm["incident_type"].iloc[0], "other")
        self.assertEqual(norm["phase"].iloc[0], "unknown")
        self.assertTrue(norm["estimated_loss_seconds"].isna().all())  # 固定秒数は採用しない
        feats = incident_features(runs, norm, source_available=True).set_index("horse_id")
        self.assertEqual(feats.loc["h1", "incident_count"], 1)
        self.assertEqual(feats.loc["h2", "incident_count"], 0)

    def test_missing_required_columns_raise(self):
        with self.assertRaises(ValueError):
            normalize_incidents(pd.DataFrame({"race_id": ["r"]}))


if __name__ == "__main__":
    unittest.main()
