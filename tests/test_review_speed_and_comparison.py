import unittest

import numpy as np
import pandas as pd

from raceverse.review.race_time_comparison import (adjusted_gap, aggregate_upper_class, build_time_comparisons,
                                                   comparison_quality)
from raceverse.review.speed_figure import (build_day_groups, day_key, day_variant_excluding, horse_speed_figures,
                                           predictive_variants, race_level_features, race_reference_table, shrunk_median,
                                           walk_forward_reference)
from raceverse.review.validation import future_invariance_check
from review_fixtures import make_review_data

FIRST_MONTH = pd.Timestamp("2023-07-01")


class SpecExampleTest(unittest.TestCase):
    """仕様4.3-F: 土曜1勝 1:58.6 / 日曜3勝 1:59.0、日曜は0.2秒速い馬場。"""

    def test_hand_calculation(self):
        raw = 119.0 - 118.6
        self.assertAlmostEqual(raw, 0.40, places=9)
        # variant_s<0 は時計が出やすい馬場。補正は T_norm = T_raw - variant_s
        self.assertAlmostEqual(adjusted_gap(118.6, 119.0, 0.0, -0.2), 0.60, places=9)

    def test_no_variant_difference_keeps_raw_gap(self):
        self.assertAlmostEqual(adjusted_gap(118.6, 119.0, -0.2, -0.2), 0.40, places=9)

    def test_slow_track_for_target_reduces_edge(self):
        # 対象側が時計の掛かる馬場(+0.3)で出した 118.6 は、標準馬場なら 118.3 → 差は拡大
        self.assertAlmostEqual(adjusted_gap(118.6, 119.0, 0.3, 0.0), 0.70, places=9)

    def test_quality_decreases_with_uncertainty_and_distance(self):
        self.assertGreater(comparison_quality("A0", 0.1, True, 0), comparison_quality("A0", 0.5, True, 0))
        self.assertGreater(comparison_quality("A0", 0.1, True, 0), comparison_quality("A2", 0.1, True, 20))
        self.assertGreater(comparison_quality("A1", 0.1, True, 1), comparison_quality("A1", 0.1, False, 1))


def _two_class_week():
    rows = []
    specs = [("S1", "2026-10-10", "class1", 118.6), ("S3", "2026-10-11", "class3", 119.0), ("OTHER", "2026-10-11", "class3", 119.0)]
    for race_id, date, label, win in specs:
        rows.append({
            "race_id": race_id, "date": pd.Timestamp(date), "track": "05", "surface": "turf",
            "distance_m": 2000 if race_id != "OTHER" else 2400, "track_cd": "11", "course_kubun": "A", "meet_id": "2026-05-04",
            "class_label": label, "class_rank": {"class1": 2.0, "class3": 4.0}[label], "win_time_sec": win,
            "going": 1, "is_graded": False, "age_cond": "3up"})
    races = pd.DataFrame(rows)
    ref = pd.DataFrame({"race_id": races["race_id"], "ref_time_class_s": 119.0})
    lap = pd.DataFrame({"race_id": races["race_id"], "early_pace_z": 0.0, "late_pace_z": 0.0, "mid_relaxation_mps": 0.0})
    return races, ref, lap


class PairComparisonTest(unittest.TestCase):
    def test_same_weekend_pair_and_scope(self):
        races, ref, lap = _two_class_week()
        # 同日の他レースが無い想定: 残差は空 → 馬場差NaN → 補正差はNULL、実測差は観測事実として出る
        groups = build_day_groups(races, np.full(len(races), np.nan))
        cmp = build_time_comparisons(races, ref, lap, groups, "t")
        self.assertEqual(len(cmp), 1)  # 距離違い(OTHER 2400)は比較しない
        row = cmp.iloc[0]
        self.assertEqual((row["target_race_id"], row["comparison_race_id"]), ("S1", "S3"))
        self.assertEqual((row["comparison_scope"], row["condition_match_level"], row["days_apart"]), ("same_weekend", "A1", 1))
        self.assertAlmostEqual(row["raw_gap_s"], 0.40, places=6)
        self.assertEqual(row["beat_higher_class_time"], 1)
        self.assertTrue(np.isnan(row["adjusted_gap_s"]))

    def test_variant_excludes_both_races(self):
        races, ref, lap = _two_class_week()
        extra = pd.concat([races, races.iloc[[1]].assign(race_id="S3b", win_time_sec=119.2)], ignore_index=True)
        residual = np.array([0.0, -0.002, 0.0, -0.0016])
        groups = build_day_groups(extra, residual)
        key = day_key(pd.Timestamp("2026-10-11"), "05", "turf")
        v_all, _, n_all = day_variant_excluding(groups, key, ())
        v_ex, _, n_ex = day_variant_excluding(groups, key, ("S3", "S3b"))
        self.assertEqual((n_all, n_ex), (3, 1))
        self.assertNotAlmostEqual(v_all, v_ex)

    def test_no_candidate_gives_empty_aggregate(self):
        races, ref, lap = _two_class_week()
        only = races.iloc[[2]]
        cmp = build_time_comparisons(only, ref.iloc[[2]], lap.iloc[[2]], build_day_groups(only, np.array([0.0])), "t")
        self.assertTrue(cmp.empty)
        self.assertTrue(aggregate_upper_class(cmp).empty)

    def test_slow_pace_upper_class_is_recorded_not_judged(self):
        races, ref, lap = _two_class_week()
        groups = build_day_groups(races, np.full(len(races), np.nan))
        cmp = build_time_comparisons(races, ref, lap.assign(early_pace_z=[0.0, -2.0, 0.0]), groups, "t")
        self.assertIn('"graded_involved": false', cmp.iloc[0]["provenance_json"])
        self.assertIn("-2.0", cmp.iloc[0]["provenance_json"])  # 上級戦が超スローだったことを根拠として併記


class ShrinkageTest(unittest.TestCase):
    def test_few_samples_shrink_toward_zero(self):
        few, _, n1 = shrunk_median(np.array([0.01]))
        many, _, n9 = shrunk_median(np.full(9, 0.01))
        self.assertLess(abs(few), abs(many))
        self.assertEqual((n1, n9), (1, 9))
        self.assertTrue(np.isnan(shrunk_median(np.array([]))[0]))


class SyntheticPipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = make_review_data(n_months=30, seed=1)
        cls.table = race_reference_table(cls.data.races, FIRST_MONTH)

    def test_reference_only_after_first_month_and_enough_rows(self):
        races = cls_races = self.data.races
        early = self.table[races["date"] < FIRST_MONTH]
        self.assertTrue(early["ref_class_log"].isna().all())
        self.assertTrue(self.table[races["date"] >= pd.Timestamp("2024-06-01")]["ref_class_log"].notna().all())

    def test_faster_time_gives_larger_figure(self):
        runs = self.data.runs
        fig = horse_speed_figures(runs, self.table)
        valid = fig.dropna(subset=["absolute_speed_figure"])
        winners = valid[valid["finish"] == 1]["absolute_speed_figure"].mean()
        others = valid[valid["finish"] >= 8]["absolute_speed_figure"].mean()
        self.assertGreater(winners, others)
        # T_norm = T_raw - variant : 正の馬場差(時計が掛かる日)は補正時計を速くする
        row = valid.iloc[100]
        self.assertAlmostEqual(row["adjusted_time_seconds"], row["raw_time_seconds"] - row["variant_review_s"])
        self.assertAlmostEqual(row["normalized_speed_advantage_s"], row["ref_time_class_s"] - row["adjusted_time_seconds"])
        self.assertAlmostEqual(row["absolute_speed_figure"], row["ref_time_anchor_s"] - row["adjusted_time_seconds"])

    def test_own_time_is_not_used_for_own_variant(self):
        races = self.data.races
        idx = int(np.flatnonzero((races["date"] >= pd.Timestamp("2024-06-01")).to_numpy())[5])
        altered = races.copy()
        altered.loc[idx, "win_time_sec"] = altered.loc[idx, "win_time_sec"] * 1.05
        other = race_reference_table(altered, FIRST_MONTH)
        self.assertAlmostEqual(self.table.loc[idx, "variant_review_log"], other.loc[idx, "variant_review_log"], places=12)
        self.assertAlmostEqual(self.table.loc[idx, "ref_class_log"], other.loc[idx, "ref_class_log"], places=12)

    def test_predictive_variant_ignores_later_races_same_day(self):
        races = self.data.races
        residual = self.table["winner_residual_log"].to_numpy().copy()
        base = predictive_variants(races, residual)
        day = races["date"] == races["date"].iloc[400]
        first_pos = int(races[day].sort_values("post_time").index[0])
        last_pos = int(races[day & (races["track"] == "05") & (races["surface"] == races.loc[first_pos, "surface"])].sort_values("post_time").index[-1])
        altered = residual.copy()
        altered[last_pos] += 0.05  # 最終レースの残差を壊しても、それより前のレースの予測用馬場差は変わらない
        again = predictive_variants(races, altered)
        earlier = races[day & (races["post_time"] < races.loc[last_pos, "post_time"])].index
        np.testing.assert_allclose(base.loc[earlier, "variant_pre_log"].to_numpy(), again.loc[earlier, "variant_pre_log"].to_numpy(), equal_nan=True)

    def test_race_level_features_nulls_for_small_fields(self):
        fig = horse_speed_figures(self.data.runs, self.table)
        small = fig[fig["race_id"] == fig["race_id"].iloc[2000]].head(4).copy()
        levels = race_level_features(small, self.table)
        self.assertTrue(np.isnan(levels["race_top5_absolute_speed_median"].iloc[0]))
        self.assertTrue(levels["race_level_above_class_probability"].isna().all())


class FutureInvarianceTest(unittest.TestCase):
    def test_reference_table_has_no_future_dependence(self):
        data = make_review_data(n_months=30, seed=2)
        cutoff = pd.Timestamp("2024-09-01")

        def compute(races):
            table = race_reference_table(races, FIRST_MONTH)
            return table[["race_id", "ref_class_log", "ref_anchor_log", "variant_review_log", "variant_pre_log", "sigma_log"]]

        def perturb(future):
            future = future.copy()
            future["win_time_sec"] = future["win_time_sec"] * 1.08
            return future

        result = future_invariance_check(compute, data.races, cutoff, perturb, tol=1e-12)
        self.assertTrue(result["passed"], result["max_abs_diff"])
        self.assertGreater(result["n_past_races"], 100)

    def test_check_detects_leak(self):
        data = make_review_data(n_months=24, seed=3)

        def leaky(races):  # 全期間の平均を使う(リーク)
            return pd.DataFrame({"race_id": races["race_id"], "x": races["win_time_sec"].mean()})

        result = future_invariance_check(leaky, data.races, pd.Timestamp("2024-06-01"),
                                         lambda f: f.assign(win_time_sec=f["win_time_sec"] * 2))
        self.assertFalse(result["passed"])


if __name__ == "__main__":
    unittest.main()
