import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from raceverse.review.aptitude import (AXES, AptitudeParams, aptitude_snapshot, past_only_slope, pre_race_aptitudes,
                                       prepare_aptitude_inputs)
from raceverse.review.intraday_variant import MIN_RACES, intraday_variants, monthly_going_coefficients
from raceverse.review.pipeline import build_review, save_review
from raceverse.review.race_time_comparison import (aggregate_approx_distance, aggregate_upper_class, approx_adjusted_gap,
                                                   build_approx_distance_comparisons, build_time_comparisons)
from raceverse.review.speed_figure import build_day_groups
from raceverse.review.store import connect
from raceverse.review.weight_adjustment import (MIN_PAIRS, REFERENCE_WEIGHT_KG, consecutive_pairs, monthly_weight_coefficients,
                                                weight_adjustment)
from review_fixtures import make_review_data


def _horse_runs(n_horses=600, n_runs=14, b=-0.0005, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    start = pd.Timestamp("2020-01-04")
    for h in range(n_horses):
        ability = rng.normal(0, 1.0)
        weight = rng.choice([54.0, 55.0, 56.0, 57.0])
        for i in range(n_runs):
            weight = float(np.clip(weight + rng.choice([-2, -1, 0, 0, 1, 2]), 50, 60))
            t_ref = 100.0
            figure = ability + b * (weight - REFERENCE_WEIGHT_KG) * t_ref + rng.normal(0, 0.3)
            rows.append({"horse_id": f"h{h}", "date": start + pd.Timedelta(days=28 * i + int(rng.integers(0, 3))),
                         "weight_carried": weight, "absolute_speed_figure": figure, "ref_time_anchor_s": t_ref})
    return pd.DataFrame(rows)


class WeightAdjustmentTest(unittest.TestCase):
    def test_recovers_known_coefficient_and_sign(self):
        frame = _horse_runs()
        pairs = consecutive_pairs(frame)
        self.assertGreater(len(pairs), MIN_PAIRS)
        coefficients = monthly_weight_coefficients(pairs, frame["date"])
        last = coefficients.dropna(subset=["coef"]).iloc[-1]
        self.assertAlmostEqual(last["coef"], -0.0005, delta=0.00008)
        adjusted = weight_adjustment(frame, coefficients).join(frame[["date"]])
        heavy = adjusted[(adjusted["weight_carried_kg"] >= 57) & adjusted["weight_adjustment_s"].notna()]
        light = adjusted[(adjusted["weight_carried_kg"] <= 53) & adjusted["weight_adjustment_s"].notna()]
        self.assertTrue((heavy["weight_adjustment_s"] > 0).all())  # 重い馬ほど指数を加算
        self.assertTrue((light["weight_adjustment_s"] < 0).all())

    def test_early_months_are_unestimated_and_fall_back_to_raw_figure(self):
        frame = _horse_runs()
        coefficients = monthly_weight_coefficients(consecutive_pairs(frame), frame["date"])
        self.assertTrue(np.isnan(coefficients.iloc[0]["coef"]))
        adjusted = weight_adjustment(frame, coefficients)
        missing = adjusted["weight_adjustment_s"].isna()
        self.assertTrue(missing.any())
        np.testing.assert_allclose(adjusted.loc[missing, "absolute_speed_figure_w55"], frame.loc[missing, "absolute_speed_figure"])

    def test_future_pairs_do_not_change_past_coefficients(self):
        frame = _horse_runs()
        base = monthly_weight_coefficients(consecutive_pairs(frame), frame["date"])
        altered = frame.copy()
        late = altered["date"] >= pd.Timestamp("2021-06-01")
        altered.loc[late, "absolute_speed_figure"] += np.random.default_rng(1).normal(0, 5, late.sum())
        again = monthly_weight_coefficients(consecutive_pairs(altered), altered["date"])
        cutoff = pd.Timestamp("2021-06-01")
        np.testing.assert_allclose(base[base["month"] <= cutoff]["coef"].to_numpy(), again[again["month"] <= cutoff]["coef"].to_numpy(),
                                   equal_nan=True)

    def test_non_negative_coefficient_is_rejected(self):
        frame = _horse_runs(b=0.0005)
        coefficients = monthly_weight_coefficients(consecutive_pairs(frame), frame["date"])
        self.assertTrue(coefficients["coef"].isna().all())


def _going_races(n_days=700, seed=0, c_turf=0.003):
    rng = np.random.default_rng(seed)
    rows = []
    start = pd.Timestamp("2021-01-02")
    for d in range(n_days):
        date = start + pd.Timedelta(days=3 * d)
        base_going = int(rng.integers(1, 4))
        for r in range(1, 5):
            going = int(np.clip(base_going + rng.choice([0, 0, 1]), 1, 4))
            resid = rng.normal(0, 0.004) + c_turf * (going - 2)
            rows.append({"race_id": f"{d}-{r}", "date": date, "track": "05", "surface": "turf", "going": going, "resid": resid})
    races = pd.DataFrame(rows)
    return races, races["resid"].to_numpy()


class IntradayVariantTest(unittest.TestCase):
    def test_recovers_going_coefficient_and_needs_enough_races(self):
        races, resid = _going_races()
        coefficients = monthly_going_coefficients(races, resid)
        first = coefficients[coefficients["month"] == coefficients["month"].min()].iloc[0]
        self.assertTrue(np.isnan(first["coef"]))
        late = coefficients.dropna(subset=["coef"]).iloc[-1]
        self.assertGreater(late["n_races"], MIN_RACES)
        self.assertAlmostEqual(late["coef"], 0.003, delta=0.001)

    def test_component_is_relative_to_other_races_and_signed_by_going(self):
        races, resid = _going_races()
        ref = pd.DataFrame({"race_id": races["race_id"], "ref_time_class_s": 100.0})
        out = intraday_variants(races, ref, resid)
        recent = races["date"] >= pd.Timestamp("2022-09-01")
        day_mixed = races.groupby("date")["going"].transform("nunique") > 1
        worse = out[recent & day_mixed & (races["going"] == races.groupby("date")["going"].transform("max"))]
        self.assertTrue((worse["track_variant_time_s"].dropna() > 0).all())  # その日の中で馬場が悪い方は時計が掛かる
        uniform = out[recent & ~day_mixed]
        np.testing.assert_allclose(uniform["track_variant_time_s"].dropna(), 0.0, atol=1e-9)

    def test_future_days_do_not_change_past_coefficients(self):
        races, resid = _going_races()
        base = monthly_going_coefficients(races, resid)
        altered = resid.copy()
        late = (races["date"] >= pd.Timestamp("2022-06-01")).to_numpy()
        altered[late] += np.random.default_rng(2).normal(0, 0.05, late.sum())
        again = monthly_going_coefficients(races, altered)
        cutoff = pd.Timestamp("2022-06-01")
        np.testing.assert_allclose(base[base["month"] <= cutoff]["coef"].to_numpy(), again[again["month"] <= cutoff]["coef"].to_numpy(),
                                   equal_nan=True)


def _aptitude_frame(n_horses=60, n_runs=18, seed=0, strong_horses=("h0",)):
    """h0 は early_pace_z が高いほど期待を超える。他は無関係。全馬 同じ日程のレースに出る(race_id は日付ごとに1つ)。"""
    rng = np.random.default_rng(seed)
    dates = [pd.Timestamp("2020-01-05") + pd.Timedelta(days=14 * i) for i in range(n_runs)]
    race_features = {}
    for i, date in enumerate(dates):
        race_features[i] = {"early_pace_z": rng.normal(0, 1), "late_reacceleration_mps": rng.normal(0, 1),
                            "long_spurt_m": rng.normal(0, 1), "late_deceleration_mps": rng.normal(0, 1), "pace_variability": rng.normal(0, 1)}
    rows = []
    for h in range(n_horses):
        for i, date in enumerate(dates):
            x = race_features[i]["early_pace_z"]
            y = rng.normal(0, 0.5) + (1.5 * x if f"h{h}" in strong_horses else 0.0)
            rows.append({"race_id": f"r{i}", "horse_id": f"h{h}", "date": date, "absolute_speed_figure": y + 1.0,
                         "base_ability_seconds": 1.0, "distance_m": 1200 if i % 2 else 2000, "surface": "turf", "going": 1 + (i % 2),
                         **race_features[i]})
    return pd.DataFrame(rows)


class AptitudeTest(unittest.TestCase):
    def setUp(self):
        import raceverse.review.aptitude as module
        self.module = module
        self._saved = (module.MIN_STANDARDIZE_RACES, module.MIN_SLOPE_RUNS)
        module.MIN_STANDARDIZE_RACES = 3
        module.MIN_SLOPE_RUNS = 50
        self.params = AptitudeParams(axis_params={a: (3.0, 365.0) for a in AXES})

    def tearDown(self):
        self.module.MIN_STANDARDIZE_RACES, self.module.MIN_SLOPE_RUNS = self._saved

    def test_horse_specific_response_is_learned_and_others_stay_near_zero(self):
        inputs = prepare_aptitude_inputs(_aptitude_frame())
        apt = pre_race_aptitudes(inputs, self.params)
        last = apt.merge(inputs[["race_id", "horse_id", "date"]], on=["race_id", "horse_id"]).sort_values("date").groupby("horse_id").tail(1)
        strong = last[last["horse_id"] == "h0"]["early_pace_tolerance"].iloc[0]
        others = last[last["horse_id"] != "h0"]["early_pace_tolerance"]
        self.assertGreater(strong, 0.5)
        self.assertGreater(strong, others.abs().max())
        self.assertLess(others.abs().mean(), 0.2)

    def test_first_run_has_prior_value_and_no_json(self):
        inputs = prepare_aptitude_inputs(_aptitude_frame())
        apt = pre_race_aptitudes(inputs, self.params).merge(inputs[["race_id", "horse_id", "date"]], on=["race_id", "horse_id"])
        first = apt[apt["date"] == apt["date"].min()]
        self.assertTrue((first[list(AXES)] == 0.0).all().all())
        self.assertTrue(first["distance_aptitude_json"].isna().all() and first["going_aptitude_json"].isna().all())

    def test_future_runs_do_not_change_earlier_values(self):
        frame = _aptitude_frame()
        base = pre_race_aptitudes(prepare_aptitude_inputs(frame), self.params)
        altered = frame.copy()
        cut = pd.Timestamp("2020-07-01")
        late = altered["date"] >= cut
        altered.loc[late, "absolute_speed_figure"] += 3.0
        altered.loc[late, "early_pace_z"] += 2.0
        again = pre_race_aptitudes(prepare_aptitude_inputs(altered), self.params)
        dates = frame.drop_duplicates("race_id").set_index("race_id")["date"]
        keys = ["race_id", "horse_id"]
        a, b = base.set_index(keys), again.set_index(keys)
        early = a.index.get_level_values(0).map(dates) <= cut
        for axis in AXES:
            np.testing.assert_allclose(a.loc[early, axis].to_numpy(), b.loc[early, axis].to_numpy(), atol=1e-9)
        self.assertTrue((a.loc[early, "distance_aptitude_json"].fillna("") == b.loc[early, "distance_aptitude_json"].fillna("")).all())

    def test_same_day_runs_are_not_used(self):
        frame = _aptitude_frame()
        extra = frame[frame["horse_id"] == "h0"].iloc[[3]].assign(race_id="r3b", absolute_speed_figure=50.0)
        inputs = prepare_aptitude_inputs(pd.concat([frame, extra], ignore_index=True))
        apt = pre_race_aptitudes(inputs, self.params).set_index(["race_id", "horse_id"])
        np.testing.assert_allclose(apt.loc[("r3", "h0"), list(AXES)].to_numpy(dtype=float), apt.loc[("r3b", "h0"), list(AXES)].to_numpy(dtype=float))

    def test_distance_json_only_has_bands_with_history_and_snapshot_excludes_as_of(self):
        inputs = prepare_aptitude_inputs(_aptitude_frame())
        apt = pre_race_aptitudes(inputs, self.params).merge(inputs[["race_id", "horse_id", "date"]], on=["race_id", "horse_id"])
        row = apt[(apt["horse_id"] == "h1")].sort_values("date").iloc[3]
        import json
        self.assertEqual(set(json.loads(row["distance_aptitude_json"])), {"sprint", "middle"})
        self.assertEqual(set(json.loads(row["going_aptitude_json"])), {"turf_firm", "turf_wet"})
        as_of = inputs["date"].min() + pd.Timedelta(days=30)
        snapshot = aptitude_snapshot(inputs, as_of, self.params).set_index("horse_id")
        self.assertEqual(len(snapshot), inputs["horse_id"].nunique())
        before = inputs[inputs["date"] < as_of]
        self.assertEqual(before["date"].nunique(), 3)
        row = snapshot.loc["h1"]
        self.assertTrue(row["distance_aptitude_json"])

    def test_past_only_slope_ignores_current_and_future_months(self):
        month = pd.Series(pd.date_range("2021-01-15", periods=6, freq="MS") + pd.Timedelta(days=14))
        x = np.ones(6)
        slope = past_only_slope(month, x, np.array([1.0, 1.0, 1.0, 1.0, 1.0, 100.0]), min_runs=3)
        self.assertTrue(np.isnan(slope[:3]).all())
        self.assertAlmostEqual(slope[3], 1.0)
        self.assertAlmostEqual(slope[4], 1.0)
        self.assertAlmostEqual(slope[5], 1.0)


def _two_distance_week():
    specs = [("T1", "2026-10-10", "class1", 1600, 96.0, 100.0), ("U1", "2026-10-10", "class3", 2000, 119.0, 124.0),
             ("U2", "2026-10-10", "class3", 2400, 148.0, 150.0), ("D1", "2026-10-10", "class3", 1600, 97.0, 100.0)]
    rows = []
    for race_id, date, label, distance, win, anchor in specs:
        rows.append({
            "race_id": race_id, "date": pd.Timestamp(date), "track": "05", "surface": "turf", "distance_m": distance, "track_cd": "11",
            "course_kubun": "A", "meet_id": "2026-05-04", "class_label": label, "class_rank": {"class1": 2.0, "class3": 4.0}[label],
            "win_time_sec": win, "going": 1, "is_graded": False, "age_cond": "3up"})
    races = pd.DataFrame(rows)
    ref = pd.DataFrame({"race_id": races["race_id"], "ref_time_class_s": 100.0, "ref_time_anchor_s": [100.0, 124.0, 150.0, 100.0]})
    lap = pd.DataFrame({"race_id": races["race_id"], "early_pace_z": 0.0, "late_pace_z": 0.0, "mid_relaxation_mps": 0.0})
    return races, ref, lap


class ApproxDistanceTest(unittest.TestCase):
    def test_hand_calculation(self):
        # 比較先 2000m 119.0秒(馬場差 0)を 1600m へ換算: 119.0 * 100/124 = 95.968。対象 1600m 96.0秒 → 差 -0.032
        self.assertAlmostEqual(approx_adjusted_gap(96.0, 119.0, 0.0, 0.0, 100.0, 124.0), 119.0 * 100.0 / 124.0 - 96.0, places=9)

    def test_variant_is_removed_before_conversion(self):
        gap = approx_adjusted_gap(96.0, 120.0, 0.0, 1.0, 100.0, 124.0)  # 比較先は1秒時計の掛かる馬場
        self.assertAlmostEqual(gap, 119.0 * 100.0 / 124.0 - 96.0, places=9)

    def test_pairs_distance_limit_and_exact_condition_pairs_unchanged(self):
        races, ref, lap = _two_distance_week()
        groups = build_day_groups(races, np.array([0.0, 0.001, 0.002, 0.003]))
        approx = build_approx_distance_comparisons(races, ref, lap, groups, "t")
        pairs = set(zip(approx["target_race_id"], approx["comparison_race_id"]))
        self.assertIn(("T1", "U1"), pairs)       # 1600 → 2000(差400)
        self.assertNotIn(("T1", "U2"), pairs)    # 差800は対象外
        self.assertNotIn(("T1", "D1"), pairs)    # 同距離は A0〜A2 の担当
        self.assertTrue((approx["condition_match_level"] == "A3").all())
        self.assertTrue(approx["raw_gap_s"].isna().all())  # 異距離の実測時計差は定義しない
        self.assertTrue(approx["beat_higher_class_time"].isna().all())
        exact = build_time_comparisons(races, ref[["race_id", "ref_time_class_s"]], lap, groups, "t")
        self.assertEqual(set(zip(exact["target_race_id"], exact["comparison_race_id"])), {("T1", "D1")})

    def test_quality_drops_with_distance_and_aggregates_are_separate(self):
        races, ref, lap = _two_distance_week()
        groups = build_day_groups(races, np.array([0.0, 0.001, 0.002, 0.003]))
        approx = build_approx_distance_comparisons(races, ref, lap, groups, "t")
        exact = build_time_comparisons(races, ref[["race_id", "ref_time_class_s"]], lap, groups, "t")
        self.assertLess(approx["comparison_quality"].max(), exact["comparison_quality"].min())
        both = pd.concat([exact, approx], ignore_index=True)
        main = aggregate_upper_class(both).set_index("race_id")
        self.assertEqual(main.loc["T1", "upper_class_comparison_count"], 1)  # A3 は既存列に混ぜない
        extra = aggregate_approx_distance(both).set_index("race_id")
        self.assertEqual(extra.loc["T1", "approx_distance_comparison_count"], 1)
        self.assertTrue(aggregate_approx_distance(exact).empty)

    def test_different_surface_is_not_paired(self):
        races, ref, lap = _two_distance_week()
        races.loc[races["race_id"] == "U1", "surface"] = "dirt"
        groups = build_day_groups(races, np.zeros(len(races)))
        approx = build_approx_distance_comparisons(races, ref, lap, groups, "t")
        self.assertTrue(approx.empty)


class PipelineIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = make_review_data(n_months=30, seed=5)
        cls.out = build_review(cls.data, first_figure_month="2023-07-01")

    def test_new_columns_exist_and_existing_figure_is_unchanged(self):
        horse = self.out.horse_features
        for column in ("weight_carried_kg", "weight_adjustment_s", "absolute_speed_figure_w55"):
            self.assertIn(column, horse.columns)
        np.testing.assert_allclose(horse["performance_seconds"].fillna(-999), horse["absolute_speed_figure"].fillna(-999))
        self.assertIn("track_variant_time_s", self.out.race_features.columns)
        self.assertIn("approx_distance_comparison_count", self.out.race_features.columns)
        for axis in AXES:
            self.assertIn(axis, self.out.pre_race_profiles.columns)
        self.assertIn("distance_aptitude_json", self.out.pre_race_profiles.columns)

    def test_a3_rows_are_labelled(self):
        cmp = self.out.comparisons
        a3 = cmp[cmp["condition_match_level"] == "A3"]
        self.assertGreater(len(a3), 0)
        self.assertTrue(a3["raw_gap_s"].isna().all())

    def test_save_migrates_old_db_and_snapshot_has_aptitude_columns(self):
        import sqlite3
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "old.db"
            old = sqlite3.connect(db)
            old.execute("CREATE TABLE review_horse_pre_race_profiles (race_id TEXT, horse_id TEXT, model_version TEXT, "
                        "base_ability_seconds REAL, PRIMARY KEY (race_id, horse_id, model_version))")
            old.commit()
            old.close()
            connection = connect(db)
            columns = {r[1] for r in connection.execute("PRAGMA table_info(review_horse_pre_race_profiles)")}
            connection.close()
            self.assertIn("early_pace_tolerance", columns)
            self.assertIn("going_aptitude_json", columns)
            save_review(self.out, db, snapshot_as_of=pd.Timestamp("2025-07-01"), first_figure_month="2023-07-01")
            connection = sqlite3.connect(db)
            snapshot = pd.read_sql_query("SELECT * FROM review_horse_profile_snapshots", connection)
            connection.close()
            self.assertGreater(len(snapshot), 0)
            self.assertIn("early_pace_tolerance", snapshot.columns)
            self.assertTrue(snapshot["early_pace_tolerance"].notna().any())


if __name__ == "__main__":
    unittest.main()
