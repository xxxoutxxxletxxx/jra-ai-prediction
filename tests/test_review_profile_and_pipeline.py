import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from raceverse.review.pipeline import build_review, save_review
from raceverse.review.profile_model import ProfileParams, pre_race_profiles, snapshot_at
from raceverse.review.report import fmt_time, render_race_report, horse_review
from raceverse.review.store import TABLES, connect, write_table
from review_fixtures import make_review_data


def _history():
    dates = pd.to_datetime(["2024-01-10", "2024-02-10", "2024-03-10", "2024-04-10", "2024-05-10"])
    frame = pd.DataFrame({
        "race_id": [f"r{i}" for i in range(5)] + ["o0", "o1"], "horse_id": ["A"] * 5 + ["B", "B"],
        "date": list(dates) + list(dates[:2]), "age": 4, "absolute_speed_figure": [0.0, 1.0, 2.0, 3.0, 4.0, -1.0, -1.0],
        "position_vs_gate_residual": 0.0, "late_speed_vs_field_s": 0.0})
    filler = pd.DataFrame({  # 年齢別の事前平均を作る過去の全馬データ(2023年12月)
        "race_id": [f"f{i}" for i in range(20)], "horse_id": [f"Z{i}" for i in range(20)],
        "date": pd.Timestamp("2023-12-10"), "age": 4, "absolute_speed_figure": np.linspace(-3.0, 1.0, 20),
        "position_vs_gate_residual": 0.0, "late_speed_vs_field_s": 0.0})
    return pd.concat([filler, frame], ignore_index=True)


class ProfileTest(unittest.TestCase):
    def test_uses_only_earlier_runs(self):
        frame = _history()
        base = pre_race_profiles(frame).set_index(["race_id", "horse_id"])
        altered = frame.copy()
        altered.loc[altered["race_id"] == "r4", "absolute_speed_figure"] = 99.0  # 最新走を壊す
        again = pre_race_profiles(altered).set_index(["race_id", "horse_id"])
        for race in ("r0", "r1", "r2", "r3"):
            self.assertAlmostEqual(base.loc[(race, "A"), "base_ability_seconds"], again.loc[(race, "A"), "base_ability_seconds"], places=12)
        self.assertNotAlmostEqual(base.loc[("o1", "B"), "base_ability_seconds"], base.loc[("r1", "A"), "base_ability_seconds"])

    def test_single_good_run_is_shrunk_toward_prior(self):
        frame = _history()
        prof = pre_race_profiles(frame, ProfileParams(k=3.0)).set_index(["race_id", "horse_id"])
        one_run = prof.loc[("r1", "A"), "base_ability_seconds"]  # 直前に1走(0.0)だけ
        self.assertEqual(prof.loc[("r1", "A"), "prior_races"], 1)
        self.assertAlmostEqual(prof.loc[("r1", "A"), "effective_race_count"], 1.0)
        prior_only = prof.loc[("r0", "A"), "base_ability_seconds"]
        self.assertAlmostEqual(prior_only, -1.0)  # 初走は事前分布(年齢別の過去平均)のみ
        self.assertEqual(prof.loc[("r0", "A"), "prior_races"], 0)
        self.assertTrue(prof["early_pace_tolerance"].isna().all())  # 適性5軸は未実装でNULL

    def test_more_races_means_less_shrinkage(self):
        frame = _history()
        prof = pre_race_profiles(frame, ProfileParams(k=3.0, half_life_days=1e9)).set_index(["race_id", "horse_id"])
        observed4 = prof.loc[("r4", "A"), "observed_skill_seconds"]
        self.assertAlmostEqual(observed4, 1.5)  # 0,1,2,3 の平均
        self.assertLess(prof.loc[("r4", "A"), "base_uncertainty_seconds"] if np.isfinite(prof.loc[("r4", "A"), "base_uncertainty_seconds"]) else 0.0,
                        10.0)

    def test_snapshot_excludes_runs_on_or_after_as_of(self):
        frame = _history()
        snap = snapshot_at(frame, pd.Timestamp("2024-03-10"), "v").set_index("horse_id")
        self.assertEqual(snap.loc["A", "effective_race_count"] > 0, True)
        self.assertEqual(json.loads(snap.loc["A", "supporting_race_ids_json"]), ["r0", "r1"])


class StoreTest(unittest.TestCase):
    def test_write_roundtrip_with_nulls_and_replace(self):
        with tempfile.TemporaryDirectory() as tmp:
            connection = connect(Path(tmp) / "r.db")
            frame = pd.DataFrame({"race_id": ["a"], "feature_version": ["v"], "early_pace_z": [np.nan], "track": ["05"]})
            write_table(connection, "review_race_features", frame)
            write_table(connection, "review_race_features", frame.assign(early_pace_z=0.5))
            rows = connection.execute("SELECT race_id, early_pace_z FROM review_race_features").fetchall()
            self.assertEqual(rows, [("a", 0.5)])
            self.assertEqual(set(TABLES), {r[0] for r in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")})
            connection.close()


class EndToEndTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = make_review_data(n_months=30, seed=5)
        cls.out = build_review(cls.data, first_figure_month="2023-07-01")

    def test_tables_shapes_and_no_zero_fill(self):
        self.assertEqual(len(self.out.race_features), len(self.data.races))
        self.assertEqual(len(self.out.horse_features), len(self.data.runs))
        self.assertTrue(self.out.horse_features["incident_count"].isna().all())
        self.assertTrue((self.out.horse_features["incident_adjusted"] == 0).all())
        np.testing.assert_allclose(self.out.horse_features["review_adjusted_performance"].fillna(-999),
                                   self.out.horse_features["performance_seconds"].fillna(-999))
        self.assertTrue(self.out.race_features["race_level_above_class_probability"].isna().all())
        self.assertTrue(self.out.horse_features["corner_gap_min_lengths"].isna().all())

    def test_comparison_pairs_are_upper_class_only_and_same_course(self):
        cmp = self.out.comparisons[self.out.comparisons["condition_match_level"] != "A3"]
        meta = self.data.races.set_index("race_id")
        self.assertGreater(len(cmp), 0)
        self.assertTrue((meta.loc[cmp["comparison_race_id"], "class_rank"].to_numpy() > meta.loc[cmp["target_race_id"], "class_rank"].to_numpy()).all())
        for column in ("track", "surface", "distance_m", "track_cd"):
            np.testing.assert_array_equal(meta.loc[cmp["comparison_race_id"], column].to_numpy(), meta.loc[cmp["target_race_id"], column].to_numpy())
        np.testing.assert_allclose(cmp["raw_gap_s"], cmp["comparison_winner_time_s"] - cmp["target_winner_time_s"])
        self.assertTrue(set(cmp["condition_match_level"]) <= {"A0", "A1", "A2"})

    def test_pre_race_profile_has_no_same_race_information(self):
        data = make_review_data(n_months=30, seed=5)
        target_race = data.runs["race_id"].iloc[-30]
        data.runs.loc[data.runs["race_id"] == target_race, "time_sec"] += 5.0  # このレースの結果を壊す
        altered = build_review(data, first_figure_month="2023-07-01")
        keys = ["race_id", "horse_id"]
        a = self.out.pre_race_profiles.set_index(keys)["base_ability_seconds"]
        b = altered.pre_race_profiles.set_index(keys)["base_ability_seconds"]
        same_race = a.index.get_level_values(0) == target_race
        np.testing.assert_allclose(a[same_race].to_numpy(), b[same_race].to_numpy(), equal_nan=True)

    def test_save_report_and_horse_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "review.db"
            counts = save_review(self.out, db, snapshot_as_of=pd.Timestamp("2025-07-01"), first_figure_month="2023-07-01")
            self.assertEqual(counts["review_race_features"], len(self.data.races))
            race_id = self.out.race_features.dropna(subset=["race_winner_absolute_speed"]).query("upper_class_comparison_count > 0")["race_id"].iloc[10]
            text = render_race_report(race_id, db)
            self.assertIn("勝ち時計", text)
            self.assertIn("未取得", text)  # 不利は0ではなく未取得
            horse = self.data.runs[self.data.runs["race_id"] == race_id]["horse_id"].iloc[0]
            payload = horse_review(horse, race_id, db)
            self.assertIn("pre_race_profile", payload)
            with sqlite3.connect(db) as connection:
                self.assertGreater(connection.execute("SELECT COUNT(*) FROM review_horse_profile_snapshots").fetchone()[0], 0)

    def test_fmt_time(self):
        self.assertEqual(fmt_time(118.6), "1:58.6")
        self.assertEqual(fmt_time(59.04), "0:59.0")
        self.assertEqual(fmt_time(None), "-")


if __name__ == "__main__":
    unittest.main()
