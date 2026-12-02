import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from raceverse.review import horse_db
from raceverse.review.cli import main as cli_main
from raceverse.review.features import ALL_COLUMNS, PRE_RACE_COLUMNS, V2_COLUMNS, _lookup, build_pre_race_features
from raceverse.review.pipeline import build_review, save_review
from review_fixtures import make_review_data

FIRST_MONTH = "2023-07-01"
AS_OF = pd.Timestamp("2025-07-01")


class LookupTest(unittest.TestCase):
    def test_picks_today_band_and_defaults_to_zero(self):
        text = json.dumps({"sprint": {"aptitude": 0.4, "n": 3.0}, "mile": {"aptitude": -0.2, "n": 1.0}})
        value, weight = _lookup(np.array([text, None, text, text], dtype=object), np.array([0, 0, 1, 3]), ("sprint", "mile", "middle", "long"))
        np.testing.assert_allclose(value, [0.4, 0.0, -0.2, 0.0])  # 履歴の無い区分・履歴の無い馬は0(= 平均)
        np.testing.assert_allclose(weight, [3.0, 0.0, 1.0, 0.0])

    def test_unknown_band_index_is_ignored(self):
        value, _ = _lookup(np.array(['{"sprint": {"aptitude": 1.0, "n": 1.0}}'], dtype=object), np.array([-1]), ("sprint",))
        self.assertEqual(value[0], 0.0)


class FeatureAndHorseDbTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.db = Path(cls.tmp.name) / "review.db"
        cls.data = make_review_data(n_months=30, seed=5)
        cls.out = build_review(cls.data, first_figure_month=FIRST_MONTH)
        save_review(cls.out, cls.db, snapshot_as_of=AS_OF, first_figure_month=FIRST_MONTH)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_v1_columns_are_unchanged_by_default(self):
        features = build_pre_race_features(self.db)
        self.assertEqual(list(features.columns), ["race_id", "horse_id"] + PRE_RACE_COLUMNS)

    def test_v2_columns_have_no_same_race_information(self):
        features = build_pre_race_features(self.db, columns=ALL_COLUMNS)
        self.assertEqual(list(features.columns), ["race_id", "horse_id"] + ALL_COLUMNS)
        # 各馬の初出走の前に履歴由来の特徴は存在しない(過去走ゼロ)
        first = self.out.data.runs.sort_values(["horse_id", "date", "race_id"]).groupby("horse_id").head(1)[["race_id", "horse_id"]]
        merged = first.merge(features, on=["race_id", "horse_id"])
        for column in ("rv_last1_abs_fig_w55", "rv_mean3_abs_fig_w55", "rv_last1_weight_adj"):
            self.assertTrue(merged[column].isna().all(), column)
        self.assertTrue((merged["rv_dist_apt"] == 0).all() and (merged["rv_going_apt_n"] == 0).all())

    def test_altering_same_race_result_does_not_change_its_features(self):
        data = make_review_data(n_months=30, seed=5)
        race_id = data.runs["race_id"].iloc[-30]
        data.runs.loc[data.runs["race_id"] == race_id, "time_sec"] += 5.0
        altered = build_review(data, first_figure_month=FIRST_MONTH)
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "altered.db"
            save_review(altered, db, snapshot_as_of=AS_OF, first_figure_month=FIRST_MONTH)
            a = build_pre_race_features(self.db, columns=ALL_COLUMNS).set_index(["race_id", "horse_id"])
            b = build_pre_race_features(db, columns=ALL_COLUMNS).set_index(["race_id", "horse_id"])
        rows = a.index.get_level_values(0) == race_id
        # 同じレース自身の結果を壊しても、そのレースの事前特徴は変わらない(今走の weight_adj_today は結果に依存しない)
        np.testing.assert_allclose(a.loc[rows].to_numpy(dtype=float), b.loc[rows].to_numpy(dtype=float), equal_nan=True)

    def test_horse_db_has_one_row_per_horse_before_as_of(self):
        connection = sqlite3.connect(self.db)
        frame = pd.read_sql_query("SELECT * FROM review_horse_ability_db", connection)
        connection.close()
        runs = self.out.data.runs
        before = runs[runs["date"] < AS_OF]
        self.assertEqual(len(frame), before["horse_id"].nunique())
        self.assertEqual(frame["horse_id"].nunique(), len(frame))
        self.assertTrue((frame["as_of_date"] == "2025-07-01").all())
        self.assertTrue((pd.to_datetime(frame["last_race_date"]) < AS_OF).all())
        counts = before.groupby("horse_id").size()
        self.assertTrue((frame.set_index("horse_id")["n_runs"] == counts.reindex(frame["horse_id"]).to_numpy()).all())
        self.assertTrue(frame["ability_percentile"].dropna().between(0, 100).all())
        self.assertTrue(frame["profile_confidence"].dropna().between(0, 1).all())

    def test_horse_db_ignores_runs_on_or_after_as_of(self):
        as_of = pd.Timestamp("2024-07-01")
        runs = self.out.data.runs
        self.assertTrue((runs["date"] >= as_of).any())
        base = horse_db.build_horse_ability_db(runs, self.out.horse_features, self.out.data.races, self.out.aptitude_inputs,
                                               as_of, "t").set_index("horse_id")
        features = self.out.horse_features.copy()
        late_races = runs.loc[runs["date"] >= as_of, "race_id"]
        features.loc[features["race_id"].isin(late_races), ["absolute_speed_figure", "absolute_speed_figure_w55"]] = 50.0
        changed = horse_db.build_horse_ability_db(runs, features, self.out.data.races, self.out.aptitude_inputs, as_of, "t").set_index("horse_id")
        self.assertEqual(set(base.index), set(changed.index))
        np.testing.assert_allclose(base["base_ability_w55_seconds"].to_numpy(dtype=float), changed["base_ability_w55_seconds"].to_numpy(dtype=float), equal_nan=True)
        self.assertTrue((pd.to_datetime(base["last_race_date"]) < as_of).all())

    def test_search_top_card_and_json_roundtrip(self):
        top = horse_db.top_horses(self.db, limit=5, active_only=False, min_runs=3)
        self.assertGreater(len(top), 0)
        self.assertTrue(top["base_ability_w55_seconds"].is_monotonic_decreasing)
        found = horse_db.search_horses(top["horse_name"].iloc[0], self.db)
        self.assertIn(top["horse_id"].iloc[0], set(found["horse_id"]))
        card = horse_db.horse_card(top["horse_id"].iloc[0], self.db)
        self.assertLessEqual(len(card["recent_runs"]), 5)
        self.assertTrue(all(r["race_id"] and r["date"] < "2025-07-01" for r in card["recent_runs"]))
        with self.assertRaises(KeyError):
            horse_db.horse_card("no-such-horse", self.db)

    def test_cli_export_writes_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv = Path(tmp) / "db.csv"
            cli_main(["--out-db", str(self.db), "horse-db", "export", "--csv", str(csv)])
            frame = pd.read_csv(csv)
            self.assertGreater(len(frame), 0)
            self.assertIn("base_ability_w55_seconds", frame.columns)
            self.assertTrue(frame["base_ability_w55_seconds"].dropna().is_monotonic_decreasing)

    def test_v2_column_list_is_consistent(self):
        self.assertEqual(len(set(ALL_COLUMNS)), len(ALL_COLUMNS))
        self.assertTrue(set(V2_COLUMNS).isdisjoint(PRE_RACE_COLUMNS))


if __name__ == "__main__":
    unittest.main()
