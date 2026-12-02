import copy
import unittest

import numpy as np
import pandas as pd

from raceverse.review.features import PRODUCTION_COLUMNS, pre_race_features_from_outputs
from raceverse.review.live_features import attach_review_features
from raceverse.review.pipeline import build_review
from review_fixtures import make_review_data

FIRST_MONTH = "2023-07-01"


def _as_upcoming(data, cut):
    """cut 以降のレースの結果を消した出馬表だけの状態にする(未確定の予測対象と同じ形)。"""
    d = copy.deepcopy(data)
    up = (d.races["date"] >= cut).to_numpy()
    ids = set(d.races.loc[up, "race_id"])
    d.races.loc[up, ["win_time_sec", "early_split_sec", "race_last3f_sec"]] = np.nan
    d.races["is_upcoming"] = up
    mask = d.runs["race_id"].isin(ids)
    d.runs.loc[mask, "finish"] = 0
    d.runs.loc[mask, ["time_sec", "last3f_sec"]] = np.nan
    d.runs.loc[mask, ["c1", "c2", "c3", "c4"]] = 0
    d.laps[up] = 0.0
    d.corner_strings = d.corner_strings[~d.corner_strings["race_id"].isin(ids)]
    return d, ids


class LiveFeatureParityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = make_review_data(n_months=30, seed=5)
        cls.cut = cls.data.races["date"].max() - pd.Timedelta(days=1)  # 予測窓は直近の2日
        cls.upcoming, cls.ids = _as_upcoming(cls.data, cls.cut)
        cls.confirmed_features = pre_race_features_from_outputs(build_review(cls.data, FIRST_MONTH), PRODUCTION_COLUMNS)
        cls.live_features = pre_race_features_from_outputs(build_review(cls.upcoming, FIRST_MONTH), PRODUCTION_COLUMNS)

    def test_upcoming_race_features_equal_confirmed_race_features(self):
        runs = self.data.runs
        window = runs[runs["race_id"].isin(self.ids)].sort_values(["horse_id", "date"]).groupby("horse_id").head(1)
        keys = list(zip(window["race_id"], window["horse_id"]))
        self.assertGreater(len(keys), 50)
        a = self.confirmed_features.set_index(["race_id", "horse_id"]).loc[keys, PRODUCTION_COLUMNS].to_numpy(dtype=float)
        b = self.live_features.set_index(["race_id", "horse_id"]).loc[keys, PRODUCTION_COLUMNS].to_numpy(dtype=float)
        np.testing.assert_allclose(a, b, atol=1e-9, equal_nan=True)

    def test_past_rows_are_unchanged_by_adding_upcoming_cards(self):
        past = self.confirmed_features[~self.confirmed_features["race_id"].isin(self.ids)].set_index(["race_id", "horse_id"])
        live = self.live_features.set_index(["race_id", "horse_id"]).loc[past.index]
        np.testing.assert_allclose(past[PRODUCTION_COLUMNS].to_numpy(dtype=float), live[PRODUCTION_COLUMNS].to_numpy(dtype=float),
                                   atol=1e-9, equal_nan=True)

    def test_production_columns_exclude_going_aptitude(self):
        self.assertFalse([c for c in PRODUCTION_COLUMNS if c.startswith("rv_going_apt")])


class AttachTest(unittest.TestCase):
    def setUp(self):
        self.review = pd.DataFrame({"race_id": ["r1", "r1", "r2"], "horse_id": ["a", "b", "a"], "rv_x": [1.0, 2.0, 3.0], "rv_y": [0.1, 0.2, 0.3]})
        self.training = pd.DataFrame({"race_id": ["r1", "r1"], "horse_id": ["a", "b"], "f": [1, 2]})
        self.upcoming = pd.DataFrame({"race_id": ["r2", "r2"], "horse_id": ["a", "zz"], "f": [5, 6]})

    def test_joins_by_race_and_horse_and_keeps_rows(self):
        training, upcoming, columns = attach_review_features(self.training, self.upcoming, self.review, ["rv_x", "rv_y"])
        self.assertEqual(columns, ["rv_x", "rv_y"])
        self.assertEqual(training["rv_x"].tolist(), [1.0, 2.0])
        self.assertEqual(upcoming["rv_x"].iloc[0], 3.0)
        self.assertTrue(np.isnan(upcoming["rv_x"].iloc[1]))  # 回顧側に無い馬はNaN(学習時の補完に任せる)

    def test_raises_when_nothing_joins_for_upcoming(self):
        upcoming = self.upcoming.assign(race_id="no-such-race")
        with self.assertRaises(RuntimeError):
            attach_review_features(self.training, upcoming, self.review, ["rv_x"])

    def test_raises_on_missing_column_and_duplicate_safe(self):
        with self.assertRaises(RuntimeError):
            attach_review_features(self.training, self.upcoming, self.review, ["rv_nope"])
        duplicated = pd.concat([self.review, self.review], ignore_index=True)
        training, upcoming, _ = attach_review_features(self.training, self.upcoming, duplicated, ["rv_x"])
        self.assertEqual((len(training), len(upcoming)), (2, 2))

    def test_existing_columns_are_replaced_not_duplicated(self):
        training = self.training.assign(rv_x=-1.0)
        merged, _, _ = attach_review_features(training, self.upcoming, self.review, ["rv_x"])
        self.assertEqual(merged["rv_x"].tolist(), [1.0, 2.0])
        self.assertEqual(list(merged.columns).count("rv_x"), 1)


if __name__ == "__main__":
    unittest.main()
