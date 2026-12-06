from __future__ import annotations

import csv
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import ranker_production_predict as production
from src import ranker_walk_forward_backtest as walk_forward
from src.backtest import (
    RANKER_EXCLUDED_LOW_USE_FEATURES,
    RANKER_MARGIN_CORRECTION_FEATURES,
    RANKER_MARGIN_CORRECTION_FEATURE_COUNT,
    RANKER_ORIGINAL_86_FEATURES,
    build_v1_features,
)


class ForecastParityTest(unittest.TestCase):

def test_grade_model_config_uses_exact_strict_asof_ablation_features(self) -> None:
        config_path = Path(__file__).resolve().parents[1] / "configs" / "grade_model_overrides_20261206.json"
        models = production._load_grade_model_features(config_path)

        self.assertEqual({grade: model for grade, (model, _) in models.items()}, {
            "g1": "B19",
            "g3": "B10",
        })
        self.assertEqual({grade: len(features) for grade, (_, features) in models.items()}, {
            "g1": 89,
            "g3": 110,
        })

def test_prediction_features_exclude_results_from_prediction_window(self) -> None:
        rows = [
            {"id": "history", "race": "history", "date": date(2026, 12, 5), "done": True},
            {"id": "same-day-result", "race": "finished", "date": date(2026, 12, 6), "done": True},
            {"id": "finished-race-sibling", "race": "finished", "date": date(2026, 12, 6), "done": False},
            {"id": "future", "race": "future", "date": date(2026, 12, 6), "done": False},
        ]
        with patch.object(
            production, "valid_result", side_effect=lambda row: row["done"]
        ), patch.object(
            production, "race_key", side_effect=lambda row: row["race"]
        ):
            available = production._prediction_feature_rows(
                rows, pd.Timestamp("2026-12-06")
            )

        self.assertEqual([row["id"] for row in available], ["history", "future"])

def test_grade_config_routes_official_class_groups_to_exact_feature_sets(self) -> None:
        columns = ["default_feature", "b19_feature", "b10_feature"]
        training = pd.DataFrame({
            "date": pd.to_datetime(["2026-12-05", "2026-12-05"]),
            "race_id": ["train", "train"],
            "horse_id": ["t1", "t2"],
            **{column: [0.1, 0.2] for column in columns},
        })
        upcoming = pd.DataFrame({
            "date": pd.to_datetime(["2026-12-06"] * 6),
            "race_id": ["g1", "g1", "g3", "g3", "other", "other"],
            "horse_id": ["a", "b", "c", "d", "e", "f"],
            "race_class_label": ["g1", "g1", "g3", "g3", "class2", "class2"],
            "odds": [2.0] * 6,
            "Ninki": [1] * 6,
            **{column: [0.1] * 6 for column in columns},
        })
        calls = []

        def fake_forecast(train, test, features, *args):
            calls.append((test["race_class_label"].iloc[0], list(features), args[-1]))
            result = test.copy()
            result["ranker_win_probability"] = 0.5
            result["prediction_rank"] = result.groupby("race_id").cumcount() + 1
            result["ranker_score"] = 0.0
            return result, {"temperature": 1.0, "train_horses": len(train)}

        with patch.object(production, "_prepare_frame", return_value=(training, upcoming)), patch(
            "raceverse.review.live_features.build_live_review_outputs", return_value=object()
        ), patch(
            "raceverse.review.live_features.build_live_review_features", return_value=pd.DataFrame()
        ), patch(
            "raceverse.review.live_features.attach_review_features",
            side_effect=lambda train, test, review, production_columns: (train, test, production_columns),
        ), patch(
            "raceverse.v3.live.build_live_v3_features", return_value=pd.DataFrame()
        ), patch(
            "raceverse.v3.live.attach_v3_features",
            side_effect=lambda train, test, v3, scenario, columns: (train, test, columns),
        ), patch.object(
            production, "model_b_features", return_value=["default_feature"]
        ), patch.object(
            production,
            "_load_grade_model_features",
            return_value={
                "g1": ("B19", ["b19_feature"]),
                "g3": ("B10", ["b10_feature"]),
            },
        ), patch.object(
            production, "forecast_ranker", side_effect=fake_forecast
        ):
            result = production.predict_scenarios(
                pd.Timestamp("2026-12-06"),
                1,
                (None,),
                grade_model_config=Path("grade-config.json"),
            )[None]

        self.assertEqual(
            calls,
            [
                ("class2", ["default_feature"], "production_as_of_model_b"),
                ("g1", ["b19_feature"], "production_as_of_model_b+ablation:B19"),
                ("g3", ["b10_feature"], "production_as_of_model_b+ablation:B10"),
            ],
        )
        self.assertEqual(
            result.groupby("race_class_label")["selected_model"].first().to_dict(),
            {"class2": "Production Model B", "g1": "B19", "g3": "B10"},
        )
    def test_international_score_prior_promotes_only_supported_horses(self) -> None:
        rows = pd.DataFrame({
            "race_id": ["r", "r", "r"],
            "v3_intl_g1_score": [0.95, 0.0, np.nan],
            "v3_intl_g1_win_count": [1.0, 0.0, 0.0],
            "v3_intl_hk_dubai_score": [0.0, 0.0, 0.0],
            "v3_intl_best_time_z": [1.0, 0.0, np.nan],
        })
        scores = np.array([0.0, 0.2, 0.4])
        features = list(walk_forward.INTERNATIONAL_PRIOR_FEATURES)

        adjusted = walk_forward.apply_international_score_prior(scores, rows, features)

        self.assertGreater(adjusted[0], scores[0])
        np.testing.assert_array_equal(adjusted[1:], scores[1:])
        np.testing.assert_array_equal(
            walk_forward.apply_international_score_prior(scores, rows, ["unrelated_feature"]),
            scores,
        )

    def test_international_prior_weights_wins_more_than_nonwinning_placings(self) -> None:
        rows = pd.DataFrame({
            "race_id": ["r", "r"],
            "v3_intl_g1_score": [1.0, 0.25],
            "v3_intl_g1_win_count": [1.0, 0.0],
            "v3_intl_hk_dubai_score": [0.0, 0.0],
            "v3_intl_best_time_z": [0.0, 0.0],
        })
        features = list(walk_forward.INTERNATIONAL_PRIOR_FEATURES)

        adjusted = walk_forward.apply_international_score_prior(
            np.zeros(2), rows, features
        )

        self.assertGreater(adjusted[0], adjusted[1] * 5)

    def test_international_probability_tempering_preserves_order_and_is_race_local(self) -> None:
        rows = pd.DataFrame({
            "race_id": ["intl", "intl", "intl", "local", "local", "local"],
            "v3_intl_g1_score": [0.95, 0.0, 0.0, 0.0, 0.0, 0.0],
            "v3_intl_g1_win_count": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "v3_intl_hk_dubai_score": [0.0] * 6,
            "v3_intl_best_time_z": [0.0] * 6,
        })
        scores = np.array([2.0, 1.0, 0.0, 2.0, 1.0, 0.0])
        features = list(walk_forward.INTERNATIONAL_PRIOR_FEATURES)

        probabilities = walk_forward.calibrated_probabilities(
            rows, scores, 1.0, features
        )
        base_probabilities = walk_forward.softmax_by_race(
            scores, rows["race_id"], 1.0
        )

        self.assertLess(probabilities[0], base_probabilities[0])
        np.testing.assert_array_equal(probabilities[3:], base_probabilities[3:])
        self.assertEqual(
            np.argsort(probabilities[:3]).tolist(),
            np.argsort(scores[:3]).tolist(),
        )

    def test_feature_loader_preserves_default_window_and_allows_newer_weekly_data(self) -> None:
        dates = ["2026-08-30", "2026-10-04", "2026-11-01", "2026-11-07"]
        frame = pd.DataFrame({
            "date": dates,
            "race_id": dates,
            "horse_id": ["h"] * 4,
            "horse_name": ["Horse"] * 4,
            "actual_rank": [1] * 4,
            "target": [1] * 4,
            "odds": [20.0] * 4,
            "popularity": [1] * 4,
            "umaban": [1] * 4,
            "race_first_prize": [9_000_000] * 4,
            "feature": [1.0] * 4,
        })
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary) / "features.parquet"
            frame.to_parquet(cache, index=False)
            with patch.object(walk_forward, "CACHE", cache), patch.object(
                walk_forward, "payout_map", return_value={}
            ):
                default, _ = walk_forward.load_frame(["feature"])
                weekly, _ = walk_forward.load_frame(["feature"], end=pd.Timestamp("2026-11-07"))
        self.assertEqual(default["date"].dt.strftime("%Y-%m-%d").tolist(), dates[:1])
        self.assertEqual(weekly["date"].dt.strftime("%Y-%m-%d").tolist(), dates[:3])

    def test_course_wakuban_rates_use_prior_races_only(self) -> None:
        def race_row(day, race_number, umaban, wakuban, rank, horse, status="7"):
            return {
                "date": date(2026, 1, day), "idYear": 2026, "idMonthDay": f"01{day:02d}",
                "idJyoCD": "05", "idKaiji": "01", "idNichiji": "01", "idRaceNum": f"{race_number:02d}",
                "Umaban": umaban, "Wakuban": wakuban, "KettoNum": horse, "Bamei": horse,
                "KakuteiJyuni": rank, "headDataKubun": status, "race_Kyori": 1600,
                "race_TrackCD": "10", "race_Honsyokin0": 10000, "Odds": 20,
            }

        rows = [
            race_row(1, 1, 1, 1, 1, "A"),
            race_row(1, 1, 2, 1, 2, "B"),
            race_row(1, 1, 3, 2, 3, "C"),
            race_row(2, 2, 1, 1, 0, "D", "1"),
            race_row(2, 2, 2, 2, 0, "E", "1"),
        ]

        features = build_v1_features(rows, include_unfinished=True)
        first_day = [row for row in features if row["date"] == date(2026, 1, 1)]
        target = {row["horse_name"]: row for row in features if row["date"] == date(2026, 1, 2)}

        self.assertTrue(all(row["course_gate_sample_count"] == 0 for row in first_day))
        self.assertEqual(target["D"]["course_gate_sample_count"], 2)
        self.assertEqual(target["D"]["course_gate_win_rate"], 0.5)
        self.assertEqual(target["D"]["course_gate_place_rate"], 1.0)
        self.assertEqual(target["E"]["course_gate_sample_count"], 1)
        self.assertEqual(target["E"]["course_gate_win_rate"], 0.0)
        self.assertEqual(target["E"]["course_gate_place_rate"], 1.0)

    def test_production_feature_set_excludes_negative_roi_features(self) -> None:
        removed = {
            "last3_distance", "race_total_top5_prize", "race_second_prize",
            "mean_race_prize_last3", "race_third_prize", "last1_race_first_prize",
            "weighted_race_prize_last3", "hidden_strength_last2", "last2_distance",
            "last3_winner_strength_v2", "career_wins",
        }

        self.assertEqual(len(RANKER_ORIGINAL_86_FEATURES), 86)
        self.assertEqual(len(RANKER_MARGIN_CORRECTION_FEATURES), RANKER_MARGIN_CORRECTION_FEATURE_COUNT)
        self.assertEqual(RANKER_MARGIN_CORRECTION_FEATURE_COUNT, 74)
        self.assertEqual(
            set(RANKER_ORIGINAL_86_FEATURES) - set(RANKER_MARGIN_CORRECTION_FEATURES),
            RANKER_EXCLUDED_LOW_USE_FEATURES,
        )
        self.assertEqual(
            len(RANKER_MARGIN_CORRECTION_FEATURES) + len(RANKER_EXCLUDED_LOW_USE_FEATURES),
            len(RANKER_ORIGINAL_86_FEATURES),
        )
        self.assertTrue(removed.isdisjoint(RANKER_MARGIN_CORRECTION_FEATURES))
        self.assertIn("course_gate_win_rate", RANKER_MARGIN_CORRECTION_FEATURES)
        self.assertIn("course_gate_place_rate", RANKER_MARGIN_CORRECTION_FEATURES)

    def test_production_feature_validator_accepts_active_74_columns(self) -> None:
        rows = pd.DataFrame({feature: [0.0] for feature in RANKER_MARGIN_CORRECTION_FEATURES})
        production._validate_features(rows, rows)

    def test_production_uses_only_class2_and_above_for_training_and_prediction(self) -> None:
        def row(number, day, rank, status, name, odds):
            return {
                "race_id": f"2026-09{day}-09-01-01-{number:02d}",
                "date": f"2026-09-{day}", "idJyoCD": "09", "actual_rank": rank,
                "headDataKubun": status, "race_first_prize": 9_000_000,
                "odds": odds, "Umaban": 1, "horse_name": name, "surface": "芝",
            }

        rows = [
            row(1, 10, 1, "7", "class2-train", 25.0),
            row(2, 10, 1, "7", "class1-train", 25.0),
            row(3, 10, 1, "7", "class2-no-odds", 0.0),
            row(4, 12, 0, "1", "class2-upcoming", 0.0),
            row(5, 12, 0, "1", "class1-upcoming", 0.0),
            row(6, 12, 0, "1", "unknown-upcoming", 0.0),
        ]
        conditions = {1: "010", 2: "005", 3: "010", 4: "010", 5: "005", 6: "123"}
        raw_races = [
            {
                "idYear": "2026", "idMonthDay": record["race_id"].split("-")[1], "idJyoCD": "09",
                "idKaiji": "01", "idNichiji": "01", "idRaceNum": record["race_id"].split("-")[-1],
                "date": date(2026, 9, int(record["date"][-2:])),
                "headDataKubun": record["headDataKubun"], "KakuteiJyuni": str(record["actual_rank"]),
                "KettoNum": record["horse_name"],
                "race_GradeCD": "E", "race_JyokenInfoJyokenCD4": conditions[int(record["race_id"][-2:])],
            }
            for record in rows
        ]
        # 確定済みレースの取消馬(着順0)と、確定済みレースに残った過去の出馬表の行は特徴量計算に渡さない
        scratched = {**raw_races[0], "KakuteiJyuni": "0", "KettoNum": "scratched"}
        stale_entry = {**raw_races[0], "headDataKubun": "2", "KakuteiJyuni": "0", "KettoNum": "stale-entry"}
        build_inputs = []

        def fake_build(data, include_unfinished):
            build_inputs.append([row["KettoNum"] for row in data])
            return rows

        with patch.object(
            production, "load_data", return_value=([*raw_races, scratched, stale_entry], None, None)
        ), patch.object(production, "build_v1_features", side_effect=fake_build):
            training, upcoming = production._prepare_frame(pd.Timestamp("2026-09-12"), 1)

        self.assertEqual(
            build_inputs,
            [["class2-train", "class1-train", "class2-no-odds", "class2-upcoming", "class1-upcoming", "unknown-upcoming"]],
        )

        self.assertEqual(training["horse_name"].tolist(), ["class2-train"])
        self.assertEqual(upcoming["horse_name"].tolist(), ["class2-upcoming"])
        self.assertEqual(set(upcoming["race_class_label"]), {"class2"})

    def test_model_b_features_match_the_validated_115_feature_set(self) -> None:
        from scripts import raceverse_v3_ablation as ablation
        from scripts import raceverse_v3_integrity_backtest as integrity

        validated = [
            name for name in ablation.arm_features(list(RANKER_MARGIN_CORRECTION_FEATURES))["CX"]
            if name not in integrity.EXCLUDED_FEATURES
        ]
        self.assertEqual(production.model_b_features(), validated)
        self.assertEqual(len(validated), 115)

    def test_prediction_returns_independent_going_scenarios_from_one_training_set(self) -> None:
        features = production.model_b_features()
        training = pd.DataFrame({
            "date": pd.to_datetime(["2026-09-10"]),
            "race_id": ["train"], "horse_id": ["h1"],
            **{feature: [0.0] for feature in features},
        })
        upcoming = pd.DataFrame({
            "date": pd.to_datetime(["2026-09-12"]),
            "race_id": ["race"], "horse_id": ["h2"], "odds": [20.0], "Ninki": [1],
            **{feature: [0.0] for feature in features},
        })
        seen = []

        def fake_attach_v3(train, up, v3, scenario, columns):
            seen.append(scenario)
            return train, up.assign(scenario_marker=scenario), columns

        def fake_forecast(train, up, used_features, *args):
            self.assertEqual(used_features, features)
            result = up.copy()
            result["ranker_win_probability"] = 1.0
            result["prediction_rank"] = 1
            result["ranker_score"] = 0.0
            return result, {"temperature": 1.0, "train_horses": len(train)}

        with patch.object(production, "_prepare_frame", return_value=(training, upcoming)), patch(
            "raceverse.review.live_features.build_live_review_outputs", return_value=object()
        ), patch(
            "raceverse.review.live_features.build_live_review_features", return_value=pd.DataFrame()
        ), patch(
            "raceverse.review.live_features.attach_review_features", side_effect=lambda t, u, r, c: (t, u, c)
        ), patch(
            "raceverse.v3.live.build_live_v3_features", return_value=pd.DataFrame()
        ), patch(
            "raceverse.v3.live.attach_v3_features", side_effect=fake_attach_v3
        ), patch.object(production, "forecast_ranker", side_effect=fake_forecast):
            results = production.predict_scenarios(pd.Timestamp("2026-09-12"), 1, (None, 1, 4))

        self.assertEqual(seen, [None, 1, 4])
        self.assertEqual(list(results), [None, 1, 4])
        self.assertEqual([frame["feature_count"].iloc[0] for frame in results.values()], [115, 115, 115])
        self.assertEqual([frame["scenario_marker"].iloc[0] for frame in results.values()], [None, 1, 4])

    def test_forecast_uses_as_of_training_and_three_month_calibration(self) -> None:
        training = pd.DataFrame(
            {
                "date": pd.to_datetime(["2025-01-01", "2025-08-31", "2025-09-01", "2025-11-30"]),
                "race_id": ["old-1", "old-2", "cal-1", "cal-2"],
                "actual_rank": [1, 2, 1, 2],
                "odds": [20.0, 30.0, 40.0, 50.0],
                "feature": [1.0, 2.0, 3.0, 4.0],
            }
        )
        evaluation = pd.DataFrame(
            {
                "date": pd.to_datetime(["2025-12-01", "2025-12-01"]),
                "race_id": ["target", "target"],
                "actual_rank": [0, 0],
                "odds": [25.0, 60.0],
                "feature": [5.0, 6.0],
            }
        )

        score_values = iter([np.array([0.2, -0.2]), np.array([1.0, 0.0])])

        def fake_ranker_scores(train, test, features, *, model_hash_sink=None):
            scores = next(score_values)
            if model_hash_sink is not None:
                model_hash_sink.append("a" * 64)
            return scores

        with patch.object(
            walk_forward,
            "ranker_scores",
            side_effect=fake_ranker_scores,
        ) as score_mock, patch.object(
            walk_forward, "select_temperature", return_value=(0.5, 0.1)
        ):
            result, metadata = walk_forward.forecast_ranker(
                training,
                evaluation,
                ["feature"],
                pd.Timestamp("2025-12-01"),
                calibration_months=3,
                mode="production_as_of",
            )

        calibration_train = score_mock.call_args_list[0].args[0]
        calibration = score_mock.call_args_list[0].args[1]
        final_train = score_mock.call_args_list[1].args[0]
        self.assertEqual(calibration_train["race_id"].tolist(), ["old-1", "old-2"])
        self.assertEqual(calibration["race_id"].tolist(), ["cal-1", "cal-2"])
        self.assertEqual(final_train["race_id"].tolist(), training["race_id"].tolist())
        self.assertEqual(metadata["temperature"], 0.5)
        self.assertEqual(metadata["model_sha256"], "a" * 64)
        self.assertEqual(result["model_sha256"].unique().tolist(), ["a" * 64])
        self.assertEqual(result["model_train_end_date"].unique().tolist(), ["2025-11-30"])
        self.assertEqual(result["evaluation_mode"].unique().tolist(), ["production_as_of"])
        self.assertAlmostEqual(result["ranker_win_probability"].sum(), 1.0)
        self.assertEqual(result["prediction_rank"].tolist(), [1, 2])

    def test_production_output_uses_decimal_odds_and_backtest_bet_rule(self) -> None:
        predictions = pd.DataFrame(
            {
                "date": pd.to_datetime(["2026-09-12", "2026-09-12"]),
                "race_id": ["race", "race"],
                "idJyoCD": ["09", "09"],
                "racecourse": ["阪神", "阪神"],
                "idRaceNum": [1, 1],
                "Umaban": [6, 1],
                "horse_name": ["ガストン", "メイショウトム"],
                "KisyuCode": ["001", "002"],
                "predicted_win_probability": [0.45, 0.30],
                "ai_rank": [1, 2],
                "Odds": [25.0, 60.0],
                "popularity": [1, 2],
                "ranker_score": [1.2, 0.8],
                "model_train_end_date": ["2026-09-11", "2026-09-11"],
                "evaluation_mode": ["production_as_of", "production_as_of"],
                "calibration_temperature": [0.7, 0.7],
            }
        )

        with tempfile.TemporaryDirectory() as directory, patch.object(
            production, "OUTPUT_DIR", Path(directory)
        ):
            production.write_output(predictions)
            with (Path(directory) / "predictions.csv").open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))

        self.assertEqual(rows[0]["Odds"], "2.5")
        self.assertEqual(rows[0]["bet_decision"], "BET")
        self.assertEqual(rows[0]["bet_reason_code"], "BET_LOW_ODDS_HIGH_PROB")
        self.assertEqual(rows[1]["Odds"], "6.0")
        self.assertEqual(rows[1]["bet_decision"], "")
        self.assertEqual(rows[0]["feature_count"], "74")


if __name__ == "__main__":
    unittest.main()
