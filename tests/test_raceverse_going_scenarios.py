import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from raceverse.cli import _overlay_production_abilities, build_parser
from raceverse.pace_features import FEATURE_INDEX, race_constant_features
from raceverse.performance import PERF_FEATURES, perf_features
from raceverse.adapters.race_data import surface_from_track_code
from raceverse.winning_time_model import ability_stats
from raceverse_fixtures import make_ctx
from scripts.build_raceverse_site_data import build_payload, race_metadata
from scripts.build_site_data import exclude_race_classes
from src.backtest import surface


class GoingFeatureTest(unittest.TestCase):
    def test_missing_ranker_scores_are_neutral_for_performance_and_clock_features(self):
        values = ability_stats(np.array([1.0, np.nan, 0.0, np.nan]))
        self.assertTrue(np.isfinite(values).all())
        self.assertEqual(values[0], 1.0)

    def test_raceverse_turf_dirt_code_boundaries_are_unambiguous(self):
        codes = np.array([10, 22, 23, 29, 52])
        self.assertEqual(
            surface_from_track_code(pd.Series(codes)).tolist(),
            ["turf", "turf", "dirt", "dirt", "other"],
        )

    def test_shared_backtest_surface_parser_uses_complete_track_code(self):
        self.assertEqual(surface({"race_TrackCD": "11"}), "芝")
        self.assertEqual(surface({"race_TrackCD": "23"}), "ダート")
        self.assertEqual(surface({"race_TrackCD": "52"}), "障害")

    def test_prediction_cli_exposes_pre_event_scenario_mode(self):
        args = build_parser().parse_args([
            "predict", "--date", "2026-10-25", "--going-scenarios",
            "--production-predictions-template", "output/predictions_going-{going}.csv",
        ])
        self.assertTrue(args.going_scenarios)
        self.assertEqual(
            args.production_predictions_template,
            "output/predictions_going-{going}.csv",
        )

    def test_scenario_specific_ranker_ability_is_overlaid_before_simulation(self):
        races = pd.DataFrame([{
            "date": pd.Timestamp("2026-10-25"),
            "track": "06",
            "race_num": 1,
            "race_id": "race-1",
        }])
        runs = pd.DataFrame({"umaban": [1, 2], "ability": [0.0, 0.0]})
        dataset = type("Dataset", (), {
            "races": races,
            "runs": runs,
            "run_slices": {"race-1": slice(0, 2)},
        })()
        predictions = {
            ("2026-10-25", "06", 1, 1): {"ranker_p": 0.7},
            ("2026-10-25", "06", 1, 2): {"ranker_p": 0.3},
        }

        _overlay_production_abilities(dataset, 0, predictions, 2)

        np.testing.assert_allclose(dataset.runs["ability"], np.log([0.7, 0.3]))

    def test_scenario_ability_overlay_rejects_missing_runner_prediction(self):
        races = pd.DataFrame([{
            "date": pd.Timestamp("2026-10-25"),
            "track": "06",
            "race_num": 1,
            "race_id": "race-1",
        }])
        runs = pd.DataFrame({"umaban": [1], "ability": [0.0]})
        dataset = type("Dataset", (), {
            "races": races,
            "runs": runs,
            "run_slices": {"race-1": slice(0, 1)},
        })()

        with self.assertRaisesRegex(ValueError, "going-4 prediction is missing"):
            _overlay_production_abilities(dataset, 0, {}, 4)

    def test_going_updates_pace_and_learned_performance_inputs(self):
        ctx = make_ctx(n=10, seed=14)
        q = np.tile(np.linspace(0.0, 1.0, ctx.n), (3, 1))
        slots = np.zeros_like(q)
        pace = np.zeros(3)
        feature_vectors = []
        performance_vectors = []
        for going in range(1, 5):
            ctx.going = going
            feature_vectors.append(race_constant_features(ctx, 400.0))
            performance_vectors.append(perf_features(ctx, q, slots, pace))

        for going in range(1, 5):
            name = f"going_turf_{going}"
            self.assertEqual(feature_vectors[going - 1][FEATURE_INDEX[name]], 1.0)
        for going in range(2, 5):
            name = f"ability_c_x_going_{going}"
            col = PERF_FEATURES.index(name)
            self.assertGreater(np.abs(performance_vectors[going - 1][:, :, col]).sum(), 0.0)
            self.assertEqual(np.abs(performance_vectors[0][:, :, col]).sum(), 0.0)
        np.testing.assert_array_equal(performance_vectors[0][:, :, :5], performance_vectors[1][:, :, :5])


class SiteScenarioPayloadTest(unittest.TestCase):
    def test_ranker_site_data_excludes_class1_races(self):
        with tempfile.TemporaryDirectory() as temporary:
            db_path = Path(temporary) / "race.db"
            self._make_db(db_path)
            with sqlite3.connect(db_path) as connection:
                connection.execute(
                    """INSERT INTO NL_RA_RACE (
                           idYear, idMonthDay, idJyoCD, idKaiji, idNichiji, idRaceNum,
                           headDataKubun, headMakeDate, Kyori, TrackCD, RaceInfoRyakusyo10,
                           TenkoBabaSibaBabaCD, TenkoBabaDirtBabaCD, JyokenInfoJyokenCD4
                       ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    ("2026", "1025", "05", "04", "04", "02", "2", "20261024100000",
                     "1600", "11", "", "0", "0", "005"),
                )
            rows = [
                {"race_date": "2026-10-25", "idJyoCD": "05", "idRaceNum": "01"},
                {"race_date": "2026-10-25", "idJyoCD": "05", "idRaceNum": "02"},
            ]

            self.assertEqual(exclude_race_classes(rows, db_path), rows[:1])

    def test_scheduled_count_includes_races_without_runner_entries(self):
        with tempfile.TemporaryDirectory() as temporary:
            db_path = Path(temporary) / "race.db"
            self._make_db(db_path)
            with sqlite3.connect(db_path) as connection:
                connection.execute("""
                    INSERT INTO NL_RA_RACE (
                        idYear, idMonthDay, idJyoCD, idKaiji, idNichiji, idRaceNum,
                        headDataKubun, headMakeDate, Kyori, TrackCD, RaceInfoRyakusyo10,
                        TenkoBabaSibaBabaCD, TenkoBabaDirtBabaCD
                    )
                    SELECT idYear, idMonthDay, idJyoCD, idKaiji, idNichiji, '02',
                           '1', headMakeDate, Kyori, TrackCD, RaceInfoRyakusyo10,
                           TenkoBabaSibaBabaCD, TenkoBabaDirtBabaCD
                    FROM NL_RA_RACE
                """)
            scheduled_count, metadata = race_metadata(db_path, {"2026-10-25"})
            self.assertEqual(scheduled_count, 2)
            self.assertIn("2026-1025-05-04-04-02", metadata)

    def _make_db(self, path: Path, race_status="2", turf_going="0", finish="0"):
        with sqlite3.connect(path) as connection:
            connection.execute("""
                CREATE TABLE NL_RA_RACE (
                    idYear TEXT, idMonthDay TEXT, idJyoCD TEXT, idKaiji TEXT, idNichiji TEXT, idRaceNum TEXT,
                    headDataKubun TEXT, headMakeDate TEXT, Kyori TEXT, TrackCD TEXT, RaceInfoRyakusyo10 TEXT,
                    TenkoBabaSibaBabaCD TEXT, TenkoBabaDirtBabaCD TEXT,
                    GradeCD TEXT, JyokenInfoJyokenCD0 TEXT, JyokenInfoJyokenCD1 TEXT, JyokenInfoJyokenCD2 TEXT,
                    JyokenInfoJyokenCD3 TEXT, JyokenInfoJyokenCD4 TEXT
                )
            """)
            connection.execute("""
                CREATE TABLE NL_SE_RACE_UMA (
                    idYear TEXT, idMonthDay TEXT, idJyoCD TEXT, idKaiji TEXT, idNichiji TEXT, idRaceNum TEXT,
                    KakuteiJyuni TEXT, Umaban TEXT
                )
            """)
            connection.execute(
                "INSERT INTO NL_RA_RACE VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("2026", "1025", "05", "04", "04", "01", race_status, "20261024100000", "1600", "11", "",
                 turf_going, "0", "", "000", "000", "000", "000", "010"),
            )
            connection.execute(
                "INSERT INTO NL_SE_RACE_UMA VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                ("2026", "1025", "05", "04", "04", "01", finish, "1"),
            )

    def test_class1_maiden_and_newcomer_races_are_excluded_from_site_predictions(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            reports = root / "reports"
            reports.mkdir()
            db_path = root / "race.db"
            self._make_db(db_path)
            with sqlite3.connect(db_path) as connection:
                for race_num, condition_code in (("02", "701"), ("03", "703"), ("04", "005")):
                    connection.execute(
                        """INSERT INTO NL_RA_RACE (
                               idYear, idMonthDay, idJyoCD, idKaiji, idNichiji, idRaceNum,
                               headDataKubun, headMakeDate, Kyori, TrackCD, RaceInfoRyakusyo10,
                               TenkoBabaSibaBabaCD, TenkoBabaDirtBabaCD, JyokenInfoJyokenCD4
                           ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        ("2026", "1025", "05", "04", "04", race_num, "2", "20261024100000",
                         "1600", "11", "", "0", "0", condition_code),
                    )

            for race_num in ("01", "02", "03", "04"):
                race_id = f"2026-1025-05-04-04-{race_num}"
                payload = {
                    "race": {
                        "engine": "RACEVERSE",
                        "version": "0.6",
                        "race_id": race_id,
                        "simulations": 1000,
                        "model_as_of": "2026-10-24",
                        "pace_display_probabilities": {},
                    },
                    "horses": [
                        {"umaban": 1, "horse_name": "Horse", "win_probability_raw": 1.0,
                         "top3_probability": 1.0}
                    ],
                }
                (reports / f"{race_id}.json").write_text(json.dumps(payload), encoding="utf-8")

            result = build_payload(reports, db_path)
            races = result["dates"][0]["tracks"][0]["races"]
            self.assertEqual([race["race_num"] for race in races], [1])
            self.assertEqual(result["scheduled_race_count"], 4)
            self.assertEqual(result["predicted_race_count"], 1)
            self.assertEqual(result["excluded_race_count"], 3)
            self.assertEqual(result["not_predicted_race_count"], 0)

    def test_four_independent_scenarios_merge_and_no_going_is_guessed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            reports = root / "reports"
            reports.mkdir()
            db_path = root / "race.db"
            self._make_db(db_path)
            race_id = "2026-1025-05-04-04-01"
            probabilities = {
                1: [0.22, 0.18, 0.15, 0.13, 0.11, 0.09, 0.07, 0.05],
                2: [0.17, 0.23, 0.15, 0.13, 0.11, 0.09, 0.07, 0.05],
                3: [0.12, 0.15, 0.22, 0.14, 0.12, 0.10, 0.08, 0.07],
                4: [0.08, 0.12, 0.15, 0.23, 0.14, 0.10, 0.10, 0.08],
            }
            for going, probs in probabilities.items():
                payload = {
                    "race": {
                        "engine": "RACEVERSE",
                        "version": "0.6",
                        "race_id": race_id,
                        "going": going,
                        "going_scenario": going,
                        "simulations": 1000,
                        "model_as_of": "2026-10-24",
                        "pace_display_probabilities": {},
                    },
                    "horses": [
                        {"umaban": number, "horse_name": f"Horse {number}", "win_probability_raw": p,
                         "win_probability_calibrated": p, "place_probability": p * 3, "top3_probability": p * 3}
                        for number, p in enumerate(probs, start=1)
                    ],
                }
                (reports / f"{race_id}_going-{going}.json").write_text(
                    json.dumps(payload), encoding="utf-8")

            result = build_payload(reports, db_path)
            race = result["dates"][0]["tracks"][0]["races"][0]
            self.assertEqual(set(race["going_scenarios"]), {"good", "yielding", "soft", "heavy"})
            self.assertTrue(race["scenario_favorite_changes"])
            self.assertIsNone(race["published_going"])
            horses = {horse["umaban"]: horse for horse in race["horses"]}
            self.assertEqual(horses[1]["going_probabilities"]["good"], 0.22)
            self.assertEqual(horses[4]["going_probabilities"]["heavy"], 0.23)
            self.assertAlmostEqual(horses[1]["going_place_probabilities"]["good"], 0.66)
            self.assertAlmostEqual(horses[4]["going_place_probabilities"]["heavy"], 0.69)

    def test_confirmed_race_keeps_only_actual_going_probability(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            reports = root / "reports"
            reports.mkdir()
            db_path = root / "race.db"
            self._make_db(db_path, race_status="7", turf_going="3", finish="1")
            race_id = "2026-1025-05-04-04-01"
            payload = {
                "race": {
                    "engine": "RACEVERSE", "version": "0.6", "race_id": race_id, "going": 3,
                    "simulations": 1000, "model_as_of": "2026-10-25", "pace_display_probabilities": {},
                },
                "horses": [
                    {"umaban": number, "horse_name": f"Horse {number}", "win_probability_raw": probability,
                     "top3_probability": probability}
                    for number, probability in ((1, 0.6), (2, 0.4))
                ],
            }
            (reports / f"{race_id}.json").write_text(json.dumps(payload), encoding="utf-8")

            result = build_payload(reports, db_path)
            race = result["dates"][0]["tracks"][0]["races"][0]
            self.assertNotIn("going_scenarios", race)
            self.assertEqual(race["going_label"], "重")
            self.assertNotIn("going_probabilities", race["horses"][0])


if __name__ == "__main__":
    unittest.main()
