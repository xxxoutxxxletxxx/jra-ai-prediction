import csv
import sqlite3
import tempfile
import unittest
from pathlib import Path

from scripts.build_unified_site_data import (
    GOINGS,
    RACEVERSE_MODEL_ID,
    RANKER_MODEL_ID,
    build_payload,
    load_ranker_scenarios,
    write_site_data,
)


class UnifiedSiteDataTest(unittest.TestCase):
    def setUp(self):
        self.ranker_key = ("2026-10-25", "06", "1")
        self.raceverse_key = ("2026-10-25", "09", "1")
        self.routing = {
            "comparison_period": {
                "start_inclusive": "2023-12-12",
                "end_inclusive": "2026-12-11",
                "shared_races": 2825,
            },
            "selection_method": "higher win ROI",
            "validation_note": "exploratory",
            "model_labels": {
                RANKER_MODEL_ID: "Ranker B0",
                RACEVERSE_MODEL_ID: "RACEVERSE Formation Bias",
            },
            "models_by_track": {
                "01": RACEVERSE_MODEL_ID,
                "02": RANKER_MODEL_ID,
                "03": RANKER_MODEL_ID,
                "04": RACEVERSE_MODEL_ID,
                "05": RANKER_MODEL_ID,
                "06": RANKER_MODEL_ID,
                "07": RANKER_MODEL_ID,
                "08": RANKER_MODEL_ID,
                "09": RACEVERSE_MODEL_ID,
                "10": RANKER_MODEL_ID,
            },
        }
        self.ranker = {}
        scenario_probs = {
            1: (0.6, 0.4),
            2: (0.3, 0.7),
            3: (0.2, 0.8),
            4: (0.1, 0.9),
        }
        for going, _ in GOINGS:
            first, second = scenario_probs[going]
            self.ranker[going] = {
                self.ranker_key: {
                    1: self._ranker_row(1, first),
                    2: self._ranker_row(2, second),
                }
            }
        self.raceverse = {
            self.raceverse_key: {
                1: {
                    "name": "RV Horse 1",
                    "going_probabilities": {
                        "good": 0.7, "yielding": 0.3, "soft": 0.2, "heavy": 0.1,
                    },
                },
                2: {
                    "name": "RV Horse 2",
                    "going_probabilities": {
                        "good": 0.3, "yielding": 0.7, "soft": 0.8, "heavy": 0.9,
                    },
                },
            }
        }

    @staticmethod
    def _ranker_row(number, probability):
        return {
            "Umaban": str(number),
            "Bamei": f"Ranker Horse {number}",
            "KisyuCode": "01234",
            "predicted_win_probability": str(probability),
            "ai_rank": str(1 if probability > 0.5 else 2),
            "Odds": "3.0",
            "人気": "1",
            "expected_value": str(probability * 3),
            "attention_flag": "false",
            "attention_signal_count": "0",
            "bet_decision": "BET" if probability > 0.5 else "SKIP",
            "bet_reason": "",
        }

    def test_routes_venues_and_preserves_four_independent_probabilities(self):
        payload = build_payload(self.ranker, self.raceverse, self.routing)
        date = payload["dates"]["2026-10-25"]
        nakayama = date["tracks"]["06"]["races"]["1"]
        hanshin = date["tracks"]["09"]["races"]["1"]

        self.assertEqual(nakayama[0]["model_id"], RANKER_MODEL_ID)
        self.assertEqual(nakayama[0]["model_label"], "Ranker B0")
        self.assertEqual(nakayama[0]["going_probabilities"]["yielding"], 0.3)
        self.assertEqual(nakayama[0]["going_bet_decisions"]["heavy"], "SKIP")
        self.assertEqual(hanshin[0]["model_id"], RACEVERSE_MODEL_ID)
        self.assertEqual(hanshin[0]["model_label"], "RACEVERSE Formation Bias")
        self.assertEqual(hanshin[0]["going_probabilities"]["soft"], 0.2)
        self.assertEqual(date["recommendation"]["model_id"], RACEVERSE_MODEL_ID)

    def test_accepts_ranker_probabilities_rounded_to_six_decimals(self):
        rounded_probabilities = [0.0625] * 15 + [0.062499]
        for going, _ in GOINGS:
            self.ranker[going][self.ranker_key] = {
                number: self._ranker_row(number, probability)
                for number, probability in enumerate(rounded_probabilities, start=1)
            }

        payload = build_payload(self.ranker, self.raceverse, self.routing)
        horses = payload["dates"]["2026-10-25"]["tracks"]["06"]["races"]["1"]

        self.assertAlmostEqual(
            sum(horse["going_probabilities"]["soft"] for horse in horses),
            0.999999,
        )

    def test_selected_ranker_race_requires_each_going_scenario(self):
        del self.ranker[4][self.ranker_key]
        with self.assertRaisesRegex(ValueError, "Missing Ranker scenarios"):
            build_payload(self.ranker, self.raceverse, self.routing)

    def test_available_alternate_model_is_marked_as_fallback(self):
        for going, _ in GOINGS:
            self.ranker[going][self.raceverse_key] = {
                1: self._ranker_row(1, 0.6),
                2: self._ranker_row(2, 0.4),
            }
        del self.raceverse[self.raceverse_key]

        payload = build_payload(self.ranker, self.raceverse, self.routing)
        fallback_horse = payload["dates"]["2026-10-25"]["tracks"]["09"]["races"]["1"][0]

        self.assertEqual(fallback_horse["model_id"], RANKER_MODEL_ID)
        self.assertTrue(fallback_horse["routing_fallback"])
        self.assertEqual(payload["routing_fallbacks"][0]["preferred_model"], RACEVERSE_MODEL_ID)

    def test_site_writer_refuses_archive_overwrite_without_opt_in(self):
        payload = build_payload(self.ranker, self.raceverse, self.routing)
        with tempfile.TemporaryDirectory() as temporary:
            data_dir = Path(temporary)
            archive = data_dir / "archive" / "2026-10-25.json"
            archive.parent.mkdir(parents=True)
            archive.write_text("existing", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                write_site_data(payload, data_dir)

            write_site_data(payload, data_dir, overwrite_target_archives=True)
            self.assertIn('"going_probabilities"', archive.read_text(encoding="utf-8"))
            self.assertTrue((data_dir / "latest.json").is_file())
            self.assertTrue((data_dir / "archive" / "index.json").is_file())

    def test_ranker_csv_loader_validates_shared_races_and_runners(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            database = root / "race.db"
            with sqlite3.connect(database) as connection:
                connection.execute("""
                    CREATE TABLE NL_RA_RACE (
                        idYear TEXT, idMonthDay TEXT, idJyoCD TEXT, idRaceNum TEXT,
                        headMakeDate TEXT, GradeCD TEXT,
                        JyokenInfoJyokenCD4 TEXT, JyokenInfoJyokenCD3 TEXT,
                        JyokenInfoJyokenCD2 TEXT, JyokenInfoJyokenCD1 TEXT,
                        JyokenInfoJyokenCD0 TEXT
                    )
                """)
                connection.execute(
                    "INSERT INTO NL_RA_RACE VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    ("2026", "1025", "06", "01", "20261024100000", "", "", "", "", "", "010"),
                )

            headers = [
                "race_date", "idJyoCD", "idRaceNum", "Umaban", "Bamei",
                "KisyuCode", "predicted_win_probability", "ai_rank", "Odds",
                "人気", "expected_value", "bet_decision", "bet_reason",
                "attention_flag", "attention_signal_count",
            ]
            template = str(root / "predictions_going-{going}.csv")
            for going, _ in GOINGS:
                rows = [
                    {"race_date": "2026-10-25", "idJyoCD": "06", "idRaceNum": "1",
                     **self._ranker_row(1, 0.6)},
                    {"race_date": "2026-10-25", "idJyoCD": "06", "idRaceNum": "1",
                     **self._ranker_row(2, 0.4)},
                ]
                with Path(template.format(going=going)).open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=headers)
                    writer.writeheader()
                    writer.writerows(rows)

            scenarios = load_ranker_scenarios(template, database)
            self.assertEqual(set(scenarios[4][self.ranker_key]), {1, 2})

            fourth_scenario = Path(template.format(going=4))
            with fourth_scenario.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            with fourth_scenario.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=headers)
                writer.writeheader()
                writer.writerows(rows[:1])
            with self.assertRaisesRegex(ValueError, "runner sets differ"):
                load_ranker_scenarios(template, database)


if __name__ == "__main__":
    unittest.main()
