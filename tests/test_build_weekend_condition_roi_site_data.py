import csv
import sqlite3
import tempfile
import unittest
from pathlib import Path

from scripts.build_weekend_condition_roi_site_data import build_payload


class WeekendConditionRoiSiteDataTest(unittest.TestCase):
    def test_lists_only_weekend_conditions_with_one_used_model_above_100(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            predictions = root / "predictions.csv"
            with predictions.open("w", encoding="utf-8", newline="") as source:
                writer = csv.DictWriter(
                    source,
                    fieldnames=["race_date", "idJyoCD", "idRaceNum", "selected_model"],
                )
                writer.writeheader()
                writer.writerows([
                    {
                        "race_date": "2026-12-26",
                        "idJyoCD": "06",
                        "idRaceNum": "1",
                        "selected_model": "ranker",
                    },
                    {
                        "race_date": "2026-12-27",
                        "idJyoCD": "06",
                        "idRaceNum": "2",
                        "selected_model": "ranker",
                    },
                    {
                        "race_date": "2026-12-26",
                        "idJyoCD": "09",
                        "idRaceNum": "3",
                        "selected_model": "pace",
                    },
                    {
                        "race_date": "2026-12-26",
                        "idJyoCD": "09",
                        "idRaceNum": "4",
                        "selected_model": "formation",
                    },
                ])

            roi_csv = root / "roi.csv"
            with roi_csv.open("w", encoding="utf-8-sig", newline="") as source:
                writer = csv.DictWriter(
                    source,
                    fieldnames=[
                        "競馬場", "芝ダート", "距離_m", "レース数",
                        "Ranker_単勝ROI_pct", "base_単勝ROI_pct",
                        "formation_単勝ROI_pct", "pace_単勝ROI_pct",
                    ],
                )
                writer.writeheader()
                writer.writerows([
                    {
                        "競馬場": "中山", "芝ダート": "芝", "距離_m": 2500,
                        "レース数": 45, "Ranker_単勝ROI_pct": 119.56,
                        "base_単勝ROI_pct": 81.11, "formation_単勝ROI_pct": 83.56,
                        "pace_単勝ROI_pct": 73.11,
                    },
                    {
                        "競馬場": "中山", "芝ダート": "芝", "距離_m": 2000,
                        "レース数": 30, "Ranker_単勝ROI_pct": 120,
                        "base_単勝ROI_pct": 80, "formation_単勝ROI_pct": 90,
                        "pace_単勝ROI_pct": 110,
                    },
                    {
                        "競馬場": "阪神", "芝ダート": "芝", "距離_m": 1600,
                        "レース数": 100, "Ranker_単勝ROI_pct": 107.7,
                        "base_単勝ROI_pct": 83.6, "formation_単勝ROI_pct": 91,
                        "pace_単勝ROI_pct": 97.3,
                    },
                ])

            database = root / "race.db"
            with sqlite3.connect(database) as connection:
                connection.execute(
                    """CREATE TABLE NL_RA_RACE (
                           idYear TEXT, idMonthDay TEXT, idJyoCD TEXT, idRaceNum TEXT,
                           TrackCD TEXT, Kyori TEXT
                       )"""
                )
                connection.executemany(
                    "INSERT INTO NL_RA_RACE VALUES (?, ?, ?, ?, ?, ?)",
                    [
                        ("2026", "1226", "06", "01", "11", "2500"),
                        ("2026", "1227", "06", "02", "11", "2500"),
                        ("2026", "1226", "06", "03", "11", "2000"),
                        ("2026", "1226", "09", "03", "11", "1600"),
                        ("2026", "1226", "09", "04", "11", "1600"),
                    ],
                )

            payload = build_payload(predictions, roi_csv, database)

        saturday = payload["dates"]["2026-12-26"]["conditions"]
        sunday = payload["dates"]["2026-12-27"]["conditions"]
        self.assertEqual(len(saturday), 1)
        self.assertEqual(saturday[0]["model"], "ranker")
        self.assertEqual(saturday[0]["weekend_races"], [1])
        self.assertEqual(sunday[0]["weekend_races"], [2])


if __name__ == "__main__":
    unittest.main()
