import csv
import tempfile
import unittest
from pathlib import Path

from scripts.build_raceverse_conditions_site_data import build_payload


class BuildRaceverseConditionsSiteDataTest(unittest.TestCase):
    def test_includes_only_conditions_over_100_percent_with_minimum_sample(self):
        rows = [
            ["base", "Class A", "東京", "芝", "1600m", "良", 30, 5, 16.67, 100.0, 110.0, 120.0],
            ["pace", "Class B", "京都", "ダート", "1800m", "良", 30, 6, 20.0, 100.1, 105.0, 95.0],
            ["formation", "3勝クラス", "中山", "芝", "2000m", "良", 31, 15, 48.39, 150.0, 150.0, 150.0],
            ["base", "Class D", "阪神", "芝", "1400m", "稍重", 50, 10, 20.0, 130.0, "", 125.0],
            ["formation", "G3", "中山", "芝", "1800m", "良", 10, 2, 20.0, 160.0, 150.0, 170.0],
            ["formation", "G3", "東京", "芝", "1600m", "良", 9, 4, 44.44, 170.0, 150.0, 170.0],
            ["formation", "オープン", "東京", "芝", "1600m", "良", 29, 9, 31.03, 170.0, 150.0, 170.0],
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = Path(temp_dir) / "conditions.csv"
            with input_path.open("w", encoding="utf-8", newline="") as csv_file:
                writer = csv.writer(csv_file)
                writer.writerow(
                    [
                        "model",
                        "クラス",
                        "競馬場",
                        "芝ダート",
                        "距離",
                        "馬場",
                        "bets",
                        "win_hits",
                        "win_hit_rate_pct",
                        "win_roi_pct",
                        "win_roi_first_half_pct",
                        "win_roi_second_half_pct",
                    ]
                )
                writer.writerows(rows)

            payload = build_payload(input_path)

        self.assertEqual(len(payload["conditions"]), 2)
        self.assertEqual(payload["conditions"][0]["model"], "formation")
        self.assertEqual(payload["conditions"][0]["class"], "G3")
        self.assertEqual(payload["conditions"][0]["bets"], 10)
        self.assertEqual(payload["conditions"][1]["class"], "3勝クラス")
        self.assertEqual(payload["conditions"][1]["win_roi_pct"], 150.0)

    def test_weekend_filter_keeps_selected_tracks_and_low_roi_rows(self):
        rows = [
            ["formation", "2勝クラス", "東京", "芝", "1600m", "良", 40, 8, 20.0, 120.0, 110.0, 130.0],
            ["formation", "2勝クラス", "東京", "芝", "1800m", "良", 40, 5, 12.5, 80.0, 70.0, 90.0],
            ["formation", "G3", "東京", "芝", "1700m", "良", 5, 1, 20.0, 75.0, 70.0, 80.0],
            ["formation", "1勝クラス", "東京", "芝", "1600m", "良", 40, 12, 30.0, 150.0, 150.0, 150.0],
            ["formation", "2勝クラス", "中山", "芝", "1600m", "良", 40, 12, 30.0, 150.0, 150.0, 150.0],
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = Path(temp_dir) / "conditions.csv"
            with input_path.open("w", encoding="utf-8", newline="") as csv_file:
                writer = csv.writer(csv_file)
                writer.writerow(
                    [
                        "model",
                        "クラス",
                        "競馬場",
                        "芝ダート",
                        "距離",
                        "馬場",
                        "bets",
                        "win_hits",
                        "win_hit_rate_pct",
                        "win_roi_pct",
                        "win_roi_first_half_pct",
                        "win_roi_second_half_pct",
                    ]
                )
                writer.writerows(rows)

            payload = build_payload(
                input_path,
                tracks={"東京"},
                exclude_classes={"1勝クラス"},
                include_below_threshold=True,
                minimum_bets=1,
            )

        self.assertEqual(payload["tracks"], ["東京"])
        self.assertEqual(
            [row["distance"] for row in payload["conditions"]],
            ["1600m", "1800m", "1700m"],
        )
        self.assertEqual(payload["conditions"][0]["win_roi_pct"], 120.0)
        self.assertEqual(payload["conditions"][1]["win_roi_pct"], 80.0)
        self.assertEqual(payload["conditions"][2]["bets"], 5)


if __name__ == "__main__":
    unittest.main()
