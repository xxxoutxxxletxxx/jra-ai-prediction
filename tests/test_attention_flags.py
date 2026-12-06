from __future__ import annotations

import unittest

import pandas as pd

from scripts.build_site_data import build_horse_entry
from src.ranker_production_predict import ATTENTION_FEATURES, _add_attention_flags


class AttentionFlagTests(unittest.TestCase):
    def test_only_top_three_are_flagged_without_changing_predictions(self) -> None:
        training = pd.DataFrame(
            {feature: [0.0, 1.0, 2.0, 3.0] for feature in ATTENTION_FEATURES}
        )
        signal_counts = [2, 1, 1, 5]
        values = {
            feature: [
                3.0 if feature_index < count else 1.0
                for count in signal_counts
            ]
            for feature_index, feature in enumerate(ATTENTION_FEATURES)
        }
        upcoming = pd.DataFrame({
            **values,
            "prediction_rank": [1, 2, 4, 3],
            "ranker_win_probability": [0.4, 0.3, 0.2, 0.1],
        })

        result = _add_attention_flags(training, upcoming)

        self.assertEqual(result["attention_signal_count"].tolist(), [2, 1, 1, 5])
        self.assertEqual(result["attention_flag"].tolist(), [True, False, False, True])
        self.assertEqual(result["prediction_rank"].tolist(), [1, 2, 4, 3])
        self.assertEqual(result["ranker_win_probability"].tolist(), [0.4, 0.3, 0.2, 0.1])

    def test_site_entry_parses_attention_flag_fields(self) -> None:
        entry = build_horse_entry(
            {
                "Umaban": "7",
                "ai_rank": "2",
                "predicted_win_probability": "0.15",
                "attention_flag": "true",
                "attention_signal_count": "3",
            }
        )

        self.assertTrue(entry["attention_flag"])
        self.assertEqual(entry["attention_signal_count"], 3)

    def test_site_entry_rejects_malformed_attention_flag(self) -> None:
        with self.assertRaisesRegex(ValueError, "attention_flag"):
            build_horse_entry({"attention_flag": "maybe"})
