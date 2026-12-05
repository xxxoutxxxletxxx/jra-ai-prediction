import numpy as np
import pandas as pd
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from raceverse.adapters.existing_ability import load_production_ability
from raceverse.config import RaceverseConfig
from raceverse.dataset import _attach_ability


def _production_frame(probabilities):
    return pd.DataFrame(
        {
            "race_date": ["2026-11-29"] * len(probabilities),
            "idJyoCD": ["5"] * len(probabilities),
            "idRaceNum": ["12"] * len(probabilities),
            "Umaban": range(1, len(probabilities) + 1),
            "Bamei": [f"horse-{i}" for i in range(len(probabilities))],
            "predicted_win_probability": probabilities,
            "ranker_score": np.arange(len(probabilities), dtype=float),
            "model_train_end_date": ["2026-11-23"] * len(probabilities),
        }
    )


class ProductionAbilityTests(unittest.TestCase):
    def test_load_uses_log_calibrated_probability(self):
        probabilities = [0.5, 0.3, 0.2]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.csv"
            _production_frame(probabilities).to_csv(path, index=False)

            ability = load_production_ability(path)

        np.testing.assert_allclose(ability["ability_score"], np.log(probabilities))

    def test_load_rejects_invalid_probability(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.csv"
            _production_frame([0.6, 0.0, 0.4]).to_csv(path, index=False)

            with self.assertRaisesRegex(ValueError, "predicted_win_probability"):
                load_production_ability(path)

    def test_attach_ability_uses_explicit_production_predictions_path(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions_20261205_corrected.csv"
            pd.DataFrame({
                "race_date": ["2026-12-05", "2026-12-05"],
                "idJyoCD": ["06", "06"],
                "idRaceNum": ["10", "10"],
                "Umaban": [1, 2],
                "Bamei": ["horse-1", "horse-2"],
                "predicted_win_probability": [0.8, 0.2],
                "model_train_end_date": ["2026-11-30", "2026-11-30"],
            }).to_csv(path, index=False)
            runs = pd.DataFrame({
                "race_id": ["race-1", "race-1"],
                "horse_id": ["horse-1", "horse-2"],
                "umaban": [1, 2],
            })
            races = pd.DataFrame({
                "race_id": ["race-1"],
                "is_upcoming": [True],
                "date": [pd.Timestamp("2026-12-05")],
                "track": ["06"],
                "race_num": [10],
            })
            empty_history = pd.DataFrame(columns=["race_id", "horse_id", "ability_score"])

            with patch("raceverse.dataset.existing_ability.load_weekly_ability_table", return_value=empty_history):
                result = _attach_ability(
                    runs,
                    races,
                    RaceverseConfig(ability_source="weekly"),
                    production_predictions_path=path,
                )

        np.testing.assert_allclose(result["ability"].astype(float), np.log([0.8, 0.2]))
