import numpy as np
import pandas as pd
import tempfile
import unittest
from pathlib import Path

from raceverse.adapters.existing_ability import load_production_ability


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
