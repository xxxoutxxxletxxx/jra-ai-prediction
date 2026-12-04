from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from raceverse.dobon.correction import apply_m5_b2, event_statuses

UNITS = [
    ["D01"], ["D02"], ["D03", "D04"], ["D05"], ["D06", "D07"],
    ["D08"], ["D09"], ["D10"], ["D11"], ["D12", "D13"],
]
SETTINGS = {
    "selected_model": "M5",
    "selection_method": "B2",
    "maximum_penalty_rate": 0.40,
    "components": [
        {"name": "M2", "scope": "all", "minimum_units": 2, "penalty_rate": 0.40},
        {"name": "M3", "scope": "class2", "minimum_units": 2, "penalty_rate": 0.40},
    ],
    "duplicate_units": UNITS,
    "thresholds": {
        "D01": 0.025125, "D02": 0.083869, "D03": 0.064235, "D04": 0.065462,
        "D05": None, "D06": None, "D07": None, "D08": 197.0, "D09": 1.707873,
        "D10": None, "D11": None, "D12": 0.012187, "D13": None,
    },
}


def feature_row(race_id: str, horse_id: str, **updates: object) -> dict:
    row = {
        "race_id": race_id, "horse_id": horse_id, "class_label": "class2",
        "sf_n": 1, "sf_rel_gap": 0.0, "di_today": 0, "di_inner_n": 0,
        "di_outer_n": 0, "di_gap": np.nan, "ib_flag_prev": 0,
        "ib_gate_penalty_prev": 0.0, "ib_flag_day": 0, "ib_gate_penalty_day": 0.0,
        "pm_rush_flag": 0, "gd_first": 0, "gd_today_loss_flag": 0,
        "bw_today_delta_pct": np.nan, "fx_proxy_flag": 0, "fx_layoff_days": np.nan,
        "tm_short_flag": 0, "tm_gap_z": np.nan, "tr_bad_flag": 0,
        "vn_single_other": 0, "vn_n": 0, "cw_course_n": 0, "cw_course_gap": np.nan,
        "cw_flag": 0, "cw_umaban13": 0,
    }
    row.update(updates)
    return row


def prediction_row(race_id: str, horse_id: str, probability: float, rank: int) -> dict:
    return {
        "race_id": race_id, "horse_id": horse_id, "date": pd.Timestamp("2026-12-05"),
        "horse_name": horse_id, "race_class_label": "class2",
        "predicted_win_probability": probability, "ai_rank": rank,
    }


class ProductionDobonCorrectionTest(unittest.TestCase):
    def test_unknown_duplicate_unit_is_not_penalized_and_unaffected_race_is_identical(self) -> None:
        predictions = pd.DataFrame([
            prediction_row("r1", "a", 0.6, 1), prediction_row("r1", "b", 0.4, 2),
        ])
        features = pd.DataFrame([
            feature_row("r1", "a", ib_flag_day=np.nan),
            feature_row("r1", "b", ib_flag_day=np.nan),
        ])
        out = apply_m5_b2(predictions, features, SETTINGS)
        np.testing.assert_array_equal(
            out["predicted_win_probability"].to_numpy(),
            out["b0_probability"].to_numpy(),
        )
        self.assertFalse(out["dobon_triggered"].any())
        self.assertTrue(out["dobon_uncertain_events"].str.contains("D04").all())
        self.assertTrue(np.allclose(out.groupby("race_id")["predicted_win_probability"].sum(), 1.0))

    def test_b2_redistribution_applies_maximum_once_and_recalculates_ranks(self) -> None:
        predictions = pd.DataFrame([
            prediction_row("r2", "a", 0.6, 1), prediction_row("r2", "b", 0.3, 2),
            prediction_row("r2", "c", 0.1, 3),
        ])
        features = pd.DataFrame([
            feature_row("r2", "a", sf_rel_gap=0.05, tr_bad_flag=1, cw_course_n=3, cw_course_gap=0.0),
            feature_row("r2", "b", cw_course_n=3, cw_course_gap=0.0),
            feature_row("r2", "c", cw_course_n=3, cw_course_gap=0.0),
        ])
        out = apply_m5_b2(predictions, features, SETTINGS).set_index("horse_id")
        self.assertTrue(bool(out.loc["a", "dobon_triggered"]))
        self.assertEqual(out.loc["a", "dobon_penalty_rate"], 0.40)
        self.assertAlmostEqual(out.loc["a", "predicted_win_probability"], 0.36)
        self.assertAlmostEqual(out.loc["b", "predicted_win_probability"], 0.48)
        self.assertAlmostEqual(out.loc["c", "predicted_win_probability"], 0.16)
        self.assertTrue(np.isclose(out["predicted_win_probability"].sum(), 1.0))

    def test_track_code_and_special_d13_are_classified_separately(self) -> None:
        frame = pd.DataFrame([
            feature_row("r3", "wide", cw_flag=1, cw_umaban13=1, cw_course_n=0),
            feature_row("r3", "unknown", cw_flag=np.nan, cw_umaban13=1, cw_course_n=0),
        ])
        statuses = event_statuses(frame, SETTINGS["thresholds"])
        self.assertEqual(statuses.loc[0, "D13"], "yes")
        self.assertEqual(statuses.loc[0, "D12"], "unknown")
        self.assertEqual(statuses.loc[1, "D13"], "unknown")


if __name__ == "__main__":
    unittest.main()
