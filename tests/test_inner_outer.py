import numpy as np
import pandas as pd

from raceverse.inner_outer.asof_features import FEATURE_GROUPS, build_asof_features
from raceverse.inner_outer.corner_text import parse_corner_text


def test_parse_corner_text_groups_inner_to_outer_and_gap_levels():
    rows = parse_corner_text("(*3,5)(1,7)4(8,10)-12")
    by_horse = {row.umaban: row for row in rows}
    assert [row.umaban for row in rows] == [3, 5, 1, 7, 4, 8, 10, 12]
    assert (by_horse[3].rank_in_row, by_horse[3].row_size) == (1, 2)
    assert (by_horse[5].rank_in_row, by_horse[5].row_size) == (2, 2)
    assert (by_horse[4].rank_in_row, by_horse[4].row_size) == (1, 1)
    assert by_horse[12].gap_before == 2 and by_horse[3].gap_before is None


def test_parse_corner_text_rejects_malformed_or_duplicate_numbers():
    assert parse_corner_text("(1,2") == []
    assert parse_corner_text("1,1") == []
    assert parse_corner_text("1,x") == []
    assert parse_corner_text("") == []


def _runs():
    columns = [c for c in (
        "track_bias_inner_outer", "benefit_grp", "benefit_gate", "grp_lane_lb_mean", "grp_lane_lb_max", "grp_rel_c4",
        "grp_outer_c4", "grp_shift_c34", "ed_total_lb_m", "ed_c34_lb_m", "ed_rel_lb_m", "grp_boxed_c4", "bx_frac_proxy",
        "grp_wide_c4", "track_bias_confidence", "track_bias_sample_size")]
    dates = pd.to_datetime(["2024-01-06", "2024-02-03", "2024-03-02", "2024-04-06"])
    frame = pd.DataFrame({"race_id": [f"r{i}" for i in range(4)], "horse_id": "h1", "date": dates, "gate_rel": 0.5})
    for position, column in enumerate(columns):
        frame[column] = [10.0 * (position + 1) + i for i in range(4)]
    for corner in (1, 2, 3, 4):
        frame[f"grp_rel_c{corner}"] = [0.1 * corner + 0.01 * i for i in range(4)]
    return frame


def test_asof_features_use_only_strictly_earlier_runs():
    runs = _runs()
    base = build_asof_features(runs).set_index("race_id")
    changed = runs.copy()
    changed.loc[changed["race_id"] == "r3", ["grp_lane_lb_mean", "ed_total_lb_m", "track_bias_inner_outer"]] = 999.0
    after = build_asof_features(changed).set_index("race_id")
    assert after.loc["r3", FEATURE_GROUPS["lane"] + FEATURE_GROUPS["bias"]].equals(base.loc["r3", FEATURE_GROUPS["lane"] + FEATURE_GROUPS["bias"]])
    assert base.loc["r2", "la_lb_mean_last1"] == runs.loc[1, "grp_lane_lb_mean"]
    assert np.isnan(base.loc["r0", "la_lb_mean_last1"]) and base.loc["r0", "la_n3"] == 0
    expected = (0.5 * runs.loc[1, "grp_lane_lb_mean"] + 0.3 * runs.loc[0, "grp_lane_lb_mean"]) / 0.8
    assert abs(base.loc["r2", "la_lb_mean_w3"] - expected) < 1e-9
