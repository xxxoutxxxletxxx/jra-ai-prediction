"""Fixed, pre-race M5/B2 probability correction selected from walk-forward results."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd

YES, NO, UNKNOWN = "yes", "no", "unknown"
EVENT_IDS = tuple(f"D{i:02d}" for i in range(1, 14))
SCORED_EVENTS = {
    "D01": ("sf_rel_gap", 1.0),
    "D02": ("di_gap", 1.0),
    "D03": ("ib_gate_penalty_prev", 1.0),
    "D04": ("ib_gate_penalty_day", 1.0),
    "D07": ("bw_today_delta_pct", -1.0),
    "D08": ("fx_layoff_days", 1.0),
    "D09": ("tm_gap_z", -1.0),
    "D12": ("cw_course_gap", 1.0),
}


def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(frame[column], errors="coerce")


def _binary_status(condition: pd.Series, known: pd.Series) -> pd.Series:
    status = pd.Series(UNKNOWN, index=condition.index, dtype="object")
    known = known.fillna(False)
    status.loc[known] = NO
    status.loc[known & condition.fillna(False)] = YES
    return status


def event_statuses(
    frame: pd.DataFrame, thresholds: Mapping[str, object]
) -> pd.DataFrame:
    """Classify D01-D13; unmeasurable cases remain unknown, never negative."""
    required = {
        "sf_n", "sf_rel_gap", "di_today", "di_inner_n", "di_outer_n", "di_gap",
        "ib_flag_prev", "ib_gate_penalty_prev", "ib_flag_day", "ib_gate_penalty_day",
        "pm_rush_flag", "gd_first", "gd_today_loss_flag", "bw_today_delta_pct",
        "fx_proxy_flag", "fx_layoff_days", "tm_short_flag", "tm_gap_z", "tr_bad_flag",
        "vn_single_other", "vn_n", "cw_course_n", "cw_course_gap", "cw_flag",
        "cw_umaban13",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Missing dobon event inputs: {missing}")

    events = pd.DataFrame(index=frame.index)
    sf_n, sf_gap = _numeric(frame, "sf_n"), _numeric(frame, "sf_rel_gap")
    events["D01"] = _binary_status(sf_gap.gt(0), sf_n.ge(1) & sf_gap.notna())

    dirt_today = _numeric(frame, "di_today")
    dirt_known = dirt_today.eq(0) | (
        dirt_today.eq(1)
        & _numeric(frame, "di_inner_n").ge(3)
        & _numeric(frame, "di_outer_n").ge(3)
        & _numeric(frame, "di_gap").notna()
    )
    events["D02"] = _binary_status(
        dirt_today.eq(1) & _numeric(frame, "di_gap").gt(0), dirt_known
    )

    for event_id, feature in (
        ("D03", "ib_flag_prev"),
        ("D04", "ib_flag_day"),
        ("D05", "pm_rush_flag"),
        ("D06", "gd_first"),
        ("D07", "gd_today_loss_flag"),
        ("D08", "fx_proxy_flag"),
        ("D09", "tm_short_flag"),
        ("D10", "tr_bad_flag"),
    ):
        value = _numeric(frame, feature)
        known = value.isin((0, 1))
        events[event_id] = _binary_status(value.eq(1), known)

    venue_flag, venue_runs = _numeric(frame, "vn_single_other"), _numeric(frame, "vn_n")
    venue_known = venue_flag.isin((0, 1)) & venue_runs.notna()
    events["D11"] = _binary_status(
        venue_flag.eq(1) & venue_runs.eq(0), venue_known
    )

    draw_gap, draw_n = _numeric(frame, "cw_course_gap"), _numeric(frame, "cw_course_n")
    events["D12"] = _binary_status(draw_gap.gt(0), draw_n.ge(3) & draw_gap.notna())

    chukyo_dirt_wide = _numeric(frame, "cw_flag")
    umaban13 = _numeric(frame, "cw_umaban13")
    d13_known = chukyo_dirt_wide.isin((0, 1)) & umaban13.isin((0, 1))
    events["D13"] = _binary_status(chukyo_dirt_wide.eq(1), d13_known)

    for event_id, (score_column, direction) in SCORED_EVENTS.items():
        cutoff = thresholds.get(event_id)
        if cutoff is None or pd.isna(cutoff):
            events.loc[events[event_id].eq(YES), event_id] = UNKNOWN
            continue
        score = _numeric(frame, score_column) * direction
        candidates = events[event_id].eq(YES)
        events.loc[candidates & score.isna(), event_id] = UNKNOWN
        measurable = candidates & score.notna()
        events.loc[measurable, event_id] = NO
        events.loc[measurable & score.ge(float(cutoff)), event_id] = YES
    return events[list(EVENT_IDS)]


def _unit_statuses(
    statuses: pd.DataFrame, units: Sequence[Sequence[str]]
) -> pd.DataFrame:
    result = pd.DataFrame(index=statuses.index)
    for index, unit in enumerate(units):
        selected = statuses[list(unit)]
        any_yes = selected.eq(YES).any(axis=1)
        all_no = selected.eq(NO).all(axis=1)
        value = pd.Series(UNKNOWN, index=statuses.index, dtype="object")
        value.loc[all_no] = NO
        value.loc[any_yes] = YES
        result[f"unit_{index + 1}"] = value
    return result


def apply_m5_b2(
    predictions: pd.DataFrame,
    features: pd.DataFrame,
    settings: Mapping[str, object],
) -> pd.DataFrame:
    """Apply one maximum per-horse M5 penalty and B2 redistribution."""
    if settings.get("selected_model") != "M5" or settings.get("selection_method") != "B2":
        raise ValueError("This implementation supports only the selected M5/B2 correction")
    units = settings.get("duplicate_units")
    if not isinstance(units, list):
        raise ValueError("duplicate_units must be a list of event groups")
    flattened = [event for unit in units for event in unit]
    if sorted(flattened) != sorted(EVENT_IDS):
        raise ValueError("duplicate_units must partition D01-D13 exactly once")

    components = settings.get("components")
    if not isinstance(components, list) or not components:
        raise ValueError("M5 components must be a non-empty list")
    maximum_penalty = float(settings["maximum_penalty_rate"])
    rates: dict[str, float] = {}
    for component in components:
        name = str(component["name"])
        rate = float(component["penalty_rate"])
        expected_scope = "all" if name == "M2" else "class2"
        if component.get("scope") != expected_scope or int(component["minimum_units"]) != 2:
            raise ValueError(f"Unexpected fixed rule for {name}: {component}")
        if rate < 0 or rate > maximum_penalty or rate > 0.40:
            raise ValueError(f"Invalid penalty rate for {name}: {rate}")
        rates[name] = rate
    if set(rates) != {"M2", "M3"}:
        raise ValueError("M5 must contain exactly the M2 and M3 components")

    keys = ["race_id", "horse_id"]
    if predictions.duplicated(keys).any() or features.duplicated(keys).any():
        raise ValueError("Prediction and feature keys must be unique")
    base = predictions.copy()
    base["race_id"] = base["race_id"].astype(str)
    base["horse_id"] = base["horse_id"].astype(str)
    extra = features.copy()
    extra["race_id"] = extra["race_id"].astype(str)
    extra["horse_id"] = extra["horse_id"].astype(str)
    feature_columns = [column for column in extra.columns if column not in keys]
    joined = base.merge(
        extra[keys + feature_columns],
        on=keys,
        how="left",
        validate="one_to_one",
        sort=False,
    )
    if len(joined) != len(base):
        raise RuntimeError("Joining dobon features changed the prediction row count")

    thresholds = settings.get("thresholds")
    if not isinstance(thresholds, Mapping):
        raise ValueError("thresholds must be a mapping")
    statuses = event_statuses(joined, thresholds)
    unit_status = _unit_statuses(statuses, units)
    known = unit_status.ne(UNKNOWN).all(axis=1).to_numpy()
    positive_count = unit_status.eq(YES).sum(axis=1).to_numpy()
    m2_trigger = known & (positive_count >= 2)
    if "race_class_label" not in joined:
        raise ValueError("Prediction rows are missing the production class label")
    class2 = joined["race_class_label"].astype("string").eq("class2").fillna(False).to_numpy()
    m3_trigger = class2 & known & (positive_count >= 2)
    trigger = m2_trigger | m3_trigger
    penalty = np.maximum(
        m2_trigger.astype(float) * rates["M2"],
        m3_trigger.astype(float) * rates["M3"],
    )
    penalty = np.minimum(penalty, maximum_penalty)

    probability = pd.to_numeric(
        joined["predicted_win_probability"], errors="coerce"
    ).to_numpy(dtype=float)
    if not np.isfinite(probability).all() or np.any(probability < 0):
        raise ValueError("B0 probabilities must be finite and non-negative")
    race_codes = joined["race_id"].astype(str)
    sums = pd.Series(probability).groupby(race_codes.to_numpy(), sort=False).sum()
    if not np.allclose(sums.to_numpy(), 1.0, rtol=0, atol=1e-8):
        raise ValueError("B0 probabilities must sum to one per race before correction")

    corrected = probability.copy()
    for _, indices in joined.groupby("race_id", sort=False).indices.items():
        indices = np.asarray(indices, dtype=int)
        flagged = trigger[indices]
        if not flagged.any():
            continue
        original = probability[indices]
        adjusted = original.copy()
        adjusted[flagged] *= 1.0 - penalty[indices][flagged]
        receiver_mass = original[~flagged].sum()
        lost_mass = original[flagged].sum() - adjusted[flagged].sum()
        if receiver_mass > 0:
            adjusted[~flagged] += lost_mass * original[~flagged] / receiver_mass
        total = adjusted.sum()
        if not np.isfinite(total) or total <= 0:
            raise RuntimeError("B2 redistribution produced an invalid race probability total")
        corrected[indices] = adjusted / total

    out = joined.drop(columns=feature_columns).copy()
    out["b0_probability"] = probability
    out["b0_rank"] = pd.to_numeric(out["ai_rank"], errors="raise").astype(int)
    out["predicted_win_probability"] = corrected
    out["ai_rank"] = pd.Series(corrected, index=out.index).groupby(
        out["race_id"], sort=False
    ).rank(method="first", ascending=False).astype(int)
    out["dobon_m2_trigger"] = m2_trigger
    out["dobon_m3_trigger"] = m3_trigger
    out["dobon_triggered"] = trigger
    out["dobon_penalty_rate"] = penalty
    out["dobon_triggered_events"] = statuses.apply(
        lambda row: "|".join(row.index[row.eq(YES)]), axis=1
    )
    out["dobon_uncertain_events"] = statuses.apply(
        lambda row: "|".join(row.index[row.eq(UNKNOWN)]), axis=1
    )
    out["dobon_event_status_json"] = statuses.apply(
        lambda row: row.to_json(force_ascii=False), axis=1
    )
    base_top = out.loc[out["b0_rank"].eq(1)].groupby("race_id")["horse_id"].first()
    corrected_top = out.loc[out["ai_rank"].eq(1)].groupby("race_id")["horse_id"].first()
    changed = base_top.ne(corrected_top)
    out["dobon_top1_changed"] = out["race_id"].map(changed).fillna(False).astype(bool)

    corrected_sums = out.groupby("race_id", sort=False)["predicted_win_probability"].sum()
    if not np.allclose(corrected_sums.to_numpy(), 1.0, rtol=0, atol=1e-8):
        raise RuntimeError("Corrected probabilities do not sum to one per race")
    affected_race = out["race_id"].map(
        pd.Series(trigger, index=out.index).groupby(out["race_id"], sort=False).any()
    ).fillna(False).to_numpy(dtype=bool)
    unaffected = ~affected_race
    if not np.array_equal(
        out.loc[unaffected, "predicted_win_probability"].to_numpy(),
        out.loc[unaffected, "b0_probability"].to_numpy(),
    ):
        raise RuntimeError("A non-triggered horse probability changed unexpectedly")
    return out.sort_values(["date", "race_id", "ai_rank"], kind="stable").reset_index(drop=True)
