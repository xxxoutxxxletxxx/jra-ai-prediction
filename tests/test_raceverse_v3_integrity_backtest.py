import pandas as pd

from scripts.raceverse_v3_integrity_backtest import (
    _class_label,
    _is_eligible_target,
)


def test_target_selector_includes_only_confirmed_flat_one_win_or_higher() -> None:
    assert _is_eligible_target("7", "turf", "class1")
    assert _is_eligible_target("7", "dirt", "g1")
    assert not _is_eligible_target("7", "jump", "open")
    assert not _is_eligible_target("7", "turf", "maiden")
    assert not _is_eligible_target("7", "turf", "newcomer")
    assert not _is_eligible_target("7", "turf", "unknown")
    assert not _is_eligible_target("9", "turf", "class1")


def test_class_label_uses_grade_then_official_condition_codes() -> None:
    row = pd.Series(
        {
            "GradeCD": "",
            "JyokenInfoJyokenCD4": "000",
            "JyokenInfoJyokenCD3": "005",
            "JyokenInfoJyokenCD2": "000",
            "JyokenInfoJyokenCD1": "000",
            "JyokenInfoJyokenCD0": "000",
        }
    )
    assert _class_label(row) == "class1"
    row["GradeCD"] = "B"
    assert _class_label(row) == "g2"
