from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.raceverse_v3_integrity_backtest import (  # noqa: E402
    BASELINE,
    COURSES,
    END,
    EXCLUDED_FEATURES,
    GRADE_MAP,
    RACE_KEY,
    START,
    TARGET_CLASSES,
    _class_label,
    _is_eligible_target,
    load_race_cohort,
)
from scripts import raceverse_v3_ablation as v3_ablation  # noqa: E402
from src.backtest import RANKER_MARGIN_CORRECTION_FEATURES  # noqa: E402
from src.ranker_walk_forward_backtest import (  # noqa: E402
    payout_map,
    softmax_by_race,
)

OUT = ROOT / "reports" / "raceverse_v3_audit"
RETRAINED = (
    ROOT
    / "reports/raceverse_v3/data_integrity_20261114/retraining/retrained_predictions.parquet"
)
TRAINING_LOG = (
    ROOT
    / "reports/raceverse_v3/data_integrity_20261114/retraining/monthly_training_log.csv"
)
FEATURE_INTEGRITY = (
    ROOT / "reports/raceverse_v3/data_integrity_20261114/feature_integrity.csv"
)
AUDIT_START = pd.Timestamp("2021-09-01")
AUDIT_END = pd.Timestamp("2026-09-01")
RNG_SEED = 20261114


def load_races() -> pd.DataFrame:
    columns = RACE_KEY + [
        "headDataKubun",
        "headMakeDate",
        "GradeCD",
        "TrackCD",
        "CourseKubunCD",
        "JyokenInfoSyubetuCD",
        "JyokenInfoKigoCD",
        "JyokenInfoJyuryoCD",
        *[f"JyokenInfoJyokenCD{i}" for i in range(5)],
        "RaceInfoTokuNum",
        "JyokenName",
        "Kyori",
        "SyussoTosu",
        "TorokuTosu",
        "NyusenTosu",
        "Honsyokin0",
        "TenkoBabaSibaBabaCD",
        "TenkoBabaDirtBabaCD",
    ]
    with sqlite3.connect(f"file:{ROOT / 'data/raw/race.db'}?mode=ro", uri=True) as db:
        races = pd.read_sql_query(
            f"SELECT {', '.join(columns)} FROM NL_RA_RACE "
            "WHERE idYear BETWEEN '2012' AND '2026'",
            db,
        )
    races["race_id"] = races[RACE_KEY].astype(str).agg("-".join, axis=1)
    races["date"] = pd.to_datetime(
        races["idYear"] + races["idMonthDay"], format="%Y%m%d", errors="coerce"
    )
    races = races[races["date"].lt(END)].copy()
    races = races.sort_values("headMakeDate").drop_duplicates("race_id", keep="last")
    races["class_label"] = races.apply(_class_label, axis=1)
    track = pd.to_numeric(races["TrackCD"], errors="coerce")
    races["surface"] = np.select(
        [track.between(10, 22), track.between(23, 29), track.between(51, 59)],
        ["turf", "dirt", "jump"],
        default="unknown",
    )
    races["idJyoCD"] = races["idJyoCD"].astype(str).str.zfill(2)
    races["is_central_venue"] = races["idJyoCD"].isin(COURSES)
    races["eligible"] = [
        _is_eligible_target(status, surface, label)
        and central
        for status, surface, label, central in zip(
            races["headDataKubun"], races["surface"], races["class_label"], races["is_central_venue"]
        )
    ]
    races["racecourse"] = races["idJyoCD"].map(COURSES).fillna(races["idJyoCD"])
    races["distance_m"] = pd.to_numeric(races["Kyori"], errors="coerce")
    races["going_actual"] = np.where(
        races["surface"].eq("turf"),
        pd.to_numeric(races["TenkoBabaSibaBabaCD"], errors="coerce"),
        pd.to_numeric(races["TenkoBabaDirtBabaCD"], errors="coerce"),
    )
    return races


def load_payments() -> tuple[dict[tuple[str, int], float], dict[tuple[str, int], float], set[str]]:
    keys = RACE_KEY
    columns = keys + ["headDataKubun"]
    for i in range(3):
        columns += [f"PayTansyo{i}Umaban", f"PayTansyo{i}Pay"]
    for i in range(5):
        columns += [f"PayFukusyo{i}Umaban", f"PayFukusyo{i}Pay"]
    with sqlite3.connect(f"file:{ROOT / 'data/raw/race.db'}?mode=ro", uri=True) as db:
        frame = pd.read_sql_query(
            f"SELECT {', '.join(columns)} FROM NL_HR_PAY "
            "WHERE idYear BETWEEN '2012' AND '2026' AND headDataKubun IN ('1','2')",
            db,
        )
    frame["race_id"] = frame[keys].astype(str).agg("-".join, axis=1)
    win: dict[tuple[str, int], float] = {}
    place: dict[tuple[str, int], float] = {}
    for row in frame.to_dict("records"):
        for i in range(3):
            number = pd.to_numeric(row[f"PayTansyo{i}Umaban"], errors="coerce")
            amount = pd.to_numeric(row[f"PayTansyo{i}Pay"], errors="coerce")
            if pd.notna(number) and int(number) > 0:
                win[(row["race_id"], int(number))] = float(amount or 0)
        for i in range(5):
            number = pd.to_numeric(row[f"PayFukusyo{i}Umaban"], errors="coerce")
            amount = pd.to_numeric(row[f"PayFukusyo{i}Pay"], errors="coerce")
            if pd.notna(number) and int(number) > 0:
                place[(row["race_id"], int(number))] = float(amount or 0)
    return win, place, set(frame["race_id"])


def load_predictions(races: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    new = pd.read_parquet(RETRAINED)
    new["date"] = pd.to_datetime(new["date"])
    new["race_id"] = new["race_id"].astype(str)
    new = new[(new["date"] >= AUDIT_START) & (new["date"] < AUDIT_END)].copy()

    old = pd.read_parquet(BASELINE)
    old = old[old["scenario"].eq(0)].copy()
    old["date"] = pd.to_datetime(old["date"])
    old["race_id"] = old["race_id"].astype(str)
    old = old[(old["date"] >= AUDIT_START) & (old["date"] < AUDIT_END)].copy()
    race_meta = races[
        ["race_id", "idJyoCD", "racecourse", "class_label", "surface", "distance_m", "eligible"]
    ]
    new = new.merge(race_meta, on="race_id", how="left", validate="many_to_one", suffixes=("", "_db"))
    old = old.merge(race_meta, on="race_id", how="left", validate="many_to_one", suffixes=("", "_db"))
    with sqlite3.connect(f"file:{ROOT / 'data/raw/race.db'}?mode=ro", uri=True) as db:
        popularity = pd.read_sql_query(
            "SELECT idYear,idMonthDay,idJyoCD,idKaiji,idNichiji,idRaceNum,Umaban,Ninki "
            "FROM NL_SE_RACE_UMA WHERE idYear BETWEEN '2021' AND '2026' "
            "AND idJyoCD BETWEEN '01' AND '10' AND headDataKubun='7'",
            db,
        )
    popularity["race_id"] = popularity[RACE_KEY].astype(str).agg("-".join, axis=1)
    popularity["umaban"] = pd.to_numeric(popularity["Umaban"], errors="coerce")
    popularity = popularity[["race_id", "umaban", "Ninki"]].rename(columns={"Ninki": "popularity_db"})
    old = old.merge(popularity, on=["race_id", "umaban"], how="left", validate="many_to_one")
    if "popularity" not in old:
        old["popularity"] = old["popularity_db"]
    else:
        old["popularity"] = old["popularity"].fillna(old["popularity_db"])
    return old, new


def infer_temperature(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for month, group in frame.groupby(pd.to_datetime(frame["date"]).dt.to_period("M")):
        score = group["ranker_score"].to_numpy(float)
        probability = np.clip(group["ranker_win_probability"].to_numpy(float), 1e-300, 1)
        race = group["race_id"].astype(str).to_numpy()
        work = pd.DataFrame({"race": race, "score": score, "logp": np.log(probability)})
        centered = work.groupby("race")[["score", "logp"]].transform("mean")
        x = score - centered["score"].to_numpy()
        y = np.log(probability) - centered["logp"].to_numpy()
        slope = float(np.dot(x, y) / np.dot(x, x)) if np.dot(x, x) else np.nan
        temp = 1.0 / slope if slope > 0 else np.nan
        reconstructed = (
            softmax_by_race(score, group["race_id"], temp)
            if np.isfinite(temp)
            else np.full(len(group), np.nan)
        )
        rows.append(
            {
                "month": str(month),
                "temperature_inferred_from_saved_probabilities": temp,
                "max_abs_probability_reconstruction_error": (
                    float(np.max(np.abs(reconstructed - probability)))
                    if np.isfinite(temp)
                    else np.nan
                ),
                "races": group["race_id"].nunique(),
            }
        )
    return pd.DataFrame(rows)


def add_unscaled_probabilities(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["p_before_temperature"] = softmax_by_race(
        out["ranker_score"].to_numpy(float), out["race_id"], 1.0
    )
    return out


def metric_row(frame: pd.DataFrame, name: str) -> dict:
    selected = frame.sort_values(
        ["race_id", "prediction_rank", "horse_id"] if "horse_id" in frame else ["race_id", "prediction_rank"],
        kind="stable",
    )
    top = selected[selected["prediction_rank"].eq(1)].copy()
    p = selected["ranker_win_probability"].to_numpy(float)
    y = selected["target"].to_numpy(int)
    winner_p = selected.loc[selected["target"].eq(1), "ranker_win_probability"].to_numpy(float)
    payout = pd.to_numeric(top.get("win_payout", 0), errors="coerce").fillna(0).to_numpy(float)
    place_payout = pd.to_numeric(top.get("place_payout", 0), errors="coerce").fillna(0).to_numpy(float)
    races = int(selected["race_id"].nunique())
    return {
        "cohort": name,
        "races": races,
        "runner_rows": len(selected),
        "field_size_mean": float(selected.groupby("race_id").size().mean()),
        "field_size_median": float(selected.groupby("race_id").size().median()),
        "top1_hits": int(top["target"].sum()),
        "top1_hit_rate": float(top["target"].mean()),
        "win_roi_pct": float(payout.sum() / (races * 100) * 100) if races else np.nan,
        "place_roi_pct": float(place_payout.sum() / (races * 100) * 100) if races else np.nan,
        "mean_top1_win_odds": float(pd.to_numeric(top["odds"], errors="coerce").mean() / 10),
        "mean_top1_probability": float(top["ranker_win_probability"].mean()),
        "winner_logloss": float(-np.log(np.clip(winner_p, 1e-12, 1)).mean()),
        "runner_logloss": float(log_loss(y, np.clip(p, 1e-8, 1 - 1e-8))),
        "runner_brier": float(brier_score_loss(y, p)),
        "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else np.nan,
        "runner_missing_fraction": float(selected[FEATURES].isna().to_numpy().mean())
        if all(f in selected for f in FEATURES)
        else np.nan,
    }


def attach_returns(frame: pd.DataFrame, win: dict, place: dict) -> pd.DataFrame:
    out = frame.copy()
    umaban = pd.to_numeric(out["umaban"], errors="coerce").fillna(0).astype(int)
    out["win_payout_db"] = [
        win.get((race, number), 0.0)
        for race, number in zip(out["race_id"].astype(str), umaban)
    ]
    out["place_payout"] = [
        place.get((race, number), 0.0)
        for race, number in zip(out["race_id"].astype(str), umaban)
    ]
    if "win_payout" in out:
        stored = pd.to_numeric(out["win_payout"], errors="coerce").fillna(0)
        out["win_payout_mismatch"] = stored.ne(out["win_payout_db"])
    else:
        out["win_payout_mismatch"] = False
    out["win_payout"] = out["win_payout_db"]
    return out


def build_feature_list() -> list[str]:
    return [
        f
        for f in v3_ablation.arm_features(list(RANKER_MARGIN_CORRECTION_FEATURES))["CX"]
        if f not in EXCLUDED_FEATURES
    ]


FEATURES = build_feature_list()


def make_top(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[frame["prediction_rank"].eq(1)].sort_values("race_id").drop_duplicates("race_id")


def weighted_ece(prob: np.ndarray, target: np.ndarray, edges: np.ndarray) -> tuple[float, list[dict]]:
    bins = np.minimum(np.digitize(prob, edges[1:-1]), len(edges) - 2)
    rows, ece = [], 0.0
    for i in range(len(edges) - 1):
        mask = bins == i
        if not mask.any():
            continue
        pred, observed = float(prob[mask].mean()), float(target[mask].mean())
        contribution = float(mask.mean() * abs(pred - observed))
        ece += contribution
        rows.append(
            {
                "bin": i + 1,
                "lower": float(edges[i]),
                "upper": float(edges[i + 1]),
                "count": int(mask.sum()),
                "mean_probability": pred,
                "observed_rate": observed,
                "ece_contribution": contribution,
            }
        )
    return ece, rows


def calibration_outputs(cohorts: dict[str, pd.DataFrame]) -> pd.DataFrame:
    out = []
    reliability_rows = []
    for cohort_name, original in cohorts.items():
        frame = original.copy()
        for timing, probability_col in (
            ("before_temperature", "p_before_temperature"),
            ("after_temperature", "ranker_win_probability"),
        ):
            if probability_col not in frame:
                continue
            runner = frame
            top = make_top(frame)
            for population, data, target_col in (
                ("runner", runner, "target"),
                ("top1", top, "target"),
            ):
                p = data[probability_col].to_numpy(float)
                y = data[target_col].to_numpy(int)
                for method, edges in (
                    ("equal_width_10", np.linspace(0, 1, 11)),
                    (
                        "equal_frequency_10",
                        np.r_[
                            0,
                            np.quantile(p, np.linspace(0.1, 0.9, 9), method="linear"),
                            1,
                        ],
                    ),
                ):
                    if len(np.unique(edges)) != len(edges):
                        rank = pd.Series(p).rank(method="first", pct=True).to_numpy()
                        bins = np.minimum((rank * 10).astype(int), 9)
                        rows = []
                        ece = 0.0
                        for i in range(10):
                            mask = bins == i
                            if not mask.any():
                                continue
                            pred, observed = float(p[mask].mean()), float(y[mask].mean())
                            contribution = float(mask.mean() * abs(pred - observed))
                            ece += contribution
                            rows.append(
                                {
                                    "bin": i + 1,
                                    "lower": float(p[mask].min()),
                                    "upper": float(p[mask].max()),
                                    "count": int(mask.sum()),
                                    "mean_probability": pred,
                                    "observed_rate": observed,
                                    "ece_contribution": contribution,
                                }
                            )
                    else:
                        ece, rows = weighted_ece(p, y, edges)
                    out.append(
                        {
                            "cohort": cohort_name,
                            "timing": timing,
                            "population": population,
                            "binning": method,
                            "ece": ece,
                            "overall_mean_probability": float(p.mean()),
                            "overall_observed_rate": float(y.mean()),
                            "n": len(p),
                        }
                    )
                    for row in rows:
                        reliability_rows.append(
                            {
                                "cohort": cohort_name,
                                "timing": timing,
                                "population": population,
                                "binning": method,
                                **row,
                            }
                        )
    pd.DataFrame(reliability_rows).to_csv(
        OUT / "calibration_bins.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(reliability_rows).to_csv(
        OUT / "calibration_reliability_bins.csv", index=False, encoding="utf-8-sig"
    )
    return pd.DataFrame(out)


def condition_metrics(common: pd.DataFrame, added: pd.DataFrame) -> pd.DataFrame:
    def race_view(frame: pd.DataFrame) -> pd.DataFrame:
        top = make_top(frame).copy()
        top["year"] = pd.to_datetime(top["date"]).dt.year.astype(str)
        top["month"] = pd.to_datetime(top["date"]).dt.to_period("M").astype(str)
        top["distance_band"] = pd.cut(
            pd.to_numeric(top["distance_m"], errors="coerce"),
            [0, 1300, 1600, 2000, 2400, 9999],
            labels=["<=1300", "1301-1600", "1601-2000", "2001-2400", ">2400"],
        ).astype(str)
        top["field_size_band"] = pd.cut(
            top["field_size"],
            [0, 8, 12, 16, 99],
            labels=["<=8", "9-12", "13-16", ">16"],
        ).astype(str)
        top["going_band"] = top["going_actual"].map(
            {1: "firm", 2: "good_to_yielding", 3: "yielding", 4: "soft"}
        ).fillna("unknown")
        top["popularity_band"] = pd.cut(
            pd.to_numeric(top["popularity"], errors="coerce"),
            [0, 1, 3, 5, 10, 99],
            labels=["1", "2-3", "4-5", "6-10", ">10"],
        ).astype(str)
        top["odds_band"] = pd.cut(
            pd.to_numeric(top["odds"], errors="coerce") / 10,
            [0, 2, 5, 10, 20, 50, 100000],
            labels=["<2", "2-5", "5-10", "10-20", "20-50", ">50"],
        ).astype(str)
        top["surface_class"] = top["surface"].astype(str) + "/" + top["class_label"].astype(str)
        top["surface_distance"] = top["surface"].astype(str) + "/" + top["distance_band"].astype(str)
        return top

    parts = []
    for cohort_name, frame in (("common", common), ("added", added)):
        frame = race_view(frame)
        for dimension in (
            "year", "month", "racecourse", "surface", "class_label",
            "distance_band", "field_size_band", "going_band", "popularity_band",
            "odds_band", "surface_class", "surface_distance",
        ):
            for value, group in frame.groupby(dimension, dropna=False, observed=True):
                parts.append(
                    {
                        "cohort": cohort_name,
                        "dimension": dimension,
                        "condition": str(value),
                        "races": group["race_id"].nunique(),
                        "top1_hits": int(group["target"].sum()),
                        "top1_hit_rate": float(group["target"].mean()),
                        "win_roi_pct": float(group["win_payout"].sum() / (len(group) * 100) * 100),
                        "place_roi_pct": float(group["place_payout"].sum() / (len(group) * 100) * 100),
                        "mean_top1_win_odds": float(group["odds"].mean() / 10),
                        "small_sample_warning": len(group) < 50,
                    }
                )
    result = pd.DataFrame(parts)
    common_rows = result[result["cohort"].eq("common")].drop(columns="cohort").rename(
        columns={
            "races": "common_races",
            "top1_hit_rate": "common_top1_hit_rate",
            "win_roi_pct": "common_win_roi_pct",
            "place_roi_pct": "common_place_roi_pct",
        }
    )
    added_rows = result[result["cohort"].eq("added")].drop(columns="cohort").rename(
        columns={
            "races": "added_races",
            "top1_hit_rate": "added_top1_hit_rate",
            "win_roi_pct": "added_win_roi_pct",
            "place_roi_pct": "added_place_roi_pct",
        }
    )
    merged = common_rows.merge(
        added_rows,
        on=["dimension", "condition"],
        how="outer",
        suffixes=("_common", "_added"),
    )
    merged["win_roi_difference_pt"] = (
        merged["added_win_roi_pct"] - merged["common_win_roi_pct"]
    )
    merged["place_roi_difference_pt"] = (
        merged["added_place_roi_pct"] - merged["common_place_roi_pct"]
    )
    merged["small_sample_warning"] = (
        merged["common_races"].fillna(0).lt(50)
        | merged["added_races"].fillna(0).lt(50)
    )
    return merged


def distribution_comparison(common: pd.DataFrame, added: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for feature in FEATURES:
        a = pd.to_numeric(common[feature], errors="coerce").to_numpy(float)
        b = pd.to_numeric(added[feature], errors="coerce").to_numpy(float)
        av, bv = a[np.isfinite(a)], b[np.isfinite(b)]
        pooled = np.sqrt((np.nanvar(av) + np.nanvar(bv)) / 2) if len(av) and len(bv) else np.nan
        smd = (np.nanmean(bv) - np.nanmean(av)) / pooled if pooled and np.isfinite(pooled) else np.nan
        if len(av) and len(bv):
            edges = np.unique(np.quantile(av, np.linspace(0, 1, 11)))
            if len(edges) < 2:
                psi = 0.0
            else:
                edges[0], edges[-1] = -np.inf, np.inf
                ca = np.histogram(av, edges)[0] / len(av)
                cb = np.histogram(bv, edges)[0] / len(bv)
                eps = 1e-6
                psi = float(np.sum((cb - ca) * np.log((cb + eps) / (ca + eps))))
        else:
            psi = np.nan
        rows.append(
            {
                "variable_type": "feature",
                "variable": feature,
                "common_n": len(av),
                "added_n": len(bv),
                "common_missing_rate": float(np.mean(~np.isfinite(a))),
                "added_missing_rate": float(np.mean(~np.isfinite(b))),
                "common_mean": float(np.nanmean(av)) if len(av) else np.nan,
                "added_mean": float(np.nanmean(bv)) if len(bv) else np.nan,
                "common_median": float(np.nanmedian(av)) if len(av) else np.nan,
                "added_median": float(np.nanmedian(bv)) if len(bv) else np.nan,
                "standardized_mean_difference": float(smd) if np.isfinite(smd) else np.nan,
                "psi_common_deciles": psi,
            }
        )
    for variable in ("surface", "class_label", "racecourse"):
        common_r = make_top(common)
        added_r = make_top(added)
        labels = sorted(set(common_r[variable].dropna()) | set(added_r[variable].dropna()))
        for label in labels:
            cp = float(common_r[variable].eq(label).mean())
            ap = float(added_r[variable].eq(label).mean())
            rows.append(
                {
                    "variable_type": "race_composition",
                    "variable": f"{variable}={label}",
                    "common_n": len(common_r),
                    "added_n": len(added_r),
                    "common_missing_rate": float(common_r[variable].isna().mean()),
                    "added_missing_rate": float(added_r[variable].isna().mean()),
                    "common_mean": cp,
                    "added_mean": ap,
                    "common_median": np.nan,
                    "added_median": np.nan,
                    "standardized_mean_difference": (ap - cp) / np.sqrt((cp * (1 - cp) + ap * (1 - ap)) / 2)
                    if 0 < (cp * (1 - cp) + ap * (1 - ap)) / 2
                    else np.nan,
                    "psi_common_deciles": np.nan,
                }
            )
    return pd.DataFrame(rows)


def standardized_roi(common: pd.DataFrame, added: pd.DataFrame) -> list[dict]:
    rows = []
    for variable in ("surface", "class_label", "distance_band", "field_size_band", "going_band", "racecourse"):
        def summarize(frame: pd.DataFrame) -> pd.DataFrame:
            top = make_top(frame).copy()
            if variable == "distance_band":
                top[variable] = pd.cut(
                    pd.to_numeric(top["distance_m"], errors="coerce"),
                    [0, 1300, 1600, 2000, 2400, 9999],
                    labels=["<=1300", "1301-1600", "1601-2000", "2001-2400", ">2400"],
                ).astype(str)
            elif variable == "field_size_band":
                top[variable] = pd.cut(top["field_size"], [0, 8, 12, 16, 99], labels=["<=8", "9-12", "13-16", ">16"]).astype(str)
            elif variable == "going_band":
                top[variable] = top["going_actual"].map({1: "firm", 2: "good_to_yielding", 3: "yielding", 4: "soft"}).fillna("unknown")
            return top.groupby(variable, observed=True).agg(
                races=("race_id", "nunique"), payout=("win_payout", "sum")
            ).reset_index()

        c, a = summarize(common), summarize(added)
        merged = c.merge(a, on=variable, how="inner", suffixes=("_common", "_added"))
        supported = merged[
            merged["races_common"].ge(50) & merged["races_added"].ge(50)
        ].copy()
        matched_common = int(supported["races_common"].sum())
        matched_added = int(supported["races_added"].sum())
        raw_added_roi = float(a["payout"].sum() / (a["races"].sum() * 100) * 100)
        std_roi = (
            float(
                sum(
                    row.races_common
                    / matched_common
                    * (row.payout_added / (row.races_added * 100) * 100)
                    for row in supported.itertuples()
                    if row.races_added > 0 and matched_common
                )
            )
            if matched_common
            else np.nan
        )
        rows.append(
            {
                "standardization_dimension": variable,
                "matched_common_races_with_min50_support": matched_common,
                "matched_common_share_pct": matched_common / int(c["races"].sum()) * 100,
                "matched_added_races_with_min50_support": matched_added,
                "matched_added_share_pct": matched_added / int(a["races"].sum()) * 100,
                "supported_strata": len(supported),
                "common_races_total": int(c["races"].sum()),
                "added_races_total": int(a["races"].sum()),
                "added_raw_roi_pct": raw_added_roi,
                "added_roi_standardized_to_common_composition_pct": std_roi,
                "standardized_roi_change_pt": std_roi - raw_added_roi,
                "unmatched_added_strata": int(a[~a[variable].isin(c[variable])]["races"].sum()),
                "insufficient_support_warning": matched_common / int(c["races"].sum()) < 0.5
                or matched_added / int(a["races"].sum()) < 0.5,
            }
        )
    return rows


def bootstrap_common(old: pd.DataFrame, new: pd.DataFrame, iterations: int = 10_000) -> pd.DataFrame:
    old_top = make_top(old).set_index("race_id").sort_index()
    new_top = make_top(new).set_index("race_id").sort_index()
    ids = old_top.index.intersection(new_top.index)
    old_top, new_top = old_top.loc[ids], new_top.loc[ids]
    dates = pd.to_datetime(old_top["date"]).dt.strftime("%Y-%m-%d").to_numpy()
    unique_dates, day_idx = np.unique(dates, return_inverse=True)
    rng = np.random.default_rng(RNG_SEED)
    draws = rng.integers(0, len(unique_dates), size=(iterations, len(unique_dates)))
    day_weights = np.zeros((iterations, len(unique_dates)), dtype=np.int16)
    row_index = np.arange(iterations)[:, None]
    np.add.at(day_weights, (row_index, draws), 1)
    race_weights = day_weights[:, day_idx].astype(float)

    def race_metric(top: pd.DataFrame, col: str, agg: str = "sum") -> np.ndarray:
        values = pd.to_numeric(top[col], errors="coerce").fillna(0).to_numpy(float)
        return values

    o_hit, n_hit = race_metric(old_top, "target"), race_metric(new_top, "target")
    o_win, n_win = race_metric(old_top, "win_payout"), race_metric(new_top, "win_payout")
    o_place, n_place = race_metric(old_top, "place_payout"), race_metric(new_top, "place_payout")
    o_prob, n_prob = race_metric(old_top, "ranker_win_probability"), race_metric(new_top, "ranker_win_probability")
    samples: dict[str, np.ndarray] = {
        "top1_hit_rate_difference": race_weights @ (n_hit - o_hit) / race_weights.sum(axis=1),
        "win_roi_difference_pt": (race_weights @ (n_win - o_win)) / (race_weights.sum(axis=1) * 100) * 100,
        "place_roi_difference_pt": (race_weights @ (n_place - o_place)) / (race_weights.sum(axis=1) * 100) * 100,
        "top1_probability_difference": (race_weights @ (n_prob - o_prob)) / race_weights.sum(axis=1),
    }

    def per_race_row_values(frame: pd.DataFrame, column: str, is_logloss: bool = False) -> tuple[np.ndarray, np.ndarray]:
        p = np.clip(frame["ranker_win_probability"].to_numpy(float), 1e-8, 1 - 1e-8)
        y = frame["target"].to_numpy(int)
        value = -np.log(p) if is_logloss else (p - y) ** 2 if column == "runner_brier" else -(y * np.log(p) + (1 - y) * np.log(1 - p))
        temp = pd.DataFrame({"race_id": frame["race_id"].astype(str), "value": value})
        agg = temp.groupby("race_id")["value"].agg(["sum", "count"])
        return agg["sum"].reindex(ids).to_numpy(float), agg["count"].reindex(ids).to_numpy(float)

    for metric, as_logloss in (("winner_logloss", True), ("runner_brier", False), ("runner_logloss", True)):
        # Winner logloss: winners only; runner metrics: all horse rows.
        if metric == "winner_logloss":
            def winner_vals(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
                winners = frame[frame["target"].eq(1)].copy()
                winners["v"] = -np.log(np.clip(winners["ranker_win_probability"], 1e-8, 1))
                g = winners.groupby("race_id")["v"].agg(["sum", "count"])
                return g["sum"].reindex(ids, fill_value=0).to_numpy(float), g["count"].reindex(ids, fill_value=0).to_numpy(float)
            os, oc = winner_vals(old)
            ns, nc = winner_vals(new)
        else:
            def vals(frame: pd.DataFrame, met: str) -> tuple[np.ndarray, np.ndarray]:
                p = np.clip(frame["ranker_win_probability"].to_numpy(float), 1e-8, 1 - 1e-8)
                y = frame["target"].to_numpy(int)
                value = (p - y) ** 2 if met == "runner_brier" else -(y * np.log(p) + (1 - y) * np.log(1 - p))
                g = pd.DataFrame({"race_id": frame["race_id"].astype(str), "v": value}).groupby("race_id")["v"].agg(["sum", "count"])
                return g["sum"].reindex(ids).to_numpy(float), g["count"].reindex(ids).to_numpy(float)
            os, oc = vals(old, metric)
            ns, nc = vals(new, metric)
        denom_o, denom_n = race_weights @ oc, race_weights @ nc
        diff = (race_weights @ (ns - os)) / np.maximum(denom_n, 1) + (
            race_weights @ os
        ) * (1 / np.maximum(denom_n, 1) - 1 / np.maximum(denom_o, 1))
        samples[f"{metric}_difference"] = diff

    # Fast date-cluster bootstrap for AUC using a 1,024-bin score histogram.
    # Point estimates below are exact; the approximation error is recorded in the output.
    bins = 1024
    auc_draws = {}
    auc_errors = {}
    for label, frame in (("old", old), ("new", new)):
        p = frame["ranker_win_probability"].to_numpy(float)
        y = frame["target"].to_numpy(int)
        day_lookup = {d: i for i, d in enumerate(unique_dates)}
        ridx = np.array([day_lookup[d] for d in pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d")])
        bidx = np.minimum((p * bins).astype(int), bins - 1)
        flat = ridx * bins + bidx
        pos = np.bincount(flat, weights=y, minlength=len(unique_dates) * bins).reshape(len(unique_dates), bins)
        neg = np.bincount(flat, weights=1 - y, minlength=len(unique_dates) * bins).reshape(len(unique_dates), bins)
        weighted_pos, weighted_neg = day_weights @ pos, day_weights @ neg

        def auc_from_hist(pos_hist: np.ndarray, neg_hist: np.ndarray) -> np.ndarray:
            below = np.cumsum(neg_hist, axis=1) - neg_hist
            numerator = np.sum(pos_hist * (below + 0.5 * neg_hist), axis=1)
            denominator = pos_hist.sum(axis=1) * neg_hist.sum(axis=1)
            return numerator / np.maximum(denominator, 1)

        auc_draws[label] = auc_from_hist(weighted_pos, weighted_neg)
        exact = roc_auc_score(y, p)
        p_hist = np.bincount(bidx, weights=y, minlength=bins)
        n_hist = np.bincount(bidx, weights=1 - y, minlength=bins)
        auc_errors[label] = float(auc_from_hist(p_hist[None, :], n_hist[None, :])[0] - exact)
    samples["auc_difference"] = auc_draws["new"] - auc_draws["old"]

    rows = []
    point_metrics = {
        "top1_hit_rate_difference": float(n_hit.mean() - o_hit.mean()),
        "win_roi_difference_pt": float((n_win.sum() - o_win.sum()) / (len(ids) * 100) * 100),
        "place_roi_difference_pt": float((n_place.sum() - o_place.sum()) / (len(ids) * 100) * 100),
        "top1_probability_difference": float(n_prob.mean() - o_prob.mean()),
        "winner_logloss_difference": float(
            -np.log(np.clip(new.loc[new.target.eq(1), "ranker_win_probability"], 1e-8, 1)).mean()
            + np.log(np.clip(old.loc[old.target.eq(1), "ranker_win_probability"], 1e-8, 1)).mean()
        ),
        "runner_brier_difference": float(
            brier_score_loss(new["target"], new["ranker_win_probability"])
            - brier_score_loss(old["target"], old["ranker_win_probability"])
        ),
        "runner_logloss_difference": float(
            log_loss(new["target"], np.clip(new["ranker_win_probability"], 1e-8, 1 - 1e-8))
            - log_loss(old["target"], np.clip(old["ranker_win_probability"], 1e-8, 1 - 1e-8))
        ),
        "auc_difference": float(
            roc_auc_score(new["target"], new["ranker_win_probability"])
            - roc_auc_score(old["target"], old["ranker_win_probability"])
        ),
    }
    for metric, values in samples.items():
        finite = values[np.isfinite(values)]
        rows.append(
            {
                "metric": metric,
                "difference_retrained_minus_existing": point_metrics.get(metric, float(np.mean(finite))),
                "ci95_low": float(np.quantile(finite, 0.025)),
                "ci95_high": float(np.quantile(finite, 0.975)),
                "bootstrap_repetitions": iterations,
                "cluster": "race_date",
                "auc_histogram_error_old": auc_errors.get("old", np.nan) if metric == "auc_difference" else np.nan,
                "auc_histogram_error_new": auc_errors.get("new", np.nan) if metric == "auc_difference" else np.nan,
                "seed": RNG_SEED,
            }
        )
    return pd.DataFrame(rows)


def high_payout_contribution(
    common_old: pd.DataFrame, common_new: pd.DataFrame, added: pd.DataFrame
) -> pd.DataFrame:
    rows = []
    for label, frame in (
        ("common_existing", common_old),
        ("common_retrained", common_new),
        ("added_retrained", added),
    ):
        top = make_top(frame).copy()
        returns = pd.to_numeric(top["win_payout"], errors="coerce").fillna(0)
        wins = top[returns.gt(0)].sort_values("win_payout", ascending=False)
        total_return = float(returns.sum())
        rows.append(
            {
                "record_type": "cohort_summary",
                "cohort": label,
                "races": len(top),
                "winning_bets": int(returns.gt(0).sum()),
                "total_return_yen": total_return,
                "top1_winner_return_share": float(wins["win_payout"].head(1).sum() / total_return) if total_return else np.nan,
                "top5_winner_return_share": float(wins["win_payout"].head(5).sum() / total_return) if total_return else np.nan,
                "top10_winner_return_share": float(wins["win_payout"].head(10).sum() / total_return) if total_return else np.nan,
                "max_winning_payout_yen": float(wins["win_payout"].max()) if not wins.empty else 0,
            }
        )
        for rank, (_, winner) in enumerate(wins.head(10).iterrows(), 1):
            rows.append(
                {
                    "record_type": "top_winning_return",
                    "cohort": label,
                    "rank": rank,
                    "race_id": winner["race_id"],
                    "date": winner["date"],
                    "horse_id": winner.get("horse_id", ""),
                    "umaban": winner.get("umaban", ""),
                    "win_payout_yen": float(winner["win_payout"]),
                    "market_win_odds": float(winner["odds"]) / 10,
                    "return_share_of_cohort": float(winner["win_payout"] / total_return) if total_return else np.nan,
                }
            )
    left = make_top(common_old).set_index("race_id").sort_index()
    right = make_top(common_new).set_index("race_id").sort_index()
    aligned = left[["win_payout"]].join(right[["win_payout"]], lsuffix="_existing", rsuffix="_retrained")
    aligned["payout_delta_yen"] = aligned["win_payout_retrained"] - aligned["win_payout_existing"]
    abs_total = float(aligned["payout_delta_yen"].abs().sum())
    rows.append(
        {
            "record_type": "paired_delta_summary",
            "cohort": "common_retrained_minus_existing",
            "races": len(aligned),
            "total_return_yen": float(aligned["payout_delta_yen"].sum()),
            "absolute_payout_difference_yen": abs_total,
            "top1_absolute_delta_share": float(aligned["payout_delta_yen"].abs().nlargest(1).sum() / abs_total) if abs_total else 0.0,
            "top5_absolute_delta_share": float(aligned["payout_delta_yen"].abs().nlargest(5).sum() / abs_total) if abs_total else 0.0,
            "top10_absolute_delta_share": float(aligned["payout_delta_yen"].abs().nlargest(10).sum() / abs_total) if abs_total else 0.0,
        }
    )
    for rank, (race_id, row) in enumerate(
        aligned.reindex(aligned["payout_delta_yen"].abs().sort_values(ascending=False).index).head(20).iterrows(),
        1,
    ):
        rows.append(
            {
                "record_type": "paired_payout_delta",
                "cohort": "common_retrained_minus_existing",
                "rank": rank,
                "race_id": race_id,
                "win_payout_existing_yen": float(row["win_payout_existing"]),
                "win_payout_retrained_yen": float(row["win_payout_retrained"]),
                "payout_delta_yen": float(row["payout_delta_yen"]),
                "absolute_delta_share": float(abs(row["payout_delta_yen"]) / abs_total) if abs_total else np.nan,
            }
        )
    return pd.DataFrame(rows)


def data_quality_audit(
    old: pd.DataFrame, new: pd.DataFrame, races: pd.DataFrame, pay_races: set[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    details = []
    def add(issue: str, count: int, evidence: str, race_ids: set[str] | None = None) -> None:
        rows.append(
            {
                "issue": issue,
                "count": int(count),
                "evidence": evidence,
                "race_ids": ";".join(sorted(race_ids or set())),
            }
        )
    eval_races = races[(races["date"] >= AUDIT_START) & (races["date"] < AUDIT_END)]
    add("duplicate_confirmed_race_id", int(eval_races[eval_races["headDataKubun"].eq("7")]["race_id"].duplicated(keep=False).sum()), "NL_RA_RACE; confirmed rows")
    for name, frame in (("existing_scenario0", old), ("retrained", new)):
        dup = frame[frame.duplicated(["race_id", "horse_id"], keep=False)]
        add(f"{name}_duplicate_race_horse", len(dup), "prediction parquet", set(dup["race_id"]))
        top_counts = frame[frame["prediction_rank"].eq(1)].groupby("race_id").size()
        bad = set(top_counts[top_counts.ne(1)].index)
        missing = set(frame["race_id"].unique()) - set(top_counts.index)
        add(f"{name}_top1_not_exactly_one", len(bad | missing), "prediction_rank==1 per race", bad | missing)
        p_sums = frame.groupby("race_id")["ranker_win_probability"].sum()
        bad_prob = set(p_sums[(p_sums - 1).abs().gt(1e-8)].index)
        add(f"{name}_race_probability_sum_not_one", len(bad_prob), "sum(ranker_win_probability) per race; tolerance=1e-8", bad_prob)
        if "win_payout_mismatch" in frame:
            bad_pay = frame[frame["win_payout_mismatch"]]
            add(f"{name}_payout_mismatch_vs_raw_db", len(bad_pay), "Parquet win_payout vs NL_HR_PAY amount in yen", set(bad_pay["race_id"]))
        no_pay = set(frame["race_id"].unique()) - pay_races
        add(f"{name}_race_without_payout_record", len(no_pay), "NL_HR_PAY payout records", no_pay)
        bad_field = frame.groupby("race_id").size().rename("observed").to_frame().join(
            frame.groupby("race_id")["field_size"].first().rename("declared")
        )
        bad_field = bad_field[bad_field["observed"].ne(bad_field["declared"])]
        add(f"{name}_predicted_rows_vs_field_size", len(bad_field), "runner row count compared to stored field_size", set(bad_field.index))
        top = frame[frame["prediction_rank"].eq(1)]
        payout_hit_mismatch = top[
            top["target"].astype(bool).ne(pd.to_numeric(top["win_payout"], errors="coerce").fillna(0).gt(0))
        ]
        add(f"{name}_top1_hit_vs_win_payout_mismatch", len(payout_hit_mismatch), "Top1 target flag compared with positive official win payout", set(payout_hit_mismatch["race_id"]))
        if "win_odds" in frame:
            scale_mismatch = frame[
                ~np.isclose(
                    pd.to_numeric(frame["win_odds"], errors="coerce"),
                    pd.to_numeric(frame["odds"], errors="coerce") / 10,
                    rtol=0,
                    atol=1e-8,
                    equal_nan=True,
                )
            ]
            add(f"{name}_odds_scale_conversion_mismatch", len(scale_mismatch), "win_odds == Odds / 10", set(scale_mismatch["race_id"]))
        top_score = frame.groupby("race_id")["ranker_score"].max()
        top_score_runners = frame.merge(top_score.rename("_max_score"), on="race_id")
        ties = top_score_runners[
            np.isclose(top_score_runners["ranker_score"], top_score_runners["_max_score"], rtol=0, atol=1e-12)
        ].groupby("race_id").size()
        tied_races = set(ties[ties.gt(1)].index)
        add(f"{name}_tied_top_score_races", len(tied_races), "multiple runner scores equal to race maximum within 1e-12", tied_races)
        winners_per_race = frame.groupby("race_id")["target"].sum()
        dead_heats = set(winners_per_race[winners_per_race.gt(1)].index)
        add(f"{name}_multiple_rank1_result_races", len(dead_heats), "target==1 count > 1 in race; dead-heat candidate", dead_heats)
    se_query = (
        "SELECT idYear,idMonthDay,idJyoCD,idKaiji,idNichiji,idRaceNum,KettoNum,"
        "Umaban,KakuteiJyuni,IJyoCD,Odds,Ninki,headDataKubun FROM NL_SE_RACE_UMA "
        "WHERE idYear BETWEEN '2021' AND '2026' AND idJyoCD BETWEEN '01' AND '10' "
        "AND headDataKubun='7'"
    )
    with sqlite3.connect(f"file:{ROOT / 'data/raw/race.db'}?mode=ro", uri=True) as db:
        se = pd.read_sql_query(se_query, db)
    se["race_id"] = se[RACE_KEY].astype(str).agg("-".join, axis=1)
    target_ids = set(new["race_id"])
    se = se[se["race_id"].isin(target_ids)].copy()
    duplicates = se[se.duplicated(["race_id", "KettoNum"], keep=False)]
    add("db_duplicate_race_horse_key", len(duplicates), "NL_SE_RACE_UMA confirmed rows", set(duplicates["race_id"]))
    nonpositive = pd.to_numeric(se["KakuteiJyuni"], errors="coerce").fillna(0).le(0)
    nonzero_status = (
        se["IJyoCD"].fillna("").astype(str).str.strip().ne("")
        & se["IJyoCD"].astype(str).str.strip().ne("0")
    )
    invalid_odds = pd.to_numeric(se["Odds"], errors="coerce").fillna(0).le(0)
    add(
        "target_nonpositive_final_rank_raw_rows",
        int(nonpositive.sum()),
        "Raw DB rows outside scored runners; raw status code meaning unverified",
        set(se.loc[nonpositive, "race_id"]),
    )
    add(
        "target_IJyoCD_nonzero_raw_rows",
        int(nonzero_status.sum()),
        "Raw IJyoCD not blank/0; official status mapping unverified",
        set(se.loc[nonzero_status, "race_id"]),
    )
    add(
        "target_nonpositive_odds_raw_rows",
        int(invalid_odds.sum()),
        "Raw DB Odds <= 0; compare with predictions",
        set(se.loc[invalid_odds, "race_id"]),
    )
    add(
        "target_nonrunner_rows_overlap_nonzero_status",
        int((nonpositive & nonzero_status).sum()),
        "Nonpositive final rank and nonzero raw IJyoCD overlap",
    )
    target_meta = races[races["race_id"].isin(target_ids)]
    for field in ("date", "idJyoCD", "TrackCD", "Kyori"):
        missing_mask = target_meta[field].isna() | target_meta[field].astype(str).str.strip().eq("")
        add(
            f"eligible_target_missing_{field}",
            int(missing_mask.sum()),
            "NL_RA_RACE required field",
            set(target_meta.loc[missing_mask, "race_id"]),
        )
    for issue, mask, evidence in (
        ("nonpositive_final_rank", nonpositive, "KakuteiJyuni"),
        ("nonzero_IJyoCD", nonzero_status, "IJyoCD; interpretation UNVERIFIED"),
        ("nonpositive_odds", invalid_odds, "Odds"),
    ):
        for record in se.loc[mask].to_dict("records"):
            details.append(
                {
                    "race_id": record["race_id"],
                    "horse_id": record["KettoNum"],
                    "umaban": record["Umaban"],
                    "issue": issue,
                    "evidence_field": evidence,
                    "value": record["KakuteiJyuni"]
                    if issue == "nonpositive_final_rank"
                    else record["IJyoCD"]
                    if issue == "nonzero_IJyoCD"
                    else record["Odds"],
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(details)


def code_mapping_audit(races: pd.DataFrame) -> pd.DataFrame:
    maps = {
        "idJyoCD": {code: name for code, name in zip(COURSES, COURSES.values())},
        "TrackCD": {},
        "GradeCD": {"A": "g1", "B": "g2", "C": "g3", "L": "listed", "D": "listed"},
        "JyokenInfoSyubetuCD": {"11": "2yo", "12": "3yo", "13": "3yo+", "14": "4yo+"},
        "JyokenInfoJyokenCD0": {"701": "newcomer", "703": "maiden", "005": "class1", "010": "class2", "016": "class3", "999": "open"},
        "JyokenInfoJyokenCD1": {"701": "newcomer", "703": "maiden", "005": "class1", "010": "class2", "016": "class3", "999": "open"},
        "JyokenInfoJyokenCD2": {"701": "newcomer", "703": "maiden", "005": "class1", "010": "class2", "016": "class3", "999": "open"},
        "JyokenInfoJyokenCD3": {"701": "newcomer", "703": "maiden", "005": "class1", "010": "class2", "016": "class3", "999": "open"},
        "JyokenInfoJyokenCD4": {"701": "newcomer", "703": "maiden", "005": "class1", "010": "class2", "016": "class3", "999": "open"},
        "Honsyokin0": {},
        "JyokenInfoKigoCD": {},
        "JyokenInfoJyuryoCD": {},
        "CourseKubunCD": {},
        "headDataKubun": {"7": "final JRA data"},
    }
    rows = []
    for field, mapping in maps.items():
        if field not in races:
            continue
        counts = races[field].fillna("<NULL>").astype(str).value_counts(dropna=False)
        for code, count in counts.items():
            code = str(code).strip()
            if field == "TrackCD":
                number = pd.to_numeric(pd.Series([code]), errors="coerce").iloc[0]
                internal = "turf" if pd.notna(number) and 10 <= number <= 22 else "dirt" if pd.notna(number) and 23 <= number <= 29 else "jump" if pd.notna(number) and 51 <= number <= 59 else "unknown"
            elif field == "idJyoCD":
                internal = COURSES.get(code.zfill(2), "unknown")
            elif field == "Honsyokin0":
                internal = "raw amount; local adapter documents 100-yen units"
            else:
                internal = mapping.get(code, "unknown")
            rows.append(
                {
                    "field": field,
                    "db_value": code,
                    "internal_interpretation": internal,
                    "official_interpretation": "UNVERIFIED",
                    "internal_official_match": "UNVERIFIED",
                    "count": int(count),
                    "primary_source": "Local schema/data and internal mapping only; official JRA-VAN code table not available in workspace",
                    "note": "Purse is not used as class classifier; amount unit and code meanings remain officially unverified.",
                }
            )
    return pd.DataFrame(rows)


def eligibility_audit(races: pd.DataFrame, old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    old_ids, new_ids = set(old["race_id"]), set(new["race_id"])
    out = races.copy()
    out["in_evaluation_period"] = out["date"].ge(AUDIT_START) & out["date"].lt(AUDIT_END)
    out["existing_prediction_present"] = out["race_id"].isin(old_ids)
    out["retrained_prediction_present"] = out["race_id"].isin(new_ids)
    out["audit_reason"] = np.select(
        [
            out["headDataKubun"].astype(str).isin(["A", "B"]),
            ~out["is_central_venue"],
            out["headDataKubun"].ne("7"),
            out["surface"].eq("jump"),
            out["class_label"].eq("maiden"),
            out["class_label"].eq("newcomer"),
            out["class_label"].eq("unknown"),
            out["eligible"],
        ],
        [
            "local_or_overseas_data_status_unverified",
            "noncentral_venue",
            "not_confirmed",
            "jump",
            "maiden",
            "newcomer",
            "unknown_class",
            "eligible_flat_1plus",
        ],
        default="other_ineligible",
    )
    return out[
        [
            "race_id", "date", "idJyoCD", "racecourse", "idRaceNum", "headDataKubun",
            "GradeCD", *[f"JyokenInfoJyokenCD{i}" for i in range(5)],
            "JyokenInfoSyubetuCD", "TrackCD", "surface", "class_label", "JyokenName",
            "Kyori", "Honsyokin0", "is_central_venue", "eligible", "in_evaluation_period",
            "existing_prediction_present", "retrained_prediction_present", "audit_reason",
        ]
    ]


def set_reconciliation(races: pd.DataFrame, old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    all_db = set(races["race_id"])
    central_jra = set(races.loc[races["is_central_venue"], "race_id"])
    eligible_all = set(races.loc[races["eligible"], "race_id"])
    eval_eligible = set(races.loc[races["eligible"] & races["date"].between(AUDIT_START, AUDIT_END - pd.Timedelta(days=1)), "race_id"])
    old_all = set(old["race_id"])
    old_eligible = set(old.loc[old["eligible"], "race_id"])
    new_eval = set(new["race_id"])
    named = {
        "db_all_database_races": all_db,
        "db_jra_central_all_dates": central_jra,
        "eligible_internal_mapping_all_dates": eligible_all,
        "eligible_evaluation_period": eval_eligible,
        "existing_scenario0_evaluation_period": old_all,
        "existing_eligible_common": old_eligible,
        "retrained_evaluation_period": new_eval,
        "evaluation_valid_omitted_from_retrained": eval_eligible - new_eval,
        "evaluation_newly_added_vs_existing": new_eval - old_eligible,
        "existing_predictions_ineligible": old_all - old_eligible,
    }
    union = set().union(*named.values())
    rows = [
        {
            "record_type": "membership",
            "set_name": "",
            "other_set": "",
            "race_id": race_id,
            **{name: race_id in values for name, values in named.items()},
            "count": np.nan,
            "intersection_count": np.nan,
            "difference_count": np.nan,
        }
        for race_id in sorted(union)
    ]
    for name, values in named.items():
        rows.append(
            {
                "record_type": "set_summary",
                "set_name": name,
                "other_set": "",
                "race_id": "",
                **{column: np.nan for column in named},
                "count": len(values),
                "intersection_count": np.nan,
                "difference_count": np.nan,
            }
        )
    pairs = [
        ("eligible_evaluation_period", "retrained_evaluation_period"),
        ("existing_scenario0_evaluation_period", "existing_eligible_common"),
        ("retrained_evaluation_period", "existing_eligible_common"),
        ("eligible_internal_mapping_all_dates", "existing_eligible_common"),
    ]
    for left, right in pairs:
        a, b = named[left], named[right]
        rows.append(
            {
                "record_type": "set_difference",
                "set_name": left,
                "other_set": right,
                "race_id": "",
                **{column: np.nan for column in named},
                "count": np.nan,
                "intersection_count": len(a & b),
                "difference_count": len(a - b),
            }
        )
        for rid in sorted(a - b):
            rows.append(
                {
                    "record_type": "difference_race_id",
                    "set_name": left,
                    "other_set": right,
                    "race_id": rid,
                    **{column: np.nan for column in named},
                    "count": np.nan,
                    "intersection_count": np.nan,
                    "difference_count": np.nan,
                }
            )
    return pd.DataFrame(rows)


def monthly_walkforward_audit(races: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    log = pd.read_csv(TRAINING_LOG)
    log["prediction_month"] = log["prediction_month"].astype(str)
    race_dates = pd.to_datetime(new["date"])
    actual = new.assign(month=race_dates.dt.to_period("M").astype(str)).groupby("month")["race_id"].nunique()
    log["actual_test_races"] = log["prediction_month"].map(actual).fillna(0).astype(int)
    eligible = races[races["eligible"]][["race_id", "date"]].drop_duplicates("race_id")
    calibration_observed_start = pd.to_datetime(log["calibration_start"])
    calibration_end = pd.to_datetime(log["calibration_end"])
    test_start = pd.to_datetime(log["prediction_month"] + "-01")
    calibration_start = test_start - pd.DateOffset(months=3)
    log["calibration_observed_first_date"] = calibration_observed_start.dt.strftime("%Y-%m-%d")
    log["calibration_observed_last_date"] = calibration_end.dt.strftime("%Y-%m-%d")
    log["calibration_window_nominal_start"] = calibration_start.dt.strftime("%Y-%m-%d")
    log["calibration_model_train_start"] = log["train_start"]
    log["calibration_model_train_end"] = (calibration_start - pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
    log["calibration_model_train_races_derived"] = [
        eligible["race_id"].nunique() if pd.isna(start) else eligible.loc[eligible["date"].lt(start), "race_id"].nunique()
        for start in calibration_start
    ]
    log["calibration_window_races_derived"] = [
        eligible.loc[eligible["date"].between(start, end, inclusive="left"), "race_id"].nunique()
        for start, end in zip(calibration_start, test_start)
    ]
    log["calibration_model_train_ends_before_window"] = pd.to_datetime(
        log["calibration_model_train_end"]
    ) < calibration_start
    log["final_ranker_includes_calibration_window"] = (
        pd.to_datetime(log["train_end"]) >= calibration_start
    )
    log["calibration_test_month_overlap"] = (
        calibration_end.dt.to_period("M").astype(str) >= log["prediction_month"]
    )
    log["train_ends_before_test_start"] = (
        pd.to_datetime(log["train_end"])
        < pd.to_datetime(log["prediction_month"] + "-01")
    )
    log["test_count_matches_predictions"] = log["actual_test_races"].eq(log["evaluation_races"])
    log["derived_calibration_count_matches_log"] = log["calibration_window_races_derived"].eq(
        log["calibration_races"]
    )
    log["temperature_grid_source"] = "fixed TEMPERATURES grid in ranker_walk_forward_backtest.py; no per-month tuning search recorded"
    log["calibration_semantics"] = (
        "Temperature-selection predictions are out-of-sample; final Ranker is then refit through test-month start, "
        "so calibration races are included in the final training set."
    )
    return log


def build_race_count_audit(
    races: pd.DataFrame, old: pd.DataFrame, new: pd.DataFrame, pay_races: set[str]
) -> pd.DataFrame:
    months = pd.period_range(AUDIT_START, AUDIT_END - pd.Timedelta(days=1), freq="M")
    eval_all = races[
        races["date"].ge(AUDIT_START) & races["date"].lt(AUDIT_END)
    ].copy()
    eval_races = eval_all[eval_all["is_central_venue"]].copy()
    eval_races["month"] = eval_races["date"].dt.to_period("M").astype(str)
    confirmed = eval_races[eval_races["headDataKubun"].astype(str).eq("7")]
    eval_all["month"] = eval_all["date"].dt.to_period("M").astype(str)
    old_month = old[["race_id", "date", "eligible"]].copy()
    old_month["month"] = pd.to_datetime(old_month["date"]).dt.to_period("M").astype(str)
    new_month = new[["race_id", "date"]].drop_duplicates("race_id").copy()
    new_month["month"] = pd.to_datetime(new_month["date"]).dt.to_period("M").astype(str)
    eligible_month = eval_races[eval_races["eligible"]]
    rows = []
    for month in months.astype(str):
        group = eval_races[eval_races["month"].eq(month)]
        all_group = eval_all[eval_all["month"].eq(month)]
        conf = confirmed[confirmed["month"].eq(month)]
        eligible = eligible_month[eligible_month["month"].eq(month)]
        old_all = old_month[old_month["month"].eq(month)]
        old_valid = old_all[old_all["eligible"]]
        new_count = new_month.loc[new_month["month"].eq(month), "race_id"].nunique()
        rows.append(
            {
                "year_month": month,
                "db_registered_all_races": all_group["race_id"].nunique(),
                "db_registered_central10_races": group["race_id"].nunique(),
                "db_local_overseas_status_A_B": all_group.loc[
                    all_group["headDataKubun"].astype(str).isin(["A", "B"]), "race_id"
                ].nunique(),
                "confirmed_races": conf["race_id"].nunique(),
                "eligible_flat_1plus_internal_mapping": eligible["race_id"].nunique(),
                "maiden_races_confirmed": conf.loc[conf["class_label"].eq("maiden"), "race_id"].nunique(),
                "newcomer_races_confirmed": conf.loc[conf["class_label"].eq("newcomer"), "race_id"].nunique(),
                "jump_races_confirmed": conf.loc[conf["surface"].eq("jump"), "race_id"].nunique(),
                "unknown_class_or_track_races_confirmed": conf.loc[
                    conf["class_label"].eq("unknown") | conf["surface"].eq("unknown"), "race_id"
                ].nunique(),
                "flat_1plus_target_races": eligible["race_id"].nunique(),
                "feature_and_walkforward_predictions": new_count,
                "existing_scenario0_prediction_races": old_all["race_id"].nunique(),
                "target_races_with_payout_record": len(set(eligible["race_id"]) & pay_races),
                "existing_prediction_races_with_payout_record": len(set(old_all["race_id"]) & pay_races),
                "eligible_races_missing_from_existing_predictions": len(
                    set(eligible["race_id"]) - set(old_valid["race_id"])
                ),
                "existing_predictions_ineligible_by_internal_filter": len(
                    set(old_all["race_id"]) - set(eligible["race_id"])
                ),
            }
        )
    return pd.DataFrame(rows)


def feature_leakage_audit(common: pd.DataFrame, added: pd.DataFrame) -> pd.DataFrame:
    integrity = pd.read_csv(FEATURE_INTEGRITY).set_index("feature")
    rows = []
    for feature in FEATURES:
        if feature.startswith("rv_"):
            source = "raceverse/review/features.py + review/profile_model.py"
            asof = "Recent-run values are shifted one run; profiles use strictly earlier dates (< target date)."
            risk = "LOW_BY_CODE; complete source-to-feature lineage not independently reproduced for every row"
        elif feature.startswith("v3_going"):
            source = "raceverse/v3/going.py; selected scenario columns in v3 ablation assembly"
            asof = "Horse going aptitude aggregates earlier dates; conditional scenario selection uses actual target going in scenario=0."
            risk = "CONDITIONAL_INFORMATION; target-day going is not reliably known before the race"
        elif feature.startswith("v3_ext"):
            source = "raceverse/v3/external.py"
            asof = "External starts and calibration JRA pairs are limited to dates before the target month/day."
            risk = "LOW_BY_CODE; official overseas normalization is intentionally unavailable"
        elif feature in {"race_first_prize", "race_total_top5_prize_log"} or "prize" in feature:
            source = "src/backtest.py race history and current NL_RA_RACE purse fields"
            asof = "Prior-race prize fields are historical; current race purse is a scheduled-condition field."
            risk = "VERIFY_PUBLICATION_AS_OF; code uses current race metadata; no historical publication timestamp audit"
        elif "winner_strength" in feature or "field_strength" in feature or "opponent" in feature:
            source = "src/backtest.py sequential race-history/statistics"
            asof = "Race updates are buffered until all runners in the same race have features built."
            risk = "LOW_BY_CODE; historical result ingestion timestamp not separately verified"
        else:
            source = "src/backtest.py sequential pre-race feature builder"
            asof = "Feature values are emitted before current-race outcome updates; prior-run windows are consumed."
            risk = "LOW_BY_CODE; individual raw-field publication times not available"
        rows.append(
            {
                "feature": feature,
                "feature_source_group": integrity.loc[feature, "source_group"] if feature in integrity.index else "UNVERIFIED",
                "generator": source,
                "reference_period_or_logic": asof,
                "available_before_race": "CONDITIONAL/UNVERIFIED" if feature.startswith("v3_going") or "prize" in feature else "CODE_PATH_ONLY",
                "leak_risk": risk,
                "missing_rate_all": float(integrity.loc[feature, "missing_pct"]) if feature in integrity.index else np.nan,
                "common_missing_rate": float(common[feature].isna().mean()),
                "added_missing_rate": float(added[feature].isna().mean()),
                "common_mean": float(pd.to_numeric(common[feature], errors="coerce").mean()),
                "added_mean": float(pd.to_numeric(added[feature], errors="coerce").mean()),
                "source_evidence": source,
            }
        )
    return pd.DataFrame(rows)


def plot_outputs(metrics: pd.DataFrame, conditions: pd.DataFrame, calibration_bins: pd.DataFrame) -> None:
    OUT.joinpath("figures").mkdir(parents=True, exist_ok=True)
    fig_dir = OUT / "figures"
    fig, ax = plt.subplots(figsize=(7, 4))
    values = metrics[metrics["cohort"].isin(["common", "added"])]
    ax.bar(values["cohort"], values["win_roi_pct"], color=["#3c78a8", "#e07a36"])
    ax.axhline(100, color="black", linewidth=1, linestyle="--")
    ax.set_ylabel("単勝ROI (%)")
    ax.set_title("既存予測との共通集合 vs 追加レース")
    fig.tight_layout()
    fig.savefig(fig_dir / "roi_by_cohort.png", dpi=150)
    plt.close(fig)

    for dimension, filename, title in (
        ("class_label", "performance_by_class.png", "クラス別・共通集合と追加集合"),
        ("distance_band", "performance_by_distance.png", "距離帯別・共通集合と追加集合"),
    ):
        subset = conditions[conditions["dimension"].eq(dimension)].copy()
        labels = sorted(set(subset["condition"]))
        x = np.arange(len(labels))
        fig, ax = plt.subplots(figsize=(9, 4.5))
        for offset, col, label in ((-0.18, "common_win_roi_pct", "共通"), (0.18, "added_win_roi_pct", "追加")):
            values = subset.set_index("condition")[col].reindex(labels)
            ax.bar(x + offset, values, width=0.36, label=label)
        ax.axhline(100, color="black", linewidth=1, linestyle="--")
        ax.set_xticks(x, labels, rotation=20, ha="right")
        ax.set_ylabel("単勝ROI (%)")
        ax.set_title(title)
        ax.legend()
        fig.tight_layout()
        fig.savefig(fig_dir / filename, dpi=150)
        plt.close(fig)

    bins = calibration_bins[
        calibration_bins["population"].eq("top1")
        & calibration_bins["binning"].eq("equal_frequency_10")
    ]
    detail = pd.read_csv(OUT / "calibration_reliability_bins.csv")
    detail = detail[
        detail["population"].eq("top1")
        & detail["binning"].eq("equal_frequency_10")
    ]
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], color="black", linestyle="--", label="完全校正")
    for (cohort, timing), group in detail.groupby(["cohort", "timing"]):
        ax.plot(group["mean_probability"], group["observed_rate"], marker="o", label=f"{cohort}/{timing}")
    ax.set_xlabel("予測Top1勝率")
    ax.set_ylabel("実際のTop1的中率")
    ax.set_title("Top1勝率の信頼度図（等頻度10bin）")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / "calibration_reliability.png", dpi=150)
    plt.close(fig)


def write_summary(
    metrics: pd.DataFrame,
    reconcile: pd.DataFrame,
    monthly: pd.DataFrame,
    paired: pd.DataFrame,
    calibration: pd.DataFrame,
    distributions: pd.DataFrame,
    quality: pd.DataFrame,
    standards: pd.DataFrame,
) -> None:
    metric = metrics.set_index("cohort")
    recon = reconcile[reconcile["record_type"].eq("set_summary")].set_index("set_name")["count"]
    paired_lines = "\n".join(
        f"| {r.metric} | {r.difference_retrained_minus_existing:.6f} | [{r.ci95_low:.6f}, {r.ci95_high:.6f}] |"
        for r in paired.itertuples()
    )
    concentration = pd.read_csv(OUT / "high_payout_contribution.csv")
    concentration_summary = concentration[
        concentration["record_type"].isin(["cohort_summary", "paired_delta_summary"])
    ]
    concentration_lines = "\n".join(
        f"| {r.cohort} | {r.total_return_yen:,.0f} | {r.top1_winner_return_share:.1%} | {r.top5_winner_return_share:.1%} | {r.top10_winner_return_share:.1%} |"
        if r.record_type == "cohort_summary"
        else f"| {r.cohort} (net Δ {r.total_return_yen:,.0f} yen) | — | {r.top1_absolute_delta_share:.1%} | {r.top5_absolute_delta_share:.1%} | {r.top10_absolute_delta_share:.1%} |"
        for r in concentration_summary.itertuples()
    )
    cal_lines = "\n".join(
        f"| {r.cohort} | {r.timing} | {r.population} | {r.binning} | {r.ece:.6f} | {r.overall_mean_probability:.4f} | {r.overall_observed_rate:.4f} |"
        for r in calibration.itertuples()
    )
    top_features = distributions[distributions["variable_type"].eq("feature")].copy()
    top_features["abs_smd"] = top_features["standardized_mean_difference"].abs()
    top_features = top_features.sort_values("abs_smd", ascending=False).head(10)
    feature_lines = "\n".join(
        f"| {r.variable} | {r.standardized_mean_difference:.3f} | {r.psi_common_deciles:.3f} |"
        for r in top_features.itertuples()
    )
    top_quality = quality.sort_values("count", ascending=False)
    quality_lines = "\n".join(f"| {r.issue} | {r.count:,} | {r.evidence} |" for r in top_quality.itertuples())
    conditions = pd.read_csv(OUT / "metrics_by_cohort_conditions.csv")
    def pct_or_dash(value: float) -> str:
        return f"{value:.2f}%" if pd.notna(value) else "—"

    def points_or_dash(value: float) -> str:
        return f"{value:+.2f}pt" if pd.notna(value) else "—"

    class_rows = conditions[conditions["dimension"].eq("class_label")]
    class_lines = "\n".join(
        f"| {r.condition} | {int(r.common_races) if pd.notna(r.common_races) else 0:,} | {int(r.added_races) if pd.notna(r.added_races) else 0:,} | {pct_or_dash(r.common_win_roi_pct)} | {pct_or_dash(r.added_win_roi_pct)} | {points_or_dash(r.win_roi_difference_pt)} |"
        for r in class_rows.itertuples()
    )
    year_rows = conditions[conditions["dimension"].eq("year")]
    year_lines = "\n".join(
        f"| {r.condition} | {int(r.common_races) if pd.notna(r.common_races) else 0:,} | {int(r.added_races) if pd.notna(r.added_races) else 0:,} | {pct_or_dash(r.common_win_roi_pct)} | {pct_or_dash(r.added_win_roi_pct)} | {points_or_dash(r.win_roi_difference_pt)} |"
        for r in year_rows.itertuples()
    )
    standard_lines = "\n".join(
        f"| {r['standardization_dimension']} | {r['added_raw_roi_pct']:.2f}% | {r['added_roi_standardized_to_common_composition_pct']:.2f}% | {r['standardized_roi_change_pt']:+.2f}pt | {r['matched_common_share_pct']:.1f}% | {'LOW SUPPORT' if r['insufficient_support_warning'] else 'OK'} |"
        for r in standards
    )
    lines = [
        "# RACEVERSE v3 データ・評価基盤監査",
        "",
        "監査専用の読み取り処理で生成。DBは `mode=ro` で参照し、学習済みモデル・既存予測・特徴量定義は変更していない。",
        "公式JRA-VANコード表をこの環境で一次資料として取得・確認できなかったため、公式解釈は `UNVERIFIED`。内部クラス対応で算出した数値は暫定値。",
        "",
        "## 1. エグゼクティブサマリー",
        "",
        f"- 評価対象は2021-09-04〜2026-08-30。DBの内部対応表上、適格9,391レース、既存scenario=0予測との共通5,976、追加3,415。",
        f"- 共通集合は既存予測Top1 ROI {metric.loc['common','win_roi_pct']:.2f}%、再学習予測 {metric.loc['common_retrained','win_roi_pct']:.2f}%。追加集合ROIは {metric.loc['added','win_roi_pct']:.2f}%。",
        "- 27,669は2012年以降全期間の暫定適格数、9,391は評価期間だけの適格数。期間が異なるため直接差し引かない。",
        "- 追加3,415件の低ROIについて、条件構成と条件内差を別集計した。標準化は単一条件軸ごとの記述的比較であり因果推論ではない。",
        "- 温度校正の既存実装はRunner行単位のBrierを最小化する。既報ECEはRunner ECEでありTop1校正を表さない。Top1は別計算した。",
        "- 最大の評価上の制約は、公式クラスコードの独立照合不能、scenario=0が確定馬場を使う条件付き評価、現在のクラス・賞金データの公表時点不明。",
        "",
        "## 2. 対象レースの正当性 / コード照合",
        "",
        "抽出は確定データ `headDataKubun=7`、中央10場コード01–10、TrackCD芝10–22またはダート23–29、内部クラス対応でclass1以上。障害51–59、新馬、未勝利、unknownは対象外。内部コード定義は `raceverse/review/classes.py`、`raceverse/adapters/race_data.py` と `docs/race_class_mapping.md` を参照するが、公式一次資料の照合ではない。",
        "`Honsyokin0`（1着賞金）は内部アダプタ文書では100円単位とされるが、公式仕様を照合できていない。レース選定はこの賞金額をクラス判定の代替にせず、条件/Gradeコードから判定する。",
        "これはコード上の暫定判定で、JRA-VAN公式コード表との一致を証明したものではない。クラス・競走種別・年齢・コース・TrackCD全distinct値は `class_code_mapping_audit.csv` に列挙した。",
        "",
        "| 内部クラス | 評価期間のレース数 | 解釈上の注意 |",
        "|---|---:|---|",
    ]
    by_class = pd.read_csv(OUT / "race_eligibility_audit.csv")
    period = by_class[
        by_class["in_evaluation_period"]
        & by_class["is_central_venue"]
        & by_class["headDataKubun"].astype(str).eq("7")
    ]
    for label, group in period.groupby("class_label", dropna=False):
        lines.append(f"| {label} | {group['race_id'].nunique():,} | 公式対応はUNVERIFIED |")
    lines += [
        "",
        "### Q1: 新馬・未勝利・障害・地方・海外の混入",
        "",
        "予測レースIDをDBの開催主体・TrackCD・内部クラス判定へ照合した。内部判定上、再学習対象は平地class1以上に限定され、新馬・未勝利・障害は0件。中央10場コードへの限定で地方・海外主催レースは対象外。公式コード対応が未照合のため『公式定義で混入ゼロ』とは断定しない。",
        "地方・海外の過去走利用は別チャネルで、`v3_ext_*` が利用可能な地方走を時計換算して能力プロファイルへ加える実装。海外は標準時計不足により能力寄与せず、直近3走の件数特徴に反映する。地方・海外レースそのものをJRA予測対象とする処理とは別。",
        "",
        "## 3. 集合の完全性 / レース数の照合",
        "",
        f"- DB内全レース（2012–2026-08-30、全開催区分）: {recon['db_all_database_races']:,.0f}",
        f"- DB内中央10場レース（同期間）: {recon['db_jra_central_all_dates']:,.0f}",
        f"- 全期間の暫定適格レース: {recon['eligible_internal_mapping_all_dates']:,.0f}",
        f"- 評価期間の暫定適格レース: {recon['eligible_evaluation_period']:,.0f}",
        f"- 既存scenario=0予測レース: {recon['existing_scenario0_evaluation_period']:,.0f}",
        f"- 既存予測の適格共通集合: {recon['existing_eligible_common']:,.0f}",
        f"- 再学習の評価期間予測: {recon['retrained_evaluation_period']:,.0f}",
        f"- 適格だが再学習予測から漏れたレース: {recon['evaluation_valid_omitted_from_retrained']:,.0f}",
        f"- 再学習で新たに加わったレース: {recon['evaluation_newly_added_vs_existing']:,.0f}",
        f"- 既存予測に含まれる内部判定不適格レース: {recon['existing_predictions_ineligible']:,.0f}",
        "",
        "月別DB件数では全レコードと中央10場の件数を分け、headDataKubun A/Bも別列にした。これらのステータスの公式意味は未照合。したがって27,669/9,391/5,976/3,415は集合演算としては整合する（27,669は全期間の中央10場適格レース、残りは評価期間）。2021-09〜2026-08の評価対象では9,391−5,976=3,415、再学習の欠落は0。",
        "race ID単位の全差集合・所属フラグは `race_set_reconciliation.csv`、各レースの内部選定理由は `race_eligibility_audit.csv` に保存。",
        "",
        "## 4. データ品質 / 払戻",
        "",
        "`data_quality_audit.csv` に重複、Top1数、払戻一致、予測行と頭数、払戻レコード欠落、確定着順・IJyoCDの件数とrace_idを保存。払戻はNL_HR_PAYの単勝・複勝配当（円）と各runner馬番で再結合し、Top1を1レース100円としてROIを算出した。複勝ROIはTop1馬への複勝1点。",
        "オッズはJRA-VAN Oddsの0.1倍単位を10で割って表示。prediction_rankはParquetに保存された一意順位を使う。候補同点を含むrank tieの決定は保存済み予測より前の行順に依存する可能性があり、rank生成処理の履歴を全期間で完全には復元できない。",
        "",
        "| Check | 異常件数 |",
        "|---|---:|",
        *quality_lines.splitlines(),
        "",
        "予測対象レースに紐づく取消・除外等と思われる非正着順行とraw IJyoCDは `data_quality_issue_details.csv` に馬単位で保存。raw IJyoCDの公式意味は未照合。評価対象9,391レースでは、こうした行は予測ランナーに入らず、予測runner数と格納field_sizeは一致した。",
        "",
        "## 5. Walk-forwardの正当性",
        "",
        "`monthly_walkforward_audit.csv` は60か月の学習終了日、直前3か月校正窓、対象月、レース数、温度を再照合した。既存コードでは校正用モデルは校正期間開始前で学習し、校正期間を予測して温度を選び、その後テスト月開始直前までの全履歴で最終Rankerを再学習する。よって校正期間の予測はout-of-sampleだが、校正レース自体は最終Ranker学習に含まれる。これは校正データと最終学習が完全に独立という意味ではない。",
        "温度候補はコード上の固定グリッド。モデル・ハイパーパラメータの月ごとの探索は記録されていない。`scenario=0`は実際の確定馬場を使う条件付き評価で、レース前に確定馬場が不明なケースの実運用性能ではない。",
        "",
        "## 6. 時系列リーク / 特徴量",
        "",
        "選択入力はselected74＋CXから `last3_race_first_prize` と斤量補正5列を除いた115列で、重複なし。全115列の欠損率・特徴源・時間制約と不確実性を `feature_leakage_audit.csv` に記載。",
        "レビュー系能力プロファイルは対象日より前の履歴だけ、going/externalの集計も過去日・過去月のみとするコードが確認できた。一方、全列の全予測行に対するas-of値を独立再生成して照合する証跡はなく、現時点で『115列にリークなし』と完全証明はできない。",
        "特に `v3_going_*` は過去走から適性を作るものの、scenario=0の列選択で対象レースの確定馬場を使う。これは結果ラベルの直接利用とは別だが、レース前情報だけの実運用評価には使えない。現走賞金額は条件メタデータとして使用され、事前公表時点の監査証跡がないため確認要。",
        "`career_places`, `recent5_win_rate`, `races_last_180d`, `races_last_365d` は過去走履歴から生成され、今回の115列に含まれる。過去の特徴選択除外との判断履歴はメタデータに保存されていないため、今回の採用理由の適否は未確定。",
        "",
        "## 7. 共通集合と追加レースの比較",
        "",
        "| Cohort | Races | Top1 hit | Win ROI | Place ROI | Avg odds | Top1 p | Winner LL | Runner LL | Runner Brier | AUC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cohort in ("common", "added", "common_retrained", "all_retrained"):
        r = metric.loc[cohort]
        lines.append(
            f"| {cohort} | {r.races:,.0f} | {r.top1_hit_rate:.2%} | {r.win_roi_pct:.2f}% | {r.place_roi_pct:.2f}% | {r.mean_top1_win_odds:.2f} | {r.mean_top1_probability:.4f} | {r.winner_logloss:.5f} | {r.runner_logloss:.5f} | {r.runner_brier:.5f} | {r.auc:.5f} |"
        )
    lines += [
        "",
        "### クラス別ROI（内部対応・暫定）",
        "",
        "| Class | Common R | Added R | Common ROI | Added ROI | 差 |",
        "|---|---:|---:|---:|---:|---:|",
        *class_lines.splitlines(),
        "",
        "### 年別ROI",
        "",
        "| Year | Common R | Added R | Common ROI | Added ROI | 差 |",
        "|---|---:|---:|---:|---:|---:|",
        *year_lines.splitlines(),
        "",
        "### Q3–Q4: 追加3,415レースのROIと構成差",
        "",
        "追加3,415件のうち3,413件（99.94%）が内部class1、2件がclass2で、class3以上は0件。共通集合ではclass1が1,234/5,976（20.65%）にとどまる。class1内のROIは共通77.89%、追加76.17%（差-1.72pt）で、追加全体76.19%は追加class1 ROIとほぼ同じ。したがって、集計ROIの差は両群のクラス構成が大きく異なることと整合するが、純粋な因果効果とは断定できない。",
        "追加集合の年別ROI差は2022–2024に負、2025に小幅正、2026は追加1レースだけで評価不能に近い。年別・条件別件数は `metrics_by_cohort_conditions.csv`。特に2026年の差を年次傾向として解釈しない。",
        "単一軸の構成比標準化は50レース以上ある共有層のみで算出し、共通集合のうち使えた割合を併記する。class軸は追加class2が2件のみのため、共通集合の20.6%しか共有層で覆わず、標準化値は結論に使えない。構成比差は条件内比較と区別する。",
        "",
        "| 標準化軸 | 追加Raw ROI | 共通構成比へ標準化 | 変化 | 共通集合の共有層カバー率 | 判定 |",
        "|---|---:|---:|---:|---:|---|",
        *standard_lines.splitlines(),
        "",
        "同じレース条件内の性能差が残るかは `metrics_by_cohort_conditions.csv` を参照。50レース未満は警告。特徴分布SMD/PSI上位の差は探索的であり、性能悪化の因果要因とは断定しない。",
        "",
        "### 特徴量分布差 上位10（|SMD|順）",
        "",
        "| Feature | SMD (added-common) | PSI |",
        "|---|---:|---:|",
        *feature_lines.splitlines(),
        "",
        "## 8. 勝率校正",
        "",
        "既報 `ece_10_bins` はRunner単位の等幅10bin ECE。Top1 ECEとは別物。Top1では平均予測勝率と実績的中率の絶対差を少なくとも下回らないはずで、本監査はRunner/Top1を分けて等幅/等頻度binを出した。",
        "",
        "| Cohort | 温度 | Population | Binning | ECE | Avg p | Observed |",
        "|---|---|---|---|---:|---:|---:|",
        *cal_lines.splitlines(),
        "",
        "校正前確率は保存済みraw scoreを温度1でsoftmaxして復元。保存済み確率から月別温度を逆算し、再構成誤差を `temperature_inference.csv` に記録した。温度選定指標はrunner-row Brierであり、レースごとの等重みTop1 ECE最適化ではない。",
        "",
        "## 9. 再学習差の統計的不確実性",
        "",
        f"共通集合{recon['existing_eligible_common']:,.0f}レースで、同じ日付をペアとして10,000回再標本化。AUCの区間は1,024-bin histogram bootstrapで、exact point AUCとの差をCSVに記録。",
        "",
        "| Metric | Retrained − existing | 95% cluster bootstrap CI |",
        "|---|---:|---:|",
        *paired_lines.splitlines(),
        "",
        "区間が0を含む指標は、統計的な改善・悪化を断定しない。ROI差はTop1の払戻を共有するため、高配当1件に敏感。差分ブートストラップは同じrace-date clusterを共有。",
        "",
        "### 高配当的中の集中度",
        "",
        "| Cohort | 総払戻 / net Δ | 最大1件 | 上位5件 | 上位10件 |",
        "|---|---:|---:|---:|---:|",
        *concentration_lines.splitlines(),
        "",
        "上位的中レースと共通集合での払戻差上位20件は `high_payout_contribution.csv`。ROI差が特定の高配当レースに集中しているかを確認できる。",
        "",
        "## 10. 性能悪化に関連する要因候補 TOP10",
        "",
        "1. **クラス構成**: 追加3,415件中3,413件がclass1。一方、共通集合はclass2以上を多く含む。最も明確なコホート構成差。",
        "2. **class1内のROI差**: 共通77.89%に対し追加76.17%（3,413件 vs 1,234件）。差は小さく、クラスタ区間を別途出していないため有意差とはいえない。",
        "3. **年別再現性**: 追加ROIは2022–24で共通より低く、2025は逆転。2026追加は1件で再現性根拠にならない。",
        "4. **Top1校正**: 追加 cohort の校正後平均Top1確率29.17%、実績26.94%（+2.23pt）。Top1 ECEは等幅2.25%、等頻度3.41%。",
        "5. **順位識別力**: 追加AUC 0.77852、共通既存0.77794。Runner Brier/Loglossも近く、追加コホートの一般的な順位識別が大きく崩れた証拠はない。",
        "6. **的中率**: 追加26.94%、共通28.63%。ROI差だけでなくTop1 hitにも低下があるが、pairedな群ではないので直接モデル効果ではない。",
        "7. **配当条件**: 追加のTop1平均単勝オッズ3.85、共通4.10。クラス構成・市場価格と絡む記述差で、単独原因とはいえない。",
        "8. **表面構成**: 共通構成比標準化でROIは74.33%（raw 76.19%）となり、芝/ダート構成が低ROIを説明する方向ではなかった。",
        "9. **距離・頭数・馬場・開催場構成**: 1軸標準化の変化は小さい（CSV参照）。これら単独で大きな差を説明する根拠は弱い。",
        "10. **特徴量分布**: `race_total_top5_prize_log`、対戦相手強度、基礎能力等のSMDが大きい。クラス・過去走構成の代理差である可能性が高く、リークや原因を意味しない。",
        "",
        "以上は同じ評価期間で発見した探索的な関連で、原因の断定や後付け賭け条件の採用には使わない。独立期間で事前定義した比較が必要。",
        "",
        "## 11. 修正が必要な問題 / Q&A",
        "",
        "- **P0**: 公式JRA-VANコード表との照合が未完了。内部判定レース集合の公式定義を確定できない。対象集合確定後に同じ月次walk-forwardを再評価する。",
        "- **P0（実運用評価）**: scenario=0は確定馬場に条件付けた評価。レース前に利用できない確定馬場を用いるため、運用ROIとして引用しない。",
        "- **P0/P1境界**: current purse/その他レースメタデータのレース前公表タイミング、および全115特徴の全行as-of一致は十分な証跡がなく未解決。",
        "- **P1**: 温度校正はRunner Brierベース。Top1勝率の校正評価・使用目的と区別する。",
        "- **P2**: 追加コホートの構成標準化・分布差に基づくモデル改善は別の未使用期間で検証する。",
        "",
        f"- Q2: 27,669/9,391/5,976/3,415は期間を区別すると集合として整合。`race_set_reconciliation.csv` に一覧と差集合。",
        "- Q5: paired bootstrapで区間が0を含む場合、統計的悪化とは断定できない。",
        "- Q6: 明白な未来の勝敗参照を生む箇所は確認していないが、全115列の独立as-of再生成までは未実施。リークなしの完全証明ではない。",
        "- Q7: Runner校正指標の計算は既存実装どおり。過去のECEをTop1校正と解釈するのは誤り。Top1の独立結果は上表・CSV。",
        "- Q8: 80.87%は特定の内部適格条件、JRA DB払戻、Top1一律100円、確定馬場シナリオ0による条件付き履歴評価。公式コード未照合・実運用情報差があり、一般的な実運用ROIとしての信頼度は限定的。",
        "- Q9: まず公式コード対応・事前情報as-of保証・レース集合を確定し、確定馬場ではない予測時点情報で再評価。その後、未使用期間でコホート・校正・能力不確実性を検証する。",
        "- RACEVERSEシミュレータ形式か: いいえ。この監査のROIはRankerのTop1予測馬に各レース100円を賭け、DBの単勝払戻で集計したもの。`raceverse.simulator.simulate_race` による1万回のレースシミュレーションや `base/formation/pace` の各性能レベルは使用していないため、RACEVERSEシミュレータのROIとは区別する。",
        "",
        "## 12. 成果物",
        "",
        "入力データ不足または未検証で確定できない事項はCSV/本文に `UNVERIFIED` として明示。詳細は `remediation_plan.md`。",
    ]
    (OUT / "audit_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_remediation() -> None:
    text = """# 修正・再評価計画

監査ではモデル・特徴量・DBを変更していない。以下は根拠確認後に実施する手順。

| Priority | 問題 | 根拠 / 影響 | 修正方針 | 確認方法 |
|---|---|---|---|---|
| P0 | JRA-VAN公式コード対応未確定 | 内部クラス表だけで27,669全期間、9,391評価期間を暫定選定 | 公式コード表の版・適用期間を入手し、コード・制度変更を照合。非公式推定で補正しない | 全レースの選定差分、分類不明0を確認後に評価集合を再生成 |
| P0 | scenario=0が確定馬場を使う | `v3_going_*` scenario選択・馬場適性評価が確定値に条件付けられる | 本番情報だけのシナリオ評価を別実験として作る。scenario=0結果は条件付き評価と明記 | 情報時点を固定した予測値を使いwalk-forward再評価 |
| P0/P1 | レースメタデータと115特徴のas-of完全証跡不足 | current purseの公開時点、全行のraw lineageは未確認 | 予測時点スナップショットとfeature lineageを保存し、全対象行で日付境界をassert | 各feature source date < target date、current conditionの公開日時<=prediction cutoffをテスト |
| P1 | 既報ECEがRunner単位 | 既報ECE(10bin)はrunner-row平均 | Top1とRunner ECE、等幅/等頻度を分離して報告 | reliability bins・ECEとTop1のmean-p差を自動テスト |
| P1 | 条件構成と条件内性能が混在 | 追加コホートは共通集合と異なる。単軸標準化は交絡を解消しない | 事前定義strataと共通サポートを固定し、未使用期間で再現性検証 | 年別の効果方向・信頼区間、標準化重みの有効件数を確認 |
| P2 | 追加集合の特徴分布シフト | SMD/PSIは探索的・予測的な診断 | 追加特徴や除外条件はすぐ変更せず、仮説を登録して別期間で試験 | 事前登録した比較でROIだけでなくLogloss/Brierと区間を評価 |

## 再評価の順序

1. 公式クラス/競走場/TrackCDコード表の版を固定し、内部解釈との差分を確定する。
2. 公式定義で評価対象・除外レース集合を作り、レース単位で一意性、出走・払戻結合、取消/除外/中止を検証する。
3. 予測時点で利用可能な情報だけから特徴量を再構成する。scenario=0は別の条件付き評価として維持し、実運用性能と混合しない。
4. 115特徴と学習・校正・テスト窓を監査テストで固定する。
5. 既存モデルの単純フィルター結果と、修正条件による再学習結果を別表にする。純粋なモデル比較は同一レース集合に限定する。
6. 指標と条件を事前定義し、未使用ホールドアウト期間で一度だけ確認する。
"""
    (OUT / "remediation_plan.md").write_text(text, encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    races = load_races()
    old, new = load_predictions(races)
    win, place, pay_races = load_payments()
    old, new = attach_returns(old, win, place), attach_returns(new, win, place)

    features = FEATURES
    if len(features) != 115 or len(set(features)) != 115:
        raise RuntimeError(f"Expected 115 unique model inputs; got {len(features)}")
    if EXCLUDED_FEATURES.intersection(features):
        raise RuntimeError("An explicitly excluded feature is still present in the 115 model inputs")
    missing = [feature for feature in features if feature not in new]
    if missing:
        raise RuntimeError(f"Missing prediction features: {missing}")
    if new.duplicated(["race_id", "horse_id"]).any():
        raise RuntimeError("Duplicate retrained race/horse rows")

    eligible_all = set(races.loc[races["eligible"], "race_id"])
    eligible_eval = set(
        races.loc[
            races["eligible"] & races["date"].ge(AUDIT_START) & races["date"].lt(AUDIT_END),
            "race_id",
        ]
    )
    old_eligible = set(old.loc[old["eligible"], "race_id"])
    new_ids = set(new["race_id"])
    if len(eligible_all) != 27_669 or len(eligible_eval) != 9_391:
        raise RuntimeError(
            f"Unexpected cohort counts: all={len(eligible_all)}, eval={len(eligible_eval)}"
        )
    if len(old_eligible) != 5_976 or len(new_ids) != 9_391:
        raise RuntimeError(f"Unexpected prediction cohorts: common={len(old_eligible)}, new={len(new_ids)}")
    if eligible_eval != new_ids:
        raise RuntimeError(
            f"Evaluation prediction set mismatch: omitted={len(eligible_eval-new_ids)}, "
            f"extra={len(new_ids-eligible_eval)}"
        )

    old_eligible_df = old[old["eligible"]].copy()
    common_old = old_eligible_df[old_eligible_df["race_id"].isin(new_ids)].copy()
    common_new = new[new["race_id"].isin(old_eligible)].copy()
    added = new[~new["race_id"].isin(old_eligible)].copy()
    common_old = add_unscaled_probabilities(common_old)
    common_new = add_unscaled_probabilities(common_new)
    added = add_unscaled_probabilities(added)
    full_new = add_unscaled_probabilities(new)

    cohort_metrics = pd.DataFrame(
        [
            metric_row(common_old, "common"),
            metric_row(added, "added"),
            metric_row(common_new, "common_retrained"),
            metric_row(full_new, "all_retrained"),
        ]
    )
    cohort_metrics.to_csv(OUT / "additional_races_analysis.csv", index=False, encoding="utf-8-sig")

    eligibility_audit(races, old, new).to_csv(
        OUT / "race_eligibility_audit.csv", index=False, encoding="utf-8-sig"
    )
    set_reconciliation(races, old, new).to_csv(
        OUT / "race_set_reconciliation.csv", index=False, encoding="utf-8-sig"
    )
    code_mapping_audit(races).to_csv(
        OUT / "class_code_mapping_audit.csv", index=False, encoding="utf-8-sig"
    )
    quality, quality_details = data_quality_audit(old, new, races, pay_races)
    quality.to_csv(OUT / "data_quality_audit.csv", index=False, encoding="utf-8-sig")
    quality_details.to_csv(
        OUT / "data_quality_issue_details.csv", index=False, encoding="utf-8-sig"
    )

    monthly = monthly_walkforward_audit(races, new)
    monthly.to_csv(OUT / "monthly_walkforward_audit.csv", index=False, encoding="utf-8-sig")
    temp_new = infer_temperature(new).assign(model="retrained")
    temp_old = infer_temperature(old).assign(model="existing")
    temperature_log = pd.read_csv(TRAINING_LOG)[["prediction_month", "temperature"]].rename(
        columns={"prediction_month": "month", "temperature": "logged_temperature"}
    )
    temp_new = temp_new.merge(temperature_log, on="month", how="left", validate="one_to_one")
    temp_new["temperature_abs_error_vs_log"] = (
        temp_new["temperature_inferred_from_saved_probabilities"] - temp_new["logged_temperature"]
    ).abs()
    pd.concat([temp_old, temp_new]).to_csv(
        OUT / "temperature_inference.csv", index=False, encoding="utf-8-sig"
    )

    feature_audit = feature_leakage_audit(common_new, added)
    feature_audit.to_csv(OUT / "feature_leakage_audit.csv", index=False, encoding="utf-8-sig")
    feature_integrity = pd.read_csv(FEATURE_INTEGRITY)
    (OUT / "selected115_features.csv").write_text(
        feature_integrity.to_csv(index=False), encoding="utf-8"
    )

    conditions = condition_metrics(common_old, added)
    conditions.to_csv(OUT / "metrics_by_cohort_conditions.csv", index=False, encoding="utf-8-sig")
    distribution = distribution_comparison(common_new, added)
    distribution.to_csv(
        OUT / "cohort_distribution_comparison.csv", index=False, encoding="utf-8-sig"
    )
    standards = standardized_roi(common_old, added)
    pd.DataFrame(standards).to_csv(
        OUT / "cohort_roi_standardization.csv", index=False, encoding="utf-8-sig"
    )

    calibration_cohorts = {
        "common_existing": common_old,
        "common_retrained": common_new,
        "added_retrained": added,
        "all_retrained": full_new,
    }
    calibration = calibration_outputs(calibration_cohorts)
    calibration.to_csv(OUT / "calibration_comparison.csv", index=False, encoding="utf-8-sig")

    paired = bootstrap_common(common_old, common_new)
    paired.to_csv(OUT / "paired_bootstrap_results.csv", index=False, encoding="utf-8-sig")
    high_payout_contribution(common_old, common_new, added).to_csv(
        OUT / "high_payout_contribution.csv", index=False, encoding="utf-8-sig"
    )

    race_counts = build_race_count_audit(races, old, new, pay_races)
    if len(race_counts) != 60:
        raise RuntimeError(f"Expected 60 monthly rows, got {len(race_counts)}")
    race_counts.to_csv(
        OUT / "race_count_audit.csv", index=False, encoding="utf-8-sig"
    )
    plot_outputs(cohort_metrics, conditions, calibration)
    write_summary(
        cohort_metrics,
        set_reconciliation(races, old, new),
        monthly,
        paired,
        calibration,
        distribution,
        quality,
        standards,
    )
    write_remediation()
    print(
        json.dumps(
            {
                "output": str(OUT),
                "eligible_all": len(eligible_all),
                "eligible_eval": len(eligible_eval),
                "existing_common": len(old_eligible),
                "added": len(added["race_id"].unique()),
                "outputs": sorted(p.name for p in OUT.iterdir()),
                "quality_issues": quality.set_index("issue")["count"].to_dict(),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
