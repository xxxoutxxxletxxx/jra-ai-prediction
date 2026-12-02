"""回顧基盤の検証レポート(docs/review_model_validation.md)とケーススタディを生成する。

入力は構築済みの回顧DB(python -m raceverse.review build)と既存race.db(読み取り専用)。
  python scripts/review_validation.py [--grid]    --grid は能力プロファイルの (k, 半減期) グリッド(数分かかる)を追加で実行
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from raceverse.config import DEFAULT_DB  # noqa: E402
from raceverse.review.aptitude import (AXES, AXIS_PARAMS, DISTANCE_BANDS, GOING_GROUPS, AptitudeParams, pre_race_aptitudes,  # noqa: E402
                                       prepare_aptitude_inputs)
from raceverse.review.intraday_variant import monthly_going_coefficients  # noqa: E402
from raceverse.review.profile_model import ProfileParams  # noqa: E402
from raceverse.review.weight_adjustment import consecutive_pairs, monthly_weight_coefficients  # noqa: E402
from raceverse.review.report import CLASS_JA, TRACK_NAMES, render_race_report  # noqa: E402
from raceverse.review.store import DEFAULT_REVIEW_DB  # noqa: E402
from raceverse.review.validation import profile_next_run_validation, winner_logloss  # noqa: E402

OUT_DOC = ROOT / "docs" / "review_model_validation.md"
OUT_CASES = ROOT / "reports" / "review" / "case_studies_2026-11.md"
CASE_NAMES = ["秋華賞", "菊花賞", "天皇賞（秋）", "アルゼンチン共和国杯"]


def md(frame: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    frame = frame.reset_index(drop=True)
    header = "| " + " | ".join(map(str, frame.columns)) + " |"
    rows = ["| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in row) + " |"
            for row in frame.itertuples(index=False, name=None)]
    return "\n".join([header, "|" + "---|" * len(frame.columns)] + rows)


def load(connection: sqlite3.Connection):
    race = pd.read_sql_query("SELECT * FROM review_race_features", connection, parse_dates=["race_date"])
    horse = pd.read_sql_query(
        "SELECT race_id, horse_id, finish, absolute_speed_figure, relative_to_class_figure, position_vs_gate_residual, "
        "late_speed_vs_field_s, late_speed_seconds FROM review_horse_race_features", connection)
    profile = pd.read_sql_query("SELECT race_id, horse_id, base_ability_seconds, observed_skill_seconds, prior_races "
                                "FROM review_horse_pre_race_profiles", connection)
    return race, horse, profile


def variant_effect(connection: sqlite3.Connection) -> pd.DataFrame:
    """勝ち時計残差のばらつきが馬場差補正で減るか(補正が実体を捉えている証拠)。"""
    rows = pd.read_sql_query(
        "SELECT substr(race_date,1,4) AS year, ref_time_class_s, winner_time_s, track_variant_review_s, track_variant_pre_s "
        "FROM review_race_features WHERE ref_time_class_s IS NOT NULL", connection)
    rows["resid"] = rows["winner_time_s"] / rows["ref_time_class_s"] - 1.0
    rows["after_review"] = (rows["winner_time_s"] - rows["track_variant_review_s"]) / rows["ref_time_class_s"] - 1.0
    pre = rows.dropna(subset=["track_variant_pre_s"])
    rows = rows.dropna(subset=["track_variant_review_s"])
    out = rows.groupby("year").agg(n=("resid", "size"), sd_raw=("resid", "std"), sd_after_review=("after_review", "std")).reset_index()
    out["reduction_review_pct"] = (1 - out["sd_after_review"] / out["sd_raw"]) * 100
    pre_sd = (pre.assign(a=(pre["winner_time_s"] - pre["track_variant_pre_s"]) / pre["ref_time_class_s"] - 1.0)
              .groupby("year").agg(sd_after_pre=("a", "std")).reset_index())
    out = out.merge(pre_sd, on="year")
    out["reduction_pre_pct"] = (1 - out["sd_after_pre"] / out["sd_raw"]) * 100
    return out


def next_run_regression(race: pd.DataFrame, horse: pd.DataFrame, profile: pd.DataFrame, connection: sqlite3.Connection) -> pd.DataFrame:
    """H7/H6 の探索的な確認: 次走の絶対時計指数を、今走の指数・事前能力・レースの時計水準で回帰(OLS, 2019年以降)。"""
    runs = horse.merge(race[["race_id", "race_date", "race_level_vs_class", "direct_comparison_count", "direct_beat_count"]], on="race_id")
    runs = runs.merge(profile[["race_id", "horse_id", "base_ability_seconds"]], on=["race_id", "horse_id"])
    runs = runs.sort_values(["horse_id", "race_date"])
    runs["next_figure"] = runs.groupby("horse_id")["absolute_speed_figure"].shift(-1).clip(-8, 6)
    runs["next_date"] = runs.groupby("horse_id")["race_date"].shift(-1)
    runs["cur"] = runs["absolute_speed_figure"].clip(-8, 6)
    runs["rel"] = runs["relative_to_class_figure"].clip(-8, 6)
    runs["beat_direct"] = ((runs["direct_beat_count"] > 0)).astype(float)
    sample = runs[(runs["race_date"] >= "2019-01-01") & runs["next_figure"].notna() & runs["cur"].notna()
                  & runs["base_ability_seconds"].notna() & runs["race_level_vs_class"].notna()
                  & ((runs["next_date"] - runs["race_date"]).dt.days <= 120)].copy()
    sample["race_level"] = sample["race_level_vs_class"].clip(-4, 4)
    sets = {
        "今走の絶対指数のみ": ["cur"],
        "+ 事前能力(プロファイル)": ["cur", "base_ability_seconds"],
        "+ クラス内指数": ["cur", "base_ability_seconds", "rel"],
        "+ レースの時計水準(z)": ["cur", "base_ability_seconds", "rel", "race_level"],
        "+ 同開催で上位クラス時計を上回った": ["cur", "base_ability_seconds", "rel", "race_level", "beat_direct"],
    }
    y = sample["next_figure"].to_numpy()
    rows = []
    for name, columns in sets.items():
        x = np.column_stack([np.ones(len(sample))] + [sample[c].to_numpy(dtype=float) for c in columns])
        beta, *_ = np.linalg.lstsq(x, y, rcond=None)
        residual = y - x @ beta
        sigma2 = residual @ residual / (len(y) - x.shape[1])
        se = np.sqrt(np.diag(sigma2 * np.linalg.inv(x.T @ x)))
        rows.append({"model": name, "n": len(y), "rmse": float(np.sqrt(np.mean(residual ** 2))),
                     "r2": float(1 - residual @ residual / np.sum((y - y.mean()) ** 2)),
                     "last_coef": float(beta[-1]), "last_t": float(beta[-1] / se[-1])})
    return pd.DataFrame(rows)


def winner_metrics(race: pd.DataFrame, horse: pd.DataFrame, profile: pd.DataFrame) -> pd.DataFrame:
    """現行baseと同じ窓(2021-09〜2026-09, 新馬・未勝利を除く)で、事前プロファイル softmax の勝ち馬Logloss。"""
    frame = horse.merge(race[["race_id", "race_date", "class_label"]], on="race_id").merge(
        profile[["race_id", "horse_id", "base_ability_seconds", "prior_races"]], on=["race_id", "horse_id"])
    frame = frame.rename(columns={"race_date": "date"})
    frame = frame[~frame["class_label"].isin(["newcomer", "maiden"])]
    rows = []
    for name, mask in {"全馬": frame["base_ability_seconds"].notna(),
                       "履歴ありの馬のみ(1走以上)": frame["base_ability_seconds"].notna() & (frame["prior_races"] >= 1)}.items():
        subset = frame[mask]
        result = winner_logloss(subset, "base_ability_seconds", "finish", "2021-08-31", "2021-09-01", "2026-09-30")
        rows.append({"対象": name, **result})
    return pd.DataFrame(rows)


def direct_examples(race: pd.DataFrame, connection: sqlite3.Connection, limit: int = 15) -> pd.DataFrame:
    cmp = pd.read_sql_query(
        "SELECT target_race_id, comparison_race_id, comparison_scope, condition_match_level, target_class, comparison_class, "
        "days_apart, raw_gap_s, adjusted_gap_s, comparison_quality, provenance_json FROM review_race_time_comparisons "
        "WHERE condition_match_level IN ('A0','A1') AND raw_gap_s > 0 AND adjusted_gap_s > 0", connection)
    meta = race.set_index("race_id")
    cmp["race_date"] = cmp["target_race_id"].map(meta["race_date"]).dt.strftime("%Y-%m-%d")
    cmp["track"] = cmp["target_race_id"].map(meta["track"]).map(TRACK_NAMES)
    cmp["course"] = cmp["target_race_id"].map(meta["surface"]).map({"turf": "芝", "dirt": "ダ"}) + cmp["target_race_id"].map(meta["distance_m"]).astype(int).astype(str)
    cmp["early_z_target/upper"] = [
        "/".join("-" if v is None else f"{v:+.1f}" for v in json.loads(p)["early_pace_z"])
        for p in cmp["provenance_json"]]
    cmp = cmp[cmp["target_class"].isin(["class1", "class2", "class3", "open"]) & (cmp["race_date"] >= "2025-01-01")]
    cmp = cmp.sort_values(["comparison_quality", "adjusted_gap_s"], ascending=False).head(limit)
    cmp["target_class"] = cmp["target_class"].map(CLASS_JA)
    cmp["comparison_class"] = cmp["comparison_class"].map(CLASS_JA)
    return cmp[["race_date", "track", "course", "target_race_id", "target_class", "comparison_class", "condition_match_level",
                "days_apart", "raw_gap_s", "adjusted_gap_s", "comparison_quality", "early_z_target/upper"]]


def rate_summary(race: pd.DataFrame, connection: sqlite3.Connection) -> pd.DataFrame:
    cmp = pd.read_sql_query("SELECT condition_match_level AS level, raw_gap_s, adjusted_gap_s, beat_higher_class_time AS beat_raw, "
                            "beat_higher_class_time_adjusted AS beat_adj FROM review_race_time_comparisons", connection)
    return cmp.groupby("level").agg(pairs=("raw_gap_s", "size"), beat_raw=("beat_raw", "mean"), beat_adj=("beat_adj", "mean"),
                                    median_raw_gap=("raw_gap_s", "median"), median_adj_gap=("adjusted_gap_s", "median")).reset_index()


def weight_validation(connection: sqlite3.Connection) -> tuple:
    """斤量補正: 係数(月次walk-forwardの各年1月時点)と、補正前後の「同一馬の連続2走の時計指数差」の分散・斤量差への傾き(2018年以降)。"""
    frame = pd.read_sql_query(
        "SELECT h.race_id, h.horse_id, r.race_date AS date, h.weight_carried_kg AS weight_carried, h.absolute_speed_figure, "
        "h.absolute_speed_figure_w55, h.weight_adjustment_s, r.ref_time_anchor_s "
        "FROM review_horse_race_features h JOIN review_race_features r USING (race_id) WHERE h.absolute_speed_figure IS NOT NULL",
        connection, parse_dates=["date"])
    coefficients = monthly_weight_coefficients(consecutive_pairs(frame), frame["date"])
    january = coefficients[(coefficients["month"].dt.month == 1) & coefficients["coef"].notna()].copy()
    january["seconds_per_kg_at_100s"] = january["coef"] * 100.0
    january["year"] = january["month"].dt.year
    table = january[["year", "coef", "se", "n_pairs", "seconds_per_kg_at_100s"]].rename(columns={"coef": "coef_frac_per_kg"})
    work = frame.sort_values(["horse_id", "date"])
    grouped = work.groupby("horse_id", sort=False)
    work["d_raw"] = work["absolute_speed_figure"] - grouped["absolute_speed_figure"].shift()
    work["d_adj"] = work["absolute_speed_figure_w55"] - grouped["absolute_speed_figure_w55"].shift()
    work["d_w"] = work["weight_carried"] - grouped["weight_carried"].shift()
    work["gap"] = (work["date"] - grouped["date"].shift()).dt.days
    pairs = work[(work["gap"] <= 70) & (work["d_raw"].abs() < 6) & work["d_w"].notna() & (work["date"] >= "2018-01-01")]
    slope = lambda y: float((pairs[y] * pairs["d_w"]).sum() / (pairs["d_w"] ** 2).sum())  # noqa: E731
    summary = pd.DataFrame([{
        "pairs": len(pairs), "weight_diff_sd_kg": float(pairs["d_w"].std()), "adjustment_sd_s": float(pairs["weight_adjustment_s"].std()),
        "slope_raw_s_per_kg": slope("d_raw"), "slope_adjusted_s_per_kg": slope("d_adj"),
        "var_raw": float(pairs["d_raw"].var()), "var_adjusted": float(pairs["d_adj"].var()),
        "var_reduction_pct": float((1 - pairs["d_adj"].var() / pairs["d_raw"].var()) * 100)}])
    return table, summary


def intraday_validation(connection: sqlite3.Connection, race: pd.DataFrame) -> tuple:
    """日内の馬場変化: 係数(各年1月時点)と、回顧用馬場差に加算分を足した時の勝ち時計残差(log)のRMSE。"""
    frame = race[race["ref_time_class_s"].notna() & race["winner_time_s"].notna()].copy()
    frame["resid"] = np.log(frame["winner_time_s"] / frame["ref_time_class_s"])
    frame["date"] = frame["race_date"]
    coefficients = monthly_going_coefficients(frame, frame["resid"].to_numpy())
    january = coefficients[(coefficients["month"].dt.month == 1) & coefficients["coef"].notna()].copy()
    january["year"] = january["month"].dt.year
    coef_table = january.pivot(index="year", columns="surface", values="coef").reset_index()
    ok = frame[frame["track_variant_review_s"].notna() & frame["track_variant_time_s"].notna()].copy()
    ok["e_base"] = ok["resid"] - np.log1p(ok["track_variant_review_s"] / ok["ref_time_class_s"])
    ok["e_time"] = ok["resid"] - np.log1p((ok["track_variant_review_s"] + ok["track_variant_time_s"]) / ok["ref_time_class_s"])
    ok["changed_day"] = ok.groupby(["race_date", "track", "surface"])["going"].transform("nunique") > 1
    rows = []
    for name, subset in (("全レース(係数あり)", ok), ("同日に馬場状態が変わった日", ok[ok["changed_day"]]),
                         ("馬場状態が変わらない日", ok[~ok["changed_day"]])):
        rmse_base, rmse_time = float(np.sqrt((subset["e_base"] ** 2).mean())), float(np.sqrt((subset["e_time"] ** 2).mean()))
        rows.append({"group": name, "races": len(subset), "rmse_base": rmse_base, "rmse_with_going_component": rmse_time,
                     "change_pct": (rmse_time / rmse_base - 1) * 100})
    return coef_table, pd.DataFrame(rows)


def time_slope_check(races: pd.DataFrame, residual: np.ndarray) -> pd.DataFrame:
    """日内の「発走時刻の線形傾き」を足すと leave-one-race-out の誤差が改善するか(採用していない根拠)。races は adapters の races(hasso_minute 付き)。"""
    frame = races[["date", "track", "surface", "hasso_minute", "going"]].assign(y=residual).dropna()
    frame["gc"] = pd.to_numeric(frame["going"], errors="coerce")
    frame = frame[frame["gc"].between(1, 4)]
    key = ["date", "track", "surface"]
    grouped = frame.groupby(key)
    frame = frame[grouped["y"].transform("size") >= 3]
    grouped = frame.groupby(key)
    frame["y_dm"] = frame["y"] - grouped["y"].transform("mean")
    frame["t_dm"] = (frame["hasso_minute"] - grouped["hasso_minute"].transform("mean")) / 60.0
    slope = {s: float((g["t_dm"] * g["y_dm"]).sum() / (g["t_dm"] ** 2).sum()) for s, g in frame.groupby("surface")}
    errors = {"base": [], "time_slope": []}
    for _, day in frame.groupby(key):
        y, t, s = day["y"].to_numpy(), day["hasso_minute"].to_numpy() / 60.0, slope[day["surface"].iloc[0]]
        for i in range(len(day)):
            others = np.arange(len(day)) != i
            n = int(others.sum())
            errors["base"].append(y[i] - n / (n + 2) * np.median(y[others]))
            errors["time_slope"].append(y[i] - (n / (n + 2) * np.median(y[others] - s * t[others]) + s * t[i]))
    return pd.DataFrame([{"arm": k, "races": len(v), "rmse": float(np.sqrt(np.mean(np.square(v))))} for k, v in errors.items()]
                        ).assign(time_slope_per_hour=[None, str({k: round(v, 5) for k, v in slope.items()})])


def _aptitude_frame(connection: sqlite3.Connection) -> pd.DataFrame:
    return pd.read_sql_query(
        "SELECT h.race_id, h.horse_id, r.race_date AS date, h.absolute_speed_figure, p.base_ability_seconds, r.distance_m, r.surface, "
        "r.going, r.early_pace_z, r.late_reacceleration_mps, r.long_spurt_m, r.late_deceleration_mps, r.pace_variability "
        "FROM review_horse_race_features h JOIN review_race_features r USING (race_id) "
        "JOIN review_horse_pre_race_profiles p ON p.race_id=h.race_id AND p.horse_id=h.horse_id", connection, parse_dates=["date"])


def _axis_gain(inputs: pd.DataFrame, apt: pd.DataFrame, low: str, high: str) -> dict:
    merged = inputs.reset_index(drop=True).merge(apt, on=["race_id", "horse_id"], suffixes=("", "_apt"))
    merged = merged[(merged["date"] >= low) & (merged["date"] < high)]
    gains = {}
    for axis in AXES:
        q = merged[merged[f"x_{axis}"].notna() & merged[f"u_{axis}"].notna()]
        sse0 = float((q[f"u_{axis}"] ** 2).sum())
        gains[axis] = float((1 - ((q[f"u_{axis}"] - q[axis] * q[f"x_{axis}"]) ** 2).sum() / sse0) * 100) if sse0 > 0 else float("nan")
    return gains


def _group_gain(merged: pd.DataFrame) -> pd.DataFrame:
    """距離適性・馬場適性が、履歴のある走の期待超過 y をどれだけ説明するか。"""
    group_rows = []
    for name, column, labels, code in (("距離適性", "distance_aptitude_json", DISTANCE_BANDS, "distance_band"),
                                       ("馬場適性", "going_aptitude_json", GOING_GROUPS, "going_group")):
        label_of = dict(enumerate(labels))
        predicted = []
        for text, index in zip(merged[column].to_numpy(), merged[code].to_numpy()):
            predicted.append(json.loads(text).get(label_of.get(int(index), ""), {}).get("aptitude", 0.0) if isinstance(text, str) else 0.0)
        q = merged.assign(pred=predicted)
        q = q[q["y"].notna() & (q["pred"] != 0)]
        group_rows.append({"aptitude": name, "runs_with_history": len(q), "corr_with_excess": float(np.corrcoef(q["y"], q["pred"])[0, 1]),
                           "sse_gain_pct": float((1 - ((q["y"] - q["pred"]) ** 2).sum() / (q["y"] ** 2).sum()) * 100)})
    return pd.DataFrame(group_rows)


def aptitude_validation(connection: sqlite3.Connection, grid: bool) -> dict:
    """適性: 軸ごとに「その馬の過去の適性 × 今走のレース特徴」が、母集団の傾きを除いた期待超過をどれだけ説明するか(二乗誤差の改善率%, 正 = 改善)。"""
    inputs = prepare_aptitude_inputs(_aptitude_frame(connection)).reset_index(drop=True)
    out = {}
    chosen = pre_race_aptitudes(inputs, AptitudeParams(), include_groups=True)
    rows = []
    for label, (low, high) in {"選択期間 2019-2021": ("2019-01-01", "2022-01-01"), "確認期間 2022年以降": ("2022-01-01", "2100-01-01")}.items():
        rows.append({"period": label, **{a: v for a, v in _axis_gain(inputs, chosen, low, high).items()}})
    out["chosen"] = pd.DataFrame(rows)
    out["chosen_params"] = pd.DataFrame([{"axis": a, "K": k, "half_life_days": h} for a, (k, h) in AXIS_PARAMS.items()])
    merged = inputs.merge(chosen, on=["race_id", "horse_id"], suffixes=("", "_apt"))
    out["groups"] = _group_gain(merged[merged["date"] >= "2022-01-01"])
    if grid:
        rows = []
        for k in (3.0, 10.0, 30.0, 100.0, 300.0):
            for half_life in (180.0, 730.0):
                apt = pre_race_aptitudes(inputs, AptitudeParams(axis_params={a: (k, half_life) for a in AXES}), include_groups=False)
                for label, (low, high) in {"sel": ("2019-01-01", "2022-01-01"), "test": ("2022-01-01", "2100-01-01")}.items():
                    rows.append({"K": k, "half_life_days": half_life, "period": label, **_axis_gain(inputs, apt, low, high)})
        out["grid"] = pd.DataFrame(rows)
        rows = []
        for half_life in (365.0, 1000.0):
            for k in (3.0, 10.0, 30.0, 100.0):
                apt = pre_race_aptitudes(inputs, AptitudeParams(k_distance=k, k_going=k, half_life_band_days=half_life))
                merged = inputs.merge(apt, on=["race_id", "horse_id"], suffixes=("", "_apt"))
                for label, (low, high) in {"sel": ("2019-01-01", "2022-01-01"), "test": ("2022-01-01", "2100-01-01")}.items():
                    subset = merged[(merged["date"] >= low) & (merged["date"] < high)]
                    rows.append({"K": k, "half_life_days": half_life, "period": label,
                                 **{row["aptitude"]: row["sse_gain_pct"] for row in _group_gain(subset).to_dict("records")}})
        out["group_grid"] = pd.DataFrame(rows)
    return out


def approx_distance_summary(connection: sqlite3.Connection) -> pd.DataFrame:
    cmp = pd.read_sql_query("SELECT condition_match_level AS level, adjusted_gap_s, beat_higher_class_time_adjusted AS beat_adj, comparison_quality, "
                            "provenance_json FROM review_race_time_comparisons", connection)
    cmp["distance_diff_m"] = [json.loads(t).get("distance_diff_m") if lv == "A3" else None for t, lv in zip(cmp["provenance_json"], cmp["level"])]
    a3 = cmp[cmp["level"] == "A3"].copy()
    a3["distance_diff"] = pd.cut(a3["distance_diff_m"], [0, 200, 400], labels=["~200m", "201~400m"])
    rows = [{"group": "A0-A2 全体(参考, 同距離)", "pairs": int((cmp["level"] != "A3").sum()),
             "beat_adj": float(cmp.loc[cmp["level"] != "A3", "beat_adj"].mean()),
             "median_adj_gap": float(cmp.loc[cmp["level"] != "A3", "adjusted_gap_s"].median()),
             "median_quality": float(cmp.loc[cmp["level"] != "A3", "comparison_quality"].median())}]
    for label, group in [("A3 全体", a3)] + [(f"A3 距離差 {k}", g) for k, g in a3.groupby("distance_diff", observed=True)]:
        rows.append({"group": label, "pairs": len(group), "beat_adj": float(group["beat_adj"].mean()),
                     "median_adj_gap": float(group["adjusted_gap_s"].median()), "median_quality": float(group["comparison_quality"].median())})
    return pd.DataFrame(rows)


def case_studies(race: pd.DataFrame) -> str:
    source = sqlite3.connect(f"file:{DEFAULT_DB}?mode=ro", uri=True)
    sections = ["# 2026年秋のケーススタディ(回顧基盤 review_v1)", "",
                "`python -m raceverse.review report <race_id>` の出力。時計・ラップはすべて確定値、補正値は推定値(不確実性つき)。", ""]
    try:
        for name in CASE_NAMES:
            rows = source.execute("SELECT idYear,idMonthDay,idJyoCD,idKaiji,idNichiji,idRaceNum,headDataKubun FROM NL_RA_RACE "
                                  "WHERE RaceInfoHondai=? AND idYear='2026'", (name,)).fetchall()
            if not rows:
                sections += [f"## {name}", "2026年の該当レースがDBに無い。", ""]
                continue
            year, md_, jyo, kaiji, nichi, num, kubun = rows[0]
            race_id = f"{year}-{md_}-{jyo}-{kaiji}-{nichi}-{num}"
            if kubun != "7":
                sections += [f"## {name} ({race_id})", f"結果未確定(headDataKubun={kubun}: 出走表のみ)のため回顧は生成できない。確定後に `build` を再実行する。", ""]
                continue
            sections += [f"## {name}", "", "```", render_race_report(race_id, DEFAULT_REVIEW_DB), "```", ""]
    finally:
        source.close()
    return "\n".join(sections)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid", action="store_true")
    args = parser.parse_args()
    connection = sqlite3.connect(f"file:{DEFAULT_REVIEW_DB}?mode=ro", uri=True)
    race, horse, profile = load(connection)
    parts = ["# 回顧基盤 検証結果(review_v1)", "",
             "生成: `python scripts/review_validation.py --grid`。数値はすべて構築済みDBから再現できる。"
             "**これは回顧基盤の健全性確認であり、新base(base_v2)の採用判断ではない**(採用は現行baseとの同条件walk-forwardで行う)。", ""]
    parts += ["## 1. 馬場差補正の効果", "",
              "勝ち時計/基準時計−1 の標準偏差。回顧用(対象レース除外の同日残差)と予測用(発走前の情報のみ)で、補正後にばらつきが減れば馬場差が時計を説明している。", "",
              md(variant_effect(connection)), ""]
    parts += ["## 2. 同開催・上位クラス比較(ペア)の概況", "",
              "beat_raw=実測の勝ち時計が上位クラスより速い割合(観測事実)、beat_adj=馬場補正後。A2(同一開催の別週)は馬場・時期差が大きく参考値。", "",
              md(rate_summary(race, connection)), ""]
    parts += ["## 3. 下級条件戦の時計が上位クラスを上回った実例(2025年以降・A0/A1・実測も補正後も上回る・比較品質順)", "",
              "early_z は(対象/上位)の序盤ペースz。上位クラスが超スローだった例は能力差とは断定しない(仕様4.3-D)。", "",
              md(direct_examples(race, connection)), ""]
    parts += ["## 4. 能力プロファイル: 次走の補正時計の説明力(OLS, 2019年以降, 120日以内の次走)", "",
              "最後の係数が追加項。t値が小さければ独立の寄与は確認できない(探索的。H6/H7は未確定)。", "",
              md(next_run_regression(race, horse, profile, connection)), ""]
    winners = winner_metrics(race, horse, profile)
    parts += ["## 5. 事前プロファイル softmax の勝ち馬Logloss(参考)", "",
              "窓 2021-09〜2026-09、新馬・未勝利を除く、温度は2021-08以前で選択。現行baseのログ(`reports/current_prediction_feature_summary_2026-11.md`: base 2.1881 / market 1.9682)"
              "と除外条件・レース数が同一とは限らないため**直接比較はしない**。", "", md(winners), ""]
    tail = []  # 8章以降(未実装だった項目の実装)は 6・7章の後ろに置く
    weight_table, weight_summary = weight_validation(connection)
    tail += ["## 8. 斤量補正(`weight_adjustment.py`)", "",
              "同一馬の連続2走(間隔70日以内)の「時計指数/基準時計」の差を斤量差へ回帰する一階差分(馬の固定効果が消える)。係数は月次walk-forward"
              "(対象月より前のペアだけ)で、各年1月時点の値を示す。単位は基準時計に対する割合/kg(×100秒で秒/kgの目安)。", "", md(weight_table, "{:.6f}"), "",
              "補正前後の「同一馬の連続2走の時計指数差」(2018年以降)。補正は標準斤量55kgへの換算で、補正量(adjustment_sd_s)は時計指数のばらつき(約1.4秒)に比べ小さい。"
              "分散の低下が小さいのは補正量が小さいため(斤量差の標準偏差 × 約0.05秒/kg)。", "", md(weight_summary, "{:.4f}"), ""]
    coef_table, intraday_table = intraday_validation(connection, race)
    tail += ["## 9. 日内の馬場変化(`intraday_variant.py`)", "",
              "同日内の勝ち時計残差を同日内の馬場状態コード差へ回帰した係数(芝ダ別・月次walk-forward, 各年1月時点)。芝は悪化で遅く、ダートは雨で速くなる向き。", "",
              md(coef_table, "{:.5f}"), "",
              "回顧用の馬場差(同日の他レース中心)へ加算分を足した時の、勝ち時計残差(log)のRMSE。馬場状態が変わらない日は加算分が0で変化なし。", "",
              md(intraday_table, "{:.5f}"), "",
              "改善は小さい(馬場状態が変わった日でRMSEが1%未満低下)。日内で時計に影響する変化のうちデータで確認できるのは馬場状態コードの変化だけで、"
              "それ以外の日内変化(散水・乾燥・風など)は表せない。", ""]
    apt = aptitude_validation(connection, args.grid)
    tail += ["## 10. 適性5軸・距離適性・馬場適性(`aptitude.py`)", "",
              "改善率 = 1 − Σ(u − 適性×x)² / Σu²(%)。u は母集団の傾きを除いた期待超過、x は今走のレース特徴(標準化)。正なら、事前の適性が今走の期待超過を説明している。"
              "**値は小さく、軸によっては0に近い**。『個別の馬のペース反応』はこのデータからはほとんど推定できないため、強い縮小(大きいK)を採用している。", "",
              "選択した (K, 半減期):", "", md(apt["chosen_params"], "{:.0f}"), "", md(apt["chosen"], "{:.3f}"), "",
              "距離適性・馬場適性(K=10, 半減期365日。確認期間2022年以降、履歴のある区分だけ。y は基礎能力に対する期待超過。改善率は y をそのまま予測した場合との二乗誤差比)。", "", md(apt["groups"], "{:.4f}"), ""]
    if "grid" in apt:
        tail += ["軸別の (K, 半減期) グリッド(sel = 選択期間 2019-2021, test = 確認期間 2022年以降。改善率%):", "", md(apt["grid"], "{:.3f}"), "",
                 "距離適性・馬場適性の (K, 半減期) グリッド(改善率%。K=3 は過学習で負。K=10・半減期365日を採用):", "", md(apt["group_grid"], "{:.3f}"), ""]
    tail += ["## 11. 近似距離(A3)の比較", "",
              "同一開催・同じ芝ダで距離差が400m以内の異距離ペアを、基準時計(アンカー)の比で対象の距離へ換算して比較。実測の時計差は定義できないので補正後の差のみ。"
              "A0-A2と中央値・上回る割合が近いかを確認する(近ければ換算が大きく歪んでいない)。", "", md(approx_distance_summary(connection), "{:.4f}"), ""]
    if args.grid:
        frame = horse.merge(race[["race_id", "race_date"]], on="race_id").rename(columns={"race_date": "date"})
        from raceverse.review.adapters import load_review_data
        data = load_review_data(DEFAULT_DB, 2015)
        residual_by_race = race.set_index("race_id").apply(lambda r: np.log(r["winner_time_s"] / r["ref_time_class_s"]), axis=1)
        tail += ["## 12. 日内の発走時刻の傾き(不採用の根拠)", "",
                  "同日内で勝ち時計残差を発走時刻(時間)へ回帰した傾きを、leave-one-race-out の予測に足した場合のRMSE(log)。改善しないため採用しない。", "",
                  md(time_slope_check(data.races, data.races["race_id"].map(residual_by_race).to_numpy()), "{:.5f}"), ""]
        frame = frame.merge(data.runs[["race_id", "horse_id", "age"]], on=["race_id", "horse_id"], how="left")
        select = [ProfileParams(k=k, half_life_days=h) for k in (0.5, 1.0, 3.0) for h in (90.0, 180.0, 365.0)]
        parts += ["## 6. 能力プロファイルの (k, 半減期) 選択", "",
                  "選択期間 2019-2021 の次走RMSEで選び、2022年以降で再確認する(テスト期間で選ばない)。rmse_observed_only は縮小なしの減衰加重平均。", "",
                  "### 選択期間(2019-2021)", "", md(profile_next_run_validation(frame, select, "2019-01-01", "2021-12-31")), "",
                  "### 確認期間(2022年以降)", "", md(profile_next_run_validation(frame, select, "2022-01-01")), ""]
    phase4 = ROOT / "reports" / "review" / "phase4"
    if (phase4 / "summary.csv").exists():
        summary = pd.read_csv(phase4 / "summary.csv")
        keep = ["arm", "n_features", "races", "winner_logloss", "logloss", "brier", "auc", "top1_hit_rate", "top3_hit_rate", "top1_win_roi"]
        parts += ["## 7. Phase 4: 現行Rankerとの同条件 walk-forward 比較", "",
                  "`scripts/review_phase4_ablation.py`。`src/ranker_walk_forward_backtest.py` の月次再学習・温度校正・除外条件(賞金>800万・着順あり・オッズあり)をそのまま使い、"
                  "窓は 2021-09〜2026-08(5年, 月次)。**変えたのは特徴量だけ**。top1_win_roi は確定オッズによる事後値(参考)。", "",
                  md(summary[[c for c in keep if c in summary.columns]]), ""]
        boot = phase4 / "bootstrap_vs_baseline.json"
        if boot.exists():
            import json as _json
            diffs = _json.loads(boot.read_text(encoding="utf-8"))
            rows = [{"arm": k, **v} for k, v in diffs.items()]
            parts += ["winner logloss の差(arm − baseline, 負ならarmが良い。`(vs baseline+review)` の行は baseline+review との差)。"
                      "レース単位ブートストラップ2000回の95%区間。v2 = 斤量補正・適性(`features.V2_COLUMNS`)、nogoing = 馬場適性を除いた本番用の組"
                      "(`features.PRODUCTION_COLUMNS`):", "",
                      md(pd.DataFrame(rows)), ""]
    parts += tail
    OUT_DOC.write_text("\n".join(parts), encoding="utf-8")
    OUT_CASES.parent.mkdir(parents=True, exist_ok=True)
    OUT_CASES.write_text(case_studies(race), encoding="utf-8")
    print(OUT_DOC, OUT_CASES)


if __name__ == "__main__":
    main()
