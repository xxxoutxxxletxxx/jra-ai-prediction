"""データ監査: コーナー走行位置の取得可能性・記号の意味の実証・欠損率・内外バイアスの信頼性を実データで確認し、
`review_inner_outer_data_audit.md` と `corner_lane_samples.csv` を出力する。実データに存在しないものは存在しない旨を記録する。
"""

from __future__ import annotations

import json
import re
import sqlite3
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from raceverse.inner_outer import run_facts as rf  # noqa: E402
from raceverse.inner_outer.corner_text import parse_corner_text  # noqa: E402

OUT = ROOT / "reports" / "inner_outer_ab"
KEYWORDS = re.compile(r"lane|coord|gps|x_?pos|y_?pos|video|movie|mov|image|fuli|furi|hurri|saiketu|kyakusit|jikou|trouble|incident|penalt", re.I)
JYO = {"01": "札幌", "02": "函館", "03": "福島", "04": "新潟", "05": "東京", "06": "中山", "07": "中京", "08": "京都", "09": "阪神", "10": "小倉"}


def table_inventory() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, hits = [], []
    with sqlite3.connect(f"file:{rf.RACE_DB}?mode=ro", uri=True) as connection:
        for (name,) in connection.execute("SELECT name FROM sqlite_master WHERE type IN ('table','view') ORDER BY name").fetchall():
            columns = [c[1] for c in connection.execute(f'PRAGMA table_info("{name}")')]
            count = connection.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
            rows.append({"table": name, "rows": count, "columns": len(columns)})
            hits += [{"table": name, "column": c} for c in columns if KEYWORDS.search(c)]
    return pd.DataFrame(rows), pd.DataFrame(hits)


def symbol_validation(ra: pd.DataFrame, se: pd.DataFrame) -> pd.DataFrame:
    waku = {(r, int(u)): int(w) for r, u, w in zip(se["race_id"], pd.to_numeric(se["Umaban"], errors="coerce").fillna(0), pd.to_numeric(se["Wakuban"], errors="coerce").fillna(0))}
    out = []
    for slot in range(4):
        grouped_pairs = grouped_asc = comma_pairs = comma_asc = group_count = 0
        for race_id, text in zip(ra["race_id"], ra[f"CornerInfo{slot}Jyuni"]):
            if not text or not str(text).strip():
                continue
            for m in re.finditer(r"\(([^)]*)\)", text):
                nums = [int(x) for x in re.findall(r"\d+", m.group(1))]
                if len(nums) < 2:
                    continue
                group_count += 1
                ws = [waku.get((race_id, n), 0) for n in nums]
                for a in range(len(nums)):
                    for b in range(a + 1, len(nums)):
                        if ws[a] and ws[b] and ws[a] != ws[b]:
                            grouped_pairs += 1
                            grouped_asc += ws[a] < ws[b]
            outside = re.sub(r"\([^)]*\)", "|", text)
            for a, b in re.findall(r"(\d+),(\d+)", outside):
                wa, wb = waku.get((race_id, int(a)), 0), waku.get((race_id, int(b)), 0)
                if wa and wb and wa != wb:
                    comma_pairs += 1
                    comma_asc += wa < wb
        out.append({"記録スロット": slot + 1, "括弧群の数": group_count, "括弧内ペア(枠番が異なる)": grouped_pairs,
                    "括弧内で枠番昇順の割合": grouped_asc / max(grouped_pairs, 1),
                    "括弧外カンマ隣接ペア": comma_pairs, "括弧外で枠番昇順の割合": comma_asc / max(comma_pairs, 1)})
    return pd.DataFrame(out)


def bias_reliability(runs: pd.DataFrame, pairs_frame: pd.DataFrame, alpha: float, kappa: float) -> dict:
    """同じ開催日・競馬場・芝ダの奇数R/偶数Rに分け、片方で推定した内外バイアスがもう片方の残差を予測するか(2021年以降)。"""
    race_no = pairs_frame["race_id"].str.split("-").str[-1].astype(int)
    frame = pairs_frame.assign(parity=race_no % 2)
    frame = frame[(frame["date"] >= "2021-01-01")].dropna(subset=["ability_diff"]).copy()
    frame["residual"] = frame["inner_ahead"] - 1.0 / (1.0 + np.exp(-(alpha + kappa * frame["ability_diff"])))
    keys = ["date", "idJyoCD", "surface"]
    stats = frame.pivot_table(index=keys, columns="parity", values="residual", aggfunc=["sum", "count"]).dropna()
    odd_sum, even_sum = stats[("sum", 1)], stats[("sum", 0)]
    odd_n, even_n = stats[("count", 1)], stats[("count", 0)]
    keep = (odd_n >= 30) & (even_n >= 30)
    predictor = (odd_sum / (odd_n + rf.BIAS_SHRINK_K))[keep]
    target = (even_sum / even_n)[keep]
    slope = float(np.polyfit(predictor, target, 1)[0])
    return {"day_units": int(keep.sum()), "corr_odd_vs_even": float(np.corrcoef(predictor, target)[0, 1]), "slope": slope}


def sample_rows(ra: pd.DataFrame, se: pd.DataFrame, runs: pd.DataFrame, races: int = 24) -> pd.DataFrame:
    vertical = se.assign(umaban=pd.to_numeric(se["Umaban"], errors="coerce").fillna(0).astype(int))
    with sqlite3.connect(f"file:{rf.RACE_DB}?mode=ro", uri=True) as connection:
        v = pd.read_sql_query("SELECT idYear,idMonthDay,idJyoCD,idKaiji,idNichiji,idRaceNum,Umaban,Jyuni1c,Jyuni2c,Jyuni3c,Jyuni4c "
                              "FROM NL_SE_RACE_UMA WHERE headDataKubun='7' AND idYear>='2025'", connection)
    v["race_id"] = v[rf.KEY].astype(str).agg("-".join, axis=1)
    v["umaban"] = pd.to_numeric(v["Umaban"], errors="coerce").fillna(0).astype(int)
    vertical = v.set_index(["race_id", "umaban"])
    pool = ra[(ra["idYear"] >= "2025") & ra["race_id"].isin(set(runs["race_id"]))].copy()
    pool["surface"] = rf._surface(pool["TrackCD"])
    pool = pool[pool["surface"].isin(["turf", "dirt"])]
    chosen = pool.groupby(["idJyoCD", "surface"]).head(2).head(races)
    id_lookup = runs.set_index("race_id")
    out = []
    for r in chosen.itertuples(index=False):
        subset = id_lookup.loc[[r.race_id]]
        by_umaban = {int(u): row for u, row in zip(subset["umaban"], subset.itertuples())}
        for slot in range(4):
            corner = rf._to_int(getattr(r, f"CornerInfo{slot}Corner"))
            text = getattr(r, f"CornerInfo{slot}Jyuni")
            for item in parse_corner_text(text):
                row = by_umaban.get(item.umaban)
                try:
                    vert = vertical.loc[(r.race_id, item.umaban), f"Jyuni{corner}c"]
                except KeyError:
                    vert = None
                out.append({
                    "race_id": r.race_id, "date": f"{r.idYear}-{r.idMonthDay[:2]}-{r.idMonthDay[2:]}", "競馬場": JYO.get(r.idJyoCD, r.idJyoCD),
                    "surface": r.surface, "distance_m": r.Kyori, "field_size": int(getattr(row, "field_size", 0)) if row is not None else None,
                    "corner_no": corner, "corner_raw_text": text, "umaban": item.umaban, "wakuban": getattr(row, "wakuban", None),
                    "finish": getattr(row, "finish", None), "vertical_pass_order": vert,
                    "row_index_from_front": item.row_index, "lateral_rank_in_row_inner_to_outer": item.rank_in_row, "row_size": item.row_size,
                    "corner_lane_1": np.nan, "corner_lane_2": np.nan, "corner_lane_3": np.nan, "corner_lane_4": np.nan,
                    "corner_lane_lower_bound": item.rank_in_row, "corner_lane_confidence": np.nan, "proxy_confidence": "low",
                    "corner_lane_source": "none", "lane_proxy_source": "corner_text_parentheses_inner_to_outer",
                    "corner_lane_missing_reason": "座標・映像データがDBに存在せず、通過順位原文は馬群内の相対順のみで内ラチからの絶対レーンを確定できない",
                })
    return pd.DataFrame(out)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    inventory, keyword_hits = table_inventory()
    ra, se = rf._load_raw()
    ra["surface"] = rf._surface(ra["TrackCD"])
    symbols = symbol_validation(ra[ra["idYear"] >= "2021"], se[se["idYear"] >= "2021"])
    runs = pd.read_parquet(rf.OUT_DIR / "run_facts.parquet")
    status = pd.read_parquet(rf.OUT_DIR / "race_status.parquet")
    meta = json.loads((rf.OUT_DIR / "run_facts_meta.json").read_text())
    status = status.merge(runs.drop_duplicates("race_id")[["race_id", "date"]], on="race_id")
    status["year"] = status["date"].dt.year
    coverage = status.groupby("year").agg(
        races=("race_id", "size"), any_corner_text=("corners_parsed", lambda s: (s > 0).mean()),
        all_recorded_parsed=("corners_parsed", lambda s: np.nan), unmatched_race_share=("unmatched_horses", lambda s: (s > 0).mean()))
    coverage["all_recorded_parsed"] = status.assign(ok=status["corners_parsed"] >= status["corners_recorded"]).groupby("year")["ok"].mean()
    ra_pairs, se_pairs = ra, se
    ranks, pairs, _ = rf.parse_runs(ra_pairs, se_pairs)
    pair_frame = rf._pair_frame(pairs, runs)
    reliability = bias_reliability(runs, pair_frame, meta["pair_alpha"], meta["pair_kappa"])
    pairs_by_corner = pair_frame.groupby("first_corner").size().rename("pairs").reset_index()
    asof = pd.read_parquet(rf.OUT_DIR / "asof_features.parquet").merge(runs[["race_id", "horse_id", "date"]], on=["race_id", "horse_id"])
    asof["year"] = asof["date"].dt.year
    from raceverse.inner_outer.asof_features import FEATURE_GROUPS
    miss = asof[asof["year"] >= 2017].groupby("year")[[g[0] for g in FEATURE_GROUPS.values()]].apply(lambda d: d.isna().mean()).round(4)
    samples = sample_rows(ra, se, runs)
    samples.to_csv(OUT / "corner_lane_samples.csv", index=False, encoding="utf-8-sig")
    inventory.to_csv(OUT / "audit_table_inventory.csv", index=False, encoding="utf-8-sig")
    symbols.to_csv(OUT / "audit_symbol_validation.csv", index=False, encoding="utf-8-sig")
    coverage.to_csv(OUT / "audit_corner_text_coverage.csv", encoding="utf-8-sig")
    miss.to_csv(OUT / "audit_feature_missing_rates.csv", encoding="utf-8-sig")
    pd.Series({"bias_reliability": reliability, "samples": len(samples), "sample_races": samples["race_id"].nunique(),
               "pairs_by_corner": pairs_by_corner.to_dict("records"), "meta": meta}).to_json(OUT / "audit_summary.json", force_ascii=False, indent=2)
    keyword_hits.to_csv(OUT / "audit_keyword_column_hits.csv", index=False, encoding="utf-8-sig")
    print(inventory.to_string(index=False)); print(keyword_hits.to_string(index=False)); print(symbols.to_string(index=False))
    print(coverage.round(4).to_string()); print(reliability); print(pairs_by_corner); print(miss.round(3).to_string()); print(len(samples), samples["race_id"].nunique())


if __name__ == "__main__":
    main()
