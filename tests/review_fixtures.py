"""回顧基盤テスト専用の合成データ。実データ・実モデルの結果とは無関係。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from raceverse.review.adapters import ReviewData
from raceverse.review.classes import CLASS_ORDER

DISTANCES = {"turf": [1200, 1600, 2000], "dirt": [1200, 1800]}
CLASSES = ["class1", "class2", "open"]


def make_review_data(n_months: int = 30, seed: int = 0, start: str = "2023-01-01") -> ReviewData:
    """開催日は毎月第1・第2土日。1日8レース(場: 05, 芝/ダート混在)。時計は距離とクラスと日ごとの馬場差から生成する。"""
    rng = np.random.default_rng(seed)
    base_speed = {"turf": 16.6, "dirt": 15.6}
    race_rows, run_rows, laps_rows = [], [], []
    race_no = 0
    for m in range(n_months):
        month = pd.Timestamp(start) + pd.DateOffset(months=m)
        saturdays = pd.date_range(month, month + pd.offsets.MonthEnd(0), freq="W-SAT")[:2]
        for sat in saturdays:
            for day_offset in (0, 1):
                date = sat + pd.Timedelta(days=day_offset)
                variant = rng.normal(0, 0.006)
                for r in range(1, 9):
                    surface = "turf" if r % 2 else "dirt"
                    distance = DISTANCES[surface][r % len(DISTANCES[surface])]
                    cls = CLASSES[(r + day_offset) % 3]
                    n_laps = int(np.ceil(distance / 200))
                    class_speed = 1 + 0.01 * CLASS_ORDER[cls] / 3
                    speed = base_speed[surface] * class_speed * (1 - variant) * (1 + rng.normal(0, 0.003))
                    laps = (200 / speed) * (1 + rng.normal(0, 0.01, n_laps))
                    laps = np.round(laps, 1)
                    win_time = float(laps.sum()) if distance % 200 == 0 else None
                    if win_time is None:
                        continue
                    race_no += 1
                    race_id = f"{date.year}-{date.strftime('%m%d')}-05-01-{(day_offset + 1):02d}-{r:02d}"
                    n = 10
                    margins = np.sort(np.abs(rng.normal(0, 0.4, n))) * np.arange(n)
                    times = np.round(win_time + margins, 1)
                    race_rows.append({
                        "race_id": race_id, "date": date, "track": "05", "surface": surface, "distance_m": distance,
                        "layout": "17A", "track_cd": "11" if surface == "turf" else "23",
                        "course_kubun": "A" if surface == "turf" else "", "going": 1, "prize_yen": 1e7,
                        "class_group": "C1", "age_class": "3up", "is_stakes": False, "field_size": n,
                        "meet_id": f"{date.year}-05-01", "meet_day": day_offset + 1, "course_week": 1, "race_num": r,
                        "month": date.month, "early_split_sec": float(laps[:3].sum()), "early_section_m": 600,
                        "race_last3f_sec": float(laps[-3:].sum()), "win_time_sec": win_time, "first_turn_distance_m": 400.0,
                        "is_upcoming": False, "class_label": cls, "class_rank": float(CLASS_ORDER[cls]), "age_cond": "3up",
                        "is_graded": False, "hasso_minute": 600 + r * 30,
                        "post_time": date + pd.Timedelta(minutes=600 + r * 30), "weather_cd": "1",
                    })
                    laps_rows.append(np.concatenate([laps, np.zeros(25 - n_laps)]))
                    ability = rng.normal(0, 1, n)
                    order = np.argsort(times, kind="stable")
                    for j in range(n):
                        run_rows.append({
                            "race_id": race_id, "date": date, "horse_id": f"H{rng.integers(0, 120):04d}", "horse_name": f"馬{j}",
                            "umaban": j + 1, "wakuban": j // 2 + 1, "jockey_code": f"J{rng.integers(0, 10)}", "age": 4,
                            "sex": "1", "weight_carried": 56.0, "finish": int(np.where(order == j)[0][0]) + 1,
                            "time_sec": float(times[j]), "c1": int(rng.integers(1, n + 1)), "c2": int(rng.integers(1, n + 1)),
                            "c3": int(rng.integers(1, n + 1)), "c4": int(rng.integers(1, n + 1)),
                            "last3f_sec": float(np.round(laps[-3:].sum() + margins[j] * 0.3, 1)), "odds": 10.0, "popularity": j + 1,
                            "field_size": n, "q_early": float(rng.random()), "abnormal_cd": "0",
                        })
    races = pd.DataFrame(race_rows)
    runs = pd.DataFrame(run_rows)
    runs = runs.drop_duplicates(["race_id", "horse_id"]).reset_index(drop=True)
    return ReviewData(races=races, runs=runs, laps=np.array(laps_rows), corner_strings=pd.DataFrame(
        {"race_id": races["race_id"][:5], "corner": 3, "text": "(*3,5)(1,7)4(8,10)-9"}))
