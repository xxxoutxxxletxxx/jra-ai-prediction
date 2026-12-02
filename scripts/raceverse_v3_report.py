"""RACEVERSE 回顧v3 の検証レポート(Phase 4): ablation 予測と補助モデルの評価を集計して Markdown / CSV に出す。

  python scripts/raceverse_v3_report.py [--out reports/raceverse_v3]
前提: `python -m raceverse.v3.build` と `python scripts/raceverse_v3_ablation.py --arms C CX D E EX` が完了していること。
すべて同一レース集合(全アームの共通レース)で比較する。単勝・複勝回収率は確定オッズ/払戻による事後値で、改善の根拠にしない。
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from raceverse.v3 import furlong  # noqa: E402
from raceverse.v3.build import DEFAULT_OUT as V3_DIR  # noqa: E402
from raceverse.v3.data import build_runs, distance_band_name, load_review_tables, load_track_cd  # noqa: E402

PHASE4_DIR = ROOT / "data" / "cache" / "review" / "phase4"
ABLATION_DIR = V3_DIR / "ablation"
RACE_DB = ROOT / "data" / "raw" / "race.db"
ARM_ORDER = ["A", "B", "B2", "C", "CX", "D", "E", "EX"]
ARM_LABEL = {
    "A": "A 現行Ranker(86)", "B": "B A+review_v2(馬場適性なし)", "B2": "B2 B+旧2値馬場適性(確定馬場)", "C": "C B+馬場4区分", "CX": "CX C+地方・海外チャネル",
    "D": "D C+枠・位置取り(Formation特徴)", "E": "E D+ハロン戦適性", "EX": "EX E+地方・海外チャネル"}


def place_payouts() -> dict:
    keys = ["idYear", "idMonthDay", "idJyoCD", "idKaiji", "idNichiji", "idRaceNum"]
    cols = [f"PayFukusyo{i}{s}" for i in range(5) for s in ("Umaban", "Pay")]
    out = {}
    with sqlite3.connect(f"file:{RACE_DB}?mode=ro", uri=True) as con:
        for row in con.execute(f"SELECT {', '.join(keys + cols)} FROM NL_HR_PAY WHERE idYear >= '2021'"):
            rid = "-".join(str(v).strip() for v in row[:6])
            for i in range(5):
                try:
                    uma, pay = int(float(row[6 + 2 * i] or 0)), float(row[7 + 2 * i] or 0)
                except (TypeError, ValueError):
                    continue
                if uma:
                    out[(rid, uma)] = pay
    return out


def load_predictions() -> dict[str, pd.DataFrame]:
    arms = {}
    for name, path in (("A", PHASE4_DIR / "predictions_baseline.parquet"), ("B", PHASE4_DIR / "predictions_baseline_plus_review_v2_nogoing.parquet"),
                       ("B2", PHASE4_DIR / "predictions_baseline_plus_review_v2.parquet")):
        if path.exists():
            arms[name] = pd.read_parquet(path)[["race_id", "date", "horse_id", "umaban", "target", "odds", "win_payout", "ranker_win_probability",
                                                "prediction_rank", "field_size"]].assign(scenario=0)
    for name in ("C", "CX", "D", "E", "EX"):
        path = ABLATION_DIR / f"predictions_{name}.parquet"
        if path.exists():
            arms[name] = pd.read_parquet(path)
    return arms


def race_info() -> pd.DataFrame:
    h, r, p = load_review_tables()
    info = build_runs(h, r, p, load_track_cd()).drop_duplicates("race_id")[["race_id", "track", "surface", "distance_m", "going", "field_size"]]
    info["dband"] = distance_band_name(info["distance_m"])
    return info


def summarize(rows: pd.DataFrame, place: dict) -> dict:
    races = rows["race_id"].nunique()
    winners = rows[rows["target"] == 1]
    top1 = rows[rows["prediction_rank"] == 1]
    invest = len(top1) * 100
    place_pay = sum(place.get((rid, int(u)), 0.0) for rid, u in zip(top1["race_id"], top1["umaban"]))
    return {"races": races, "top1_hit": float(top1["target"].mean()),
            "winner_logloss": float(-np.log(np.clip(winners["ranker_win_probability"].to_numpy(), 1e-6, 1)).mean()),
            "top1_win_roi": float(top1["win_payout"].sum() / invest * 100) if invest else np.nan,
            "top1_place_roi": float(place_pay / invest * 100) if invest else np.nan}


def bootstrap(a: pd.DataFrame, b: pd.DataFrame, n: int = 2000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    wa = a[a["target"] == 1].set_index("race_id")["ranker_win_probability"]
    wb = b[b["target"] == 1].set_index("race_id")["ranker_win_probability"]
    common = wa.index.intersection(wb.index)
    diff = -np.log(np.clip(wb.loc[common].to_numpy(), 1e-6, 1)) + np.log(np.clip(wa.loc[common].to_numpy(), 1e-6, 1))
    samples = rng.choice(diff, size=(n, len(diff)), replace=True).mean(axis=1)
    return {"mean_diff": float(diff.mean()), "ci_low": float(np.percentile(samples, 2.5)), "ci_high": float(np.percentile(samples, 97.5)),
            "races": int(len(diff))}


def md_table(frame: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    cols = list(frame.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for row in frame.astype(object).itertuples(index=False):
        cells = []
        for v in row:
            if isinstance(v, (float, np.floating)):
                cells.append(floatfmt.format(v) if np.isfinite(v) else "")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def arm_tables(arms: dict[str, pd.DataFrame], info: pd.DataFrame, place: dict, out: Path) -> dict:
    cond = {k: v[v["scenario"] == 0] for k, v in arms.items()}
    common = set.intersection(*[set(v["race_id"]) for v in cond.values()])
    cond = {k: v[v["race_id"].isin(common)].merge(info[["race_id", "track", "surface", "dband", "going"]], on="race_id", how="left") for k, v in cond.items()}
    for v in cond.values():
        v["gate_band"] = pd.cut((v["umaban"] - 1) / (v["field_size"] - 1).clip(lower=1), [-0.01, 1 / 3, 2 / 3, 1.0], labels=["内", "中", "外"])
        v["year"] = pd.to_datetime(v["date"]).dt.year
    names = [a for a in ARM_ORDER if a in cond]
    overall = pd.DataFrame([{"arm": ARM_LABEL[a], **summarize(cond[a], place)} for a in names])
    overall.to_csv(out / "arm_summary.csv", index=False)
    pairs = [("A", "B"), ("B", "B2"), ("B", "C"), ("B2", "C"), ("C", "CX"), ("C", "D"), ("D", "E"), ("E", "EX"), ("B", "E")]
    diffs = [{"arm": ARM_LABEL[cur], "vs": prev, **bootstrap(cond[prev], cond[cur])} for prev, cur in pairs if prev in cond and cur in cond]
    diff_df = pd.DataFrame(diffs)
    diff_df.to_csv(out / "bootstrap_diffs.csv", index=False)
    breakdowns = {}
    for key in ("year", "dband", "track", "surface", "gate_band", "going"):
        rows = []
        for a in names:
            for value, sub in cond[a].groupby(key, observed=True):
                rows.append({"arm": a, key: value, **summarize(sub, place)})
        table = pd.DataFrame(rows)
        table.to_csv(out / f"breakdown_{key}.csv", index=False)
        breakdowns[key] = table
    return {"overall": overall, "diffs": diff_df, "breakdowns": breakdowns, "common_races": len(common), "cond": cond}


def breakdown_md(table: pd.DataFrame, key: str, arms: list[str], metric: str) -> str:
    wide = table.pivot(index=key, columns="arm", values=metric)[arms]
    n = table[table["arm"] == arms[0]].set_index(key)["races"]
    wide.insert(0, "races", n.astype(int))
    wide = wide.reset_index()
    if key == "year":
        wide[key] = wide[key].astype(int)
    return md_table(wide.round(4), "{:.4f}")


def scenario_tables(arms: dict[str, pd.DataFrame], info: pd.DataFrame, place: dict) -> str:
    """馬場: (a)条件付き(確定馬場を指定) (b)馬場事前確率で混合(予測可能な範囲) (c)単一シナリオ固定 を別表で。"""
    prior = pd.read_parquet(V3_DIR / "races.parquet")[["race_id", "going_p1", "going_p2", "going_p3", "going_p4"]]
    out = []
    pri = info.merge(prior, on="race_id", how="left")
    pri = pri[pri["going"].isin([1, 2, 3, 4]) & pri["going_p1"].notna() & (pd.to_datetime("2021-09-01") <= pd.Timestamp("2026-08-31"))]
    p = pri[["going_p1", "going_p2", "going_p3", "going_p4"]].to_numpy()
    actual = pri["going"].astype(int).to_numpy() - 1
    ll = -np.log(np.clip(p[np.arange(len(p)), actual], 1e-6, 1)).mean()
    acc = (p.argmax(axis=1) == actual).mean()
    uniform = -np.log(0.25)
    out.append(f"### 馬場の事前予測(言い当てる問題。天気予報等は使わず、過去の場×芝ダ×月の頻度のみ)\n\n"
               f"全レース {len(pri):,} の馬場4区分の対数損失 {ll:.3f}(一様 {uniform:.3f})、最頻区分の的中率 {acc:.1%}(常に良なら {(actual == 0).mean():.1%})。\n")
    rows = []
    for name in ("C", "E"):
        if name not in arms:
            continue
        pr = arms[name]
        cond = pr[pr["scenario"] == 0]
        common = set(cond["race_id"]) & set(pri["race_id"])
        c0 = cond[cond["race_id"].isin(common)]
        rows.append({"arm": name, "evaluation": "条件付き(確定馬場を指定)", **summarize(c0, place)})
        wide = pr[pr["scenario"].isin([1, 2, 3, 4])].pivot_table(index=["race_id", "horse_id"], columns="scenario", values="ranker_win_probability")
        wide = wide.reset_index().merge(pri[["race_id", "going_p1", "going_p2", "going_p3", "going_p4"]], on="race_id")
        mix = sum(wide[g] * wide[f"going_p{g}"] for g in (1, 2, 3, 4))
        wide["ranker_win_probability"] = mix
        meta = c0[["race_id", "horse_id", "target", "umaban", "odds", "win_payout"]]
        wide = wide[["race_id", "horse_id", "ranker_win_probability"]].merge(meta, on=["race_id", "horse_id"])
        wide["prediction_rank"] = wide.groupby("race_id")["ranker_win_probability"].rank(method="first", ascending=False).astype(int)
        rows.append({"arm": name, "evaluation": "事前確率で4シナリオを混合(予測可能な範囲)", **summarize(wide, place)})
        for g in (1, 2, 3, 4):
            s = pr[pr["scenario"] == g]
            s = s[s["race_id"].isin(common)]
            rows.append({"arm": name, "evaluation": f"シナリオ{g}({['良', '稍重', '重', '不良'][g - 1]})固定を全レースに適用", **summarize(s, place)})
    out.append(md_table(pd.DataFrame(rows)))
    return "\n".join(out)


def position_eval(out: Path) -> str:
    pred = pd.read_parquet(V3_DIR / "position_pred.parquet")
    runs = pd.read_parquet(V3_DIR / "position_pref.parquet")
    h, r, p = load_review_tables()
    base = build_runs(h, r, p, load_track_cd())[["race_id", "horse_id", "date", "first_corner_relative_position", "surf_idx", "distance_m", "field_size", "umaban",
                                                 "late_speed_vs_field_s", "base_ability_seconds", "early_position_ability"]]
    d = base.merge(pred, on=["race_id", "horse_id"]).merge(runs[["race_id", "horse_id", "pref"]], on=["race_id", "horse_id"])
    d = d[(d["date"] >= "2021-09-01") & d["first_corner_relative_position"].notna() & d["fm_pos_exp"].notna() & (d["field_size"] >= 5)].copy()
    y = d["first_corner_relative_position"]
    d["gp"] = (d["umaban"] - 1) / (d["field_size"] - 1)
    d["gate_band"] = pd.cut(d["gp"], [-0.01, 1 / 3, 2 / 3, 1.0], labels=["内", "中", "外"])
    d["dband"] = distance_band_name(d["distance_m"])
    rows = []
    for name, col in (("定数(平均)", None), ("希望位置 pref のみ", "pref"), ("履歴のみ(hist)", "fm_pos_exp_hist"), ("履歴+枠・隣接馬・コース(gate)", "fm_pos_exp"),
                      ("枠・コース条件のみ(平均的な馬)", "fm_pos_nat")):
        pred_v = np.full(len(d), y.mean()) if col is None else d[col].to_numpy()
        dm = pred_v - pd.Series(pred_v, index=d.index).groupby(d["race_id"]).transform("mean").to_numpy()
        ym = y - y.groupby(d["race_id"]).transform("mean")
        corr = float(np.corrcoef(dm, ym)[0, 1]) if np.std(dm) > 0 else np.nan
        rows.append({"model": name, "MAE": float(np.abs(y - pred_v).mean()), "RMSE": float(np.sqrt(((y - pred_v) ** 2).mean())), "レース内相関": corr})
    overall = pd.DataFrame(rows)
    d["se_h"], d["se_g"] = (y - d["fm_pos_exp_hist"]) ** 2, (y - d["fm_pos_exp"]) ** 2
    seg = d.groupby(["surf_idx", "dband", "gate_band"], observed=True).agg(n=("se_g", "size"), rmse_hist=("se_h", lambda s: np.sqrt(s.mean())),
                                                                          rmse_gate=("se_g", lambda s: np.sqrt(s.mean()))).reset_index()
    seg["surface"] = seg["surf_idx"].map({0: "芝", 1: "ダ"})
    seg["改善率%"] = (1 - seg["rmse_gate"] / seg["rmse_hist"]) * 100
    seg = seg[["surface", "dband", "gate_band", "n", "rmse_hist", "rmse_gate", "改善率%"]]
    seg.to_csv(out / "position_by_segment.csv", index=False)
    # 位置取り負荷と終盤速度: 学習 2017-2021-08 / 評価 2021-09 以降のOLS(基礎能力・希望位置・枠を制御しても負荷が末脚を説明するか)
    frame = build_runs(h, r, p, load_track_cd())[["race_id", "horse_id", "date", "late_speed_vs_field_s", "base_ability_seconds", "early_position_ability"]]
    f = frame.merge(pd.read_parquet(V3_DIR / "position.parquet"), on=["race_id", "horse_id"])
    f = f.dropna(subset=["late_speed_vs_field_s", "base_ability_seconds", "fm_pos_load", "fm_back_prob", "fm_pref"])
    controls = ["base_ability_seconds", "fm_pref", "fm_gp", "fm_front_share", "early_position_ability"]
    tr, te = f[f["date"] < "2021-09-01"], f[f["date"] >= "2021-09-01"]
    ycol = "late_speed_vs_field_s"

    def fit_eval(cols):
        x = np.column_stack([np.ones(len(tr))] + [tr[c].fillna(0).to_numpy() for c in cols])
        beta = np.linalg.lstsq(x, tr[ycol].to_numpy(), rcond=None)[0]
        xt = np.column_stack([np.ones(len(te))] + [te[c].fillna(0).to_numpy() for c in cols])
        res = te[ycol].to_numpy() - xt @ beta
        r2 = 1 - np.sum(res ** 2) / np.sum((te[ycol] - te[ycol].mean()) ** 2)
        return beta, r2
    _, r0 = fit_eval(controls)
    rows = []
    for col, meaning in (("fm_back_prob", "A: 本来より後方になる確率"), ("fm_push", "B: 位置を取りに行く量(枠の自然位置-希望位置)"),
                         ("fm_pos_load", "B: 位置取り負荷(push×先行争い)"), ("fm_pos_shift", "期待位置-希望位置(+は後方)")):
        beta, r2 = fit_eval(controls + [col])
        sd = float(f[col].std())
        rows.append({"指標": f"{col}  {meaning}", "係数×1SD(秒, +は末脚が速い向き)": float(beta[-1] * sd), "検証R²の増分": r2 - r0})
    late = ("- 評価: 末脚(レース内の上がり比較 `late_speed_vs_field_s`)を、基礎能力・希望位置・枠位置・先行馬比率・既存の序盤能力で説明するOLS"
            f"(学習 〜2021-08, 検証 2021-09〜。制御変数のみの検証R² {r0:.4f})に、位置取り指標を**1つずつ**足した場合。指標同士が強く相関するため同時投入の符号は解釈しない。\n\n"
            + md_table(pd.DataFrame(rows), "{:.4f}"))
    return ("### 序盤位置の予測精度(2021-09〜、最初に観測できるコーナーの相対位置。0=先頭〜1=後方)\n\n" + md_table(overall, "{:.4f}") +
            "\n\n枠・隣接馬・コース条件を加えた gate が hist より改善したか(区分別の RMSE)。\n\n" + md_table(seg.round(4), "{:.4f}") +
            "\n\n### 位置取り負荷(代理指標)と末脚\n\n" + late + "\n")


def furlong_eval(out: Path) -> str:
    h, r, p = load_review_tables()
    runs = build_runs(h, r, p, load_track_cd())
    races = pd.read_parquet(V3_DIR / "races.parquet")
    classes = races[["race_id", "accel_sections", "furlong_class"]]
    info = runs.drop_duplicates("race_id")[["race_id", "date", "distance_m", "surface"]].merge(classes, on="race_id")
    info["dband"] = distance_band_name(info["distance_m"])
    info["status"] = np.where(info["furlong_class"].isna(), "判定不能", info["furlong_class"])
    dist = pd.crosstab([info["surface"], info["dband"]], info["status"], normalize="index").round(3).reset_index()
    counts = info["status"].value_counts().to_dict()
    # 適性説明力(選択 2019-2021 / 確認 2022〜)。全体と、クラスごと
    with_class = runs.merge(classes, on="race_id", how="left")
    apt, target = furlong.furlong_aptitude(with_class)
    rows = [{"period": "選択 2019-2021", "全クラス": furlong.aptitude_improvement(target, "2019-01-01", "2022-01-01")},
            {"period": "確認 2022以降", "全クラス": furlong.aptitude_improvement(target, "2022-01-01", "2027-01-01")}]
    for row, (s, e) in zip(rows, (("2019-01-01", "2022-01-01"), ("2022-01-01", "2027-01-01"))):
        for c in furlong.CLASSES:
            row[c] = furlong.aptitude_improvement(target[target["furlong_class"] == c], s, e)
    imp = pd.DataFrame(rows)
    # 事前のハロン戦確率の精度(2021-09〜): 多項対数損失を、芝ダ×距離帯のみの基準確率と比較
    test = races[races["race_id"].isin(info[(info["date"] >= "2021-09-01") & info["furlong_class"].notna()]["race_id"])]
    label = test["furlong_class"].map({c: i for i, c in enumerate(furlong.CLASSES)}).to_numpy().astype(int)
    full = test[[f"p_{c}" for c in furlong.CLASSES]].to_numpy()
    base = test[[f"pb_{c}" for c in furlong.CLASSES]].to_numpy()
    ok = np.isfinite(full).all(axis=1) & np.isfinite(base).all(axis=1)
    ll = lambda pr: float(-np.log(np.clip(pr[ok][np.arange(ok.sum()), label[ok]], 1e-6, 1)).mean())  # noqa: E731
    prior_txt = (f"検証 {int(ok.sum()):,} レースの多項対数損失: 事前モデル(コース・距離・馬場・頭数・先行馬構成) {ll(full):.4f} / "
                 f"基準(芝ダ×距離帯のみ) {ll(base):.4f} / 最頻クラス常時予測の的中率 {np.mean(base[ok].argmax(1) == label[ok]):.1%} → モデル {np.mean(full[ok].argmax(1) == label[ok]):.1%}")
    # 馬場シナリオで確率が変わるか
    shift = np.nanmean(np.abs(test[[f"p1_{c}" for c in furlong.CLASSES]].to_numpy() - test[[f"p4_{c}" for c in furlong.CLASSES]].to_numpy()).sum(axis=1)) / 2
    return ("### 判定結果の内訳(2015年〜のJRA平地)\n\n" + f"レース数の内訳: {counts}\n\n" + md_table(dist, "{:.3f}") +
            "\n\n### 持続距離適性の推定精度(期待超過の二乗誤差の改善率。0に近い=説明力は小さい)\n\n" + md_table(imp, "{:.5f}") +
            "\n\n### 事前のハロン戦確率分布\n\n" + prior_txt + f"\n\n良(1)と不良(4)でクラス確率が動く幅(全変動距離の平均): {shift:.3f}\n")


def external_eval() -> str:
    cal = pd.read_parquet(V3_DIR / "external_calibration.parquet").dropna()
    ext = pd.read_parquet(V3_DIR / "external.parquet")
    e = pd.read_parquet(V3_DIR / "external_runs.parquet")
    share = e.groupby("kubun")["time_z"].apply(lambda s: s.notna().mean())
    pick = cal.iloc[[0, len(cal) // 2, -1]]
    return ("### 地方・海外チャネル\n\n"
            f"- 時計から標準化できた割合: 地方 {share.get('A', 0):.1%}、海外 {share.get('B', 0):.1%}(海外は基準時計を作る標本が無く能力に入らない)。\n"
            f"- JRA尺度への換算(月次walk-forward回帰 fig = a + b z, {len(cal)}か月分): " +
            "; ".join(f"{r.month:%Y-%m} a={r.a:+.2f} b={r.b:.2f} (ペア{int(r.pairs):,})" for r in pick.itertuples()) + "\n"
            f"- JRA走のうち地方走が能力に寄与した走: {(ext['v3_ext_runs'] > 0).mean():.1%}(寄与重みの平均 {ext.loc[ext['v3_ext_runs'] > 0, 'v3_ext_weight'].mean():.2f})、"
            f"直近3走に地方・海外を含む走: {(ext['v3_ext_last3'] > 0).mean():.1%}。\n"
            f"- 能力の変化量 `v3_ext_gap` の標準偏差(寄与した走): {ext.loc[ext['v3_ext_runs'] > 0, 'v3_ext_gap'].std():.3f} 秒相当、絶対値の95%点 {ext.loc[ext['v3_ext_runs'] > 0, 'v3_ext_gap'].abs().quantile(.95):.3f}。\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "raceverse_v3")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    arms = load_predictions()
    info = race_info()
    place = place_payouts()
    sections = []
    res = arm_tables(arms, info, place, args.out)
    names = [a for a in ARM_ORDER if a in res["cond"]]
    sections.append(f"## 1. Ranker walk-forward(2021-09〜2026-08、共通 {res['common_races']:,} レース、確定馬場を指定した条件付き評価)\n\n"
                    "確定馬場を特徴に使うアーム(C以降)は『馬場を正しく指定できた場合』の条件付き評価。本番想定の馬場予測精度は第2節。\n\n" +
                    md_table(res["overall"].round(4), "{:.4f}") + "\n\nwinner logloss の差(arm − 比較対象。負ならarmが良い。レース単位ブートストラップ2000回の95%区間):\n\n" +
                    md_table(res["diffs"].round(4), "{:.4f}"))
    sections.append("## 2. 馬場シナリオ評価\n\n" + scenario_tables(arms, info, place))
    for key, title in (("year", "年別"), ("dband", "距離帯別"), ("surface", "芝・ダート別"), ("gate_band", "枠順別(内=馬番の前1/3)"), ("going", "馬場状態別(1良2稍重3重4不良)"), ("track", "競馬場別")):
        t = res["breakdowns"][key]
        sections.append(f"### {title}: winner logloss(小さいほど良い)\n\n" + breakdown_md(t, key, names, "winner_logloss") +
                        f"\n\n{title}: Top1的中率\n\n" + breakdown_md(t, key, names, "top1_hit") +
                        f"\n\n{title}: 単勝回収率(参考)\n\n" + breakdown_md(t, key, names, "top1_win_roi") +
                        f"\n\n{title}: 複勝回収率(参考)\n\n" + breakdown_md(t, key, names, "top1_place_roi"))
    sections.append("## 3. Formation(位置取り)の検証\n\n" + position_eval(args.out))
    sections.append("## 4. ハロン戦(持続距離)の検証\n\n" + furlong_eval(args.out))
    sections.append("## 5. 地方・海外チャネル\n\n" + external_eval())
    (args.out / "phase4_validation.md").write_text("# RACEVERSE 回顧v3 Phase 4 検証\n\n" + "\n\n".join(sections) + "\n", encoding="utf-8")
    print(f"wrote {args.out / 'phase4_validation.md'}")


if __name__ == "__main__":
    main()
