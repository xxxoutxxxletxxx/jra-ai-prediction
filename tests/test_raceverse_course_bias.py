import dataclasses
import unittest

import numpy as np
import pandas as pd

from raceverse.config import CourseBiasConfig, RaceverseConfig
from raceverse.course_bias import (CourseBiasEngine, bias_feature_block, draw_group, pace_bucket, style_from_q,
                                   style_ids, meet_stage)
from raceverse.performance import GOING_ABILITY_FEATURES, MULTI_ABILITY_FEATURES, PERF_FEATURES, PERF_LEVELS, level_indices, perf_features
from raceverse.pipeline import _store_path
from raceverse.reports import race_markdown, result_to_json
from raceverse.simulator import check_invariants, simulate_race
from raceverse_fixtures import make_bias, make_bundle, make_ctx, make_snapshot


def synthetic_history(seed: int = 0, n_days: int = 40, races_per_day: int = 4, field: int = 12):
    """同じコースで開催日ごとにレースを並べた合成データ(逃げ有利・内枠有利を仕込む)。"""
    rng = np.random.default_rng(seed)
    races, runs = [], []
    for day in range(n_days):
        date = pd.Timestamp("2024-01-06") + pd.Timedelta(days=7 * day)
        for r in range(races_per_day):
            rid = f"R{day:03d}{r}"
            races.append({"race_id": rid, "date": date, "surface": "turf", "track": "05", "distance_m": 1600, "track_cd": "11",
                          "course_kubun": "A", "meet_id": f"2024-05-{day // 8 + 1:02d}", "meet_day": day % 8 + 1,
                          "going": 1, "pace_delta": float(rng.normal(0, 0.6)), "field_size": field, "is_upcoming": False})
            q = rng.permutation(field) / (field - 1)
            wk = np.clip(np.ceil(np.arange(1, field + 1) * 8.0 / field).astype(int), 1, 8)
            score = -2.0 * q - 0.15 * wk + rng.gumbel(size=field)  # 前・内ほど勝ちやすい
            finish = np.empty(field, dtype=int)
            finish[np.argsort(-score)] = np.arange(1, field + 1)
            rank = np.argsort(np.argsort(q)) + 1
            for i in range(field):
                runs.append({"race_id": rid, "wakuban": int(wk[i]), "finish": int(finish[i]), "q_early": float(q[i]),
                             "early_rank": int(rank[i])})
    races = pd.DataFrame(races)
    return races, pd.DataFrame(runs)


class StyleAssignmentTest(unittest.TestCase):
    def test_meeting_stage_is_week_one_only_then_separates_later_weeks(self):
        np.testing.assert_array_equal(meet_stage(np.array([1, 2, 3, 4, 5, 6, 8])), [0, 0, 1, 1, 2, 2, 2])

    def test_only_the_front_most_horse_is_lead_and_thresholds_apply(self):
        q = np.array([[0.05, 0.0, 0.3, 0.31, 0.7, 0.71, 1.0], [0.4, 0.2, 0.9, 0.0, 0.5, 0.6, 0.1]])
        sid = style_ids(q, 0.30, 0.70)
        self.assertEqual(sid[0].tolist(), [1, 0, 1, 2, 2, 3, 3])
        self.assertEqual((sid == 0).sum(axis=1).tolist(), [1, 1])

    def test_history_style_uses_actual_first_corner_rank(self):
        sid = style_from_q(np.array([0.0, 0.1, 0.5, 0.9]), np.array([True, False, False, False]), 0.30, 0.70)
        self.assertEqual(sid.tolist(), [0, 1, 2, 3])

    def test_draw_group_and_pace_bucket(self):
        self.assertEqual(draw_group(np.arange(1, 9)).tolist(), [0, 0, 0, 1, 1, 1, 2, 2])
        self.assertEqual(pace_bucket(np.array([-1.0, 0.0, 1.0]), [-0.35, 0.35]).tolist(), [0, 1, 2])


class AsOfEngineTest(unittest.TestCase):
    def setUp(self):
        self.races, self.runs = synthetic_history()
        self.cfg = CourseBiasConfig(number_rank_enabled=True)
        self.target_pos = int(self.races.index[self.races["date"] == pd.Timestamp("2024-01-06") + pd.Timedelta(days=7 * 20)][1])

    def _bias(self, runs, races=None):
        engine = CourseBiasEngine(self.races if races is None else races, runs, self.cfg)
        return engine.get(self.target_pos)

    def _arrays(self, bias):
        return [getattr(bias, f.name) for f in dataclasses.fields(bias) if isinstance(getattr(bias, f.name), np.ndarray)]

    def test_no_history_gives_neutral_features(self):
        engine = CourseBiasEngine(self.races, self.runs, self.cfg)
        bias = engine.get(0)  # 最初の開催日: 参照できる過去が無い
        for arr in (bias.style_win, bias.style_place, bias.draw_win, bias.draw_place, bias.inter, bias.pstyle_win,
                    bias.pstyle_place, bias.pdraw, bias.distance_change_win, bias.distance_change_place):
            np.testing.assert_allclose(arr, 0.0, atol=1e-12)
        self.assertEqual(bias.style_n.sum(), 0)

    def test_results_on_or_after_the_race_date_are_never_used(self):
        date = self.races.at[self.target_pos, "date"]
        base = self._bias(self.runs)
        shuffled = self.runs.copy()
        late = self.races.loc[self.races["date"] >= date, "race_id"]  # 同日・未来の結果をまるごと入れ替える
        mask = shuffled["race_id"].isin(set(late))
        rng = np.random.default_rng(1)
        shuffled.loc[mask, "finish"] = shuffled.loc[mask].groupby("race_id")["finish"].transform(lambda s: rng.permutation(s.to_numpy()))
        shuffled.loc[mask, "q_early"] = 1.0 - shuffled.loc[mask, "q_early"]
        for a, b in zip(self._arrays(base), self._arrays(self._bias(shuffled))):
            np.testing.assert_array_equal(a, b)

    def test_past_results_do_change_the_statistics(self):
        date = self.races.at[self.target_pos, "date"]
        base = self._bias(self.runs)
        flipped = self.runs.copy()
        past = flipped["race_id"].isin(set(self.races.loc[self.races["date"] < date, "race_id"]))
        flipped.loc[past, "finish"] = flipped.loc[past].groupby("race_id")["finish"].transform(lambda s: s.max() + 1 - s)
        self.assertFalse(np.allclose(base.style_win, self._bias(flipped).style_win))

    def test_distance_change_course_bias_uses_prior_completed_races_and_shrinks(self):
        races, runs = [], []
        prior_distances = (1800, 1600, 1400)
        horses = []
        for group, distance in enumerate(prior_distances):
            ids = [f"H{group}-{i}" for i in range(4)]
            horses.extend((horse_id, group) for horse_id in ids)
            race_id = f"prior-{group}"
            races.append({"race_id": race_id, "date": pd.Timestamp("2024-01-01"), "surface": "turf",
                          "track": "05", "distance_m": distance, "track_cd": "11", "course_kubun": "A",
                          "meet_id": "M0", "meet_day": 1, "going": 1, "pace_delta": 0.0,
                          "field_size": 4, "is_upcoming": False})
            runs.extend({"race_id": race_id, "horse_id": horse_id, "finish": i + 1, "wakuban": i + 1,
                         "q_early": 0.5, "early_rank": 2, "umaban": i + 1, "popularity": i + 1}
                        for i, horse_id in enumerate(ids))
        race_id = "history-course"
        races.append({"race_id": race_id, "date": pd.Timestamp("2024-01-08"), "surface": "turf",
                      "track": "05", "distance_m": 1600, "track_cd": "11", "course_kubun": "A",
                      "meet_id": "M1", "meet_day": 1, "going": 1, "pace_delta": 0.0,
                      "field_size": 12, "is_upcoming": False})
        for i, (horse_id, _) in enumerate(horses):
            runs.append({"race_id": race_id, "horse_id": horse_id,
                         "finish": i + 1, "wakuban": i % 8 + 1, "q_early": 0.5,
                         "early_rank": 2, "umaban": i + 1, "popularity": i + 1})
        races.append({"race_id": "target", "date": pd.Timestamp("2024-01-15"), "surface": "turf",
                      "track": "05", "distance_m": 1600, "track_cd": "11", "course_kubun": "A",
                      "meet_id": "M2", "meet_day": 1, "going": 1, "pace_delta": 0.0,
                      "field_size": 12, "is_upcoming": True})
        races.append({"race_id": "future", "date": pd.Timestamp("2024-01-22"), "surface": "turf",
                      "track": "05", "distance_m": 1600, "track_cd": "11", "course_kubun": "A",
                      "meet_id": "M3", "meet_day": 1, "going": 1, "pace_delta": 0.0,
                      "field_size": 12, "is_upcoming": False})
        runs.extend({"race_id": "future", "horse_id": horse_id, "finish": 12 - i,
                     "wakuban": i % 8 + 1, "q_early": 0.5, "early_rank": 2,
                     "umaban": i + 1, "popularity": i + 1}
                    for i, (horse_id, _) in enumerate(horses))

        races_frame, runs_frame = pd.DataFrame(races), pd.DataFrame(runs)
        engine = CourseBiasEngine(races_frame, runs_frame, self.cfg)
        bias = engine.get(4)
        self.assertGreater(bias.distance_change_win[1], bias.distance_change_win[0])
        self.assertGreater(bias.distance_change_win[1], bias.distance_change_win[2])
        self.assertTrue(np.isfinite(bias.distance_change_place).all())
        future_changed = runs_frame.copy()
        future = future_changed["race_id"].eq("future")
        future_changed.loc[future, "finish"] = 13 - future_changed.loc[future, "finish"]
        asof = CourseBiasEngine(races_frame, future_changed, self.cfg).get(4)
        np.testing.assert_array_equal(bias.distance_change_win, asof.distance_change_win)
        np.testing.assert_array_equal(bias.distance_change_place, asof.distance_change_place)

    def test_planted_front_and_inner_advantage_is_recovered_with_shrinkage(self):
        bias = self._bias(self.runs)
        self.assertGreater(bias.style_win[0], bias.style_win[3])        # 逃げ > 追込
        self.assertGreater(bias.draw_win[0], bias.draw_win[7])          # 内枠 > 外枠
        self.assertTrue(np.isfinite(bias.inter).all() and np.abs(bias.inter).max() < 0.6)
        thin = CourseBiasEngine(self.races[self.races["race_id"].isin(set(self.races["race_id"][:6]))],
                                self.runs, self.cfg)
        self.assertEqual(thin.H["race_id"].nunique(), 6)

    def test_disabling_number_rank_keeps_other_course_biases_unchanged(self):
        enabled = CourseBiasEngine(self.races, self.runs, self.cfg).get(self.target_pos)
        disabled_cfg = dataclasses.replace(self.cfg, number_rank_enabled=False)
        disabled = CourseBiasEngine(self.races, self.runs, disabled_cfg).get(self.target_pos)

        self.assertIsNotNone(enabled.number_rank_profile)
        self.assertIsNone(disabled.number_rank_profile)
        for field in ("style_win", "style_place", "draw_win", "draw_place", "inter",
                      "pstyle_win", "pstyle_place", "pdraw"):
            np.testing.assert_array_equal(getattr(disabled, field), getattr(enabled, field))


    def test_few_samples_shrink_toward_the_parent(self):
        races, runs = self.races.copy(), self.runs.copy()
        first = races.index[:2]
        races.loc[first, "course_kubun"] = "B"                           # 2レースだけのコース条件
        engine_few = CourseBiasEngine(races, runs, self.cfg)
        pos = int(races.index[(races["date"] > races.loc[first, "date"].max())][0])
        thin = engine_few.get(pos)
        wide = CourseBiasEngine(self.races, self.runs, self.cfg).get(pos)
        self.assertLess(np.abs(thin.style_win - wide.style_win).max(), 0.5)

    def test_sample_counts_are_kept(self):
        bias = self._bias(self.runs)
        self.assertGreater(bias.style_n.sum(), 0)
        self.assertGreater(bias.draw_n.sum(), 0)

    def test_same_meet_samples_are_separated_when_course_key_changes(self):
        baseline = CourseBiasEngine(self.races, self.runs, self.cfg).get(self.target_pos)
        target = self.races.iloc[self.target_pos]
        past = self.races[
            (self.races["meet_id"] == target["meet_id"])
            & (self.races["date"] < target["date"])
        ]
        changed = self.races.copy()
        changed.loc[past.index[0], "track_cd"] = "12"
        after_change = CourseBiasEngine(changed, self.runs, self.cfg).get(self.target_pos)
        self.assertEqual(baseline.style_n_meet.sum() - after_change.style_n_meet.sum(), 12)
        self.assertEqual(baseline.draw_n_meet.sum() - after_change.draw_n_meet.sum(), 12)

    def test_track_stage_prior_pools_across_course_layouts_without_mixing_stages(self):
        races, runs = self.races.copy(), self.runs.copy()
        meta = races.set_index("race_id")[["meet_day"]]
        for race_id, group in runs.groupby("race_id"):
            is_opening = meta.at[race_id, "meet_day"] <= 2
            score = (
                group["early_rank"].to_numpy() + 0.25 * group["wakuban"].to_numpy()
                if is_opening else
                13 - group["early_rank"].to_numpy() + 0.25 * (9 - group["wakuban"].to_numpy())
            )
            runs.loc[group.index, "finish"] = np.argsort(np.argsort(score)) + 1

        opening_rows = races["meet_day"].le(2)
        races.loc[opening_rows, "course_kubun"] = "B"
        races.loc[opening_rows, "track_cd"] = "12"
        opening_pos = int(races.index[races["meet_day"].eq(1)][-1])
        later_pos = int(races.index[races["meet_day"].eq(3)][-1])
        races.loc[opening_pos, ["course_kubun", "track_cd"]] = ["A", "11"]

        engine = CourseBiasEngine(races, runs, self.cfg)
        opening_bias = engine.get(opening_pos)
        later_bias = engine.get(later_pos)
        no_track_stage_cfg = dataclasses.replace(self.cfg, k_track_stage=1e12)
        opening_without_track_stage = CourseBiasEngine(races, runs, no_track_stage_cfg).get(opening_pos)
        opening_style_advantage = opening_bias.style_win[0] - opening_bias.style_win[3]
        self.assertGreater(
            opening_style_advantage,
            opening_without_track_stage.style_win[0] - opening_without_track_stage.style_win[3],
        )
        self.assertGreater(opening_style_advantage, later_bias.style_win[0] - later_bias.style_win[3])
        opening_draw_advantage = opening_bias.draw_win[:2].mean() - opening_bias.draw_win[6:].mean()
        self.assertGreater(
            opening_draw_advantage,
            opening_without_track_stage.draw_win[:2].mean() - opening_without_track_stage.draw_win[6:].mean(),
        )
        self.assertGreater(opening_draw_advantage, later_bias.draw_win[:2].mean() - later_bias.draw_win[6:].mean())

    def test_number_rank_profile_smooths_popularity_adjusted_position_results(self):
        races, runs = synthetic_history()
        runs["umaban"] = runs.groupby("race_id").cumcount() + 1
        runs["popularity"] = np.where(runs["umaban"].eq(1), 12, runs["umaban"] - 1)
        runs["finish"] = runs["umaban"]
        engine = CourseBiasEngine(races, runs, self.cfg)
        profile = engine.get(self.target_pos).number_rank_profile
        self.assertIsNotNone(profile)
        self.assertGreater(profile[0], 0.0)
        self.assertGreater(profile[0], profile[1])
        self.assertLess(np.max(np.abs(np.diff(profile))), 0.25)

        no_signal = runs.copy()
        no_signal["popularity"] = no_signal["finish"]
        neutral = CourseBiasEngine(races, no_signal, self.cfg).get(self.target_pos).number_rank_profile
        np.testing.assert_array_equal(neutral, np.zeros(9))

        date = races.at[self.target_pos, "date"]
        future_ids = set(races.loc[races["date"] >= date, "race_id"])
        changed_future = runs.copy()
        future = changed_future["race_id"].isin(future_ids)
        changed_future.loc[future, "finish"] = 13 - changed_future.loc[future, "finish"]
        asof_profile = CourseBiasEngine(races, changed_future, self.cfg).get(self.target_pos).number_rank_profile
        np.testing.assert_array_equal(profile, asof_profile)


class StoreCacheVersionTest(unittest.TestCase):
    def test_number_rank_switch_has_a_distinct_store_cache_key(self):
        from types import SimpleNamespace

        ds = SimpleNamespace(races=pd.DataFrame({
            "is_upcoming": [False],
            "date": [pd.Timestamp("2025-01-01")],
        }))
        disabled = RaceverseConfig()
        enabled = RaceverseConfig()
        enabled.course_bias.number_rank_enabled = True

        self.assertNotEqual(_store_path(disabled, ds), _store_path(enabled, ds))


class BiasFeatureTest(unittest.TestCase):
    def test_supported_levels_exclude_full_and_bias_levels_use_new_columns(self):
        self.assertNotIn("full", PERF_LEVELS)
        self.assertEqual(len(level_indices("formation_bias")), 15)
        self.assertEqual(len(level_indices("pace_bias")), 20)
        self.assertEqual(PERF_LEVELS["formation_bias"][:3], ["ability_c", "q_c", "slot_c"])

    def test_features_are_centered_within_race_and_zero_without_bias(self):
        ctx = make_ctx(n=12, seed=3)
        rng = np.random.default_rng(0)
        q = rng.random((50, 12))
        pace = rng.normal(0, 0.6, 50)
        slot = np.zeros((50, 12))
        plain = perf_features(ctx, q, slot, pace)
        for name in PERF_FEATURES[5:]:
            self.assertTrue((plain[:, :, PERF_FEATURES.index(name)] == 0).all())
        ctx.jockey_course_rates = np.column_stack([
            np.linspace(0.03, 0.12, ctx.n),
            np.linspace(0.10, 0.28, ctx.n),
            np.linspace(0.20, 0.48, ctx.n),
        ])
        ctx.bias = make_bias()
        ctx.bias.number_rank_profile = np.linspace(0.5, -0.5, 9)
        f = perf_features(ctx, q, slot, pace)
        for name in PERF_FEATURES[5:]:
            if name in GOING_ABILITY_FEATURES or name in MULTI_ABILITY_FEATURES:
                continue
            col = f[:, :, PERF_FEATURES.index(name)]
            np.testing.assert_allclose(col.mean(axis=1), 0.0, atol=1e-12)
            self.assertGreater(col.std(), 0.0, name)
        np.testing.assert_array_equal(f[:, :, :5], plain[:, :, :5])  # 既存特徴量は変わらない

    def test_style_feature_follows_the_sampled_early_position_and_pace_follows_the_sampled_pace(self):
        ctx = make_ctx(n=8, seed=2)
        bias = make_bias(seed=5)
        q = np.tile(np.linspace(0.0, 1.0, 8), (2, 1))
        fast = bias_feature_block(bias, ctx.wakuban, q, np.array([-1.0, 1.0]))
        sid = style_ids(q, bias.front_q, bias.stalk_q)
        np.testing.assert_allclose(fast["style_win_bias_c"], bias.style_win[sid])
        np.testing.assert_allclose(fast["pace_style_win_bias_c"][0], bias.pstyle_win[0, sid[0]])  # 速いペース=区分0
        np.testing.assert_allclose(fast["pace_style_win_bias_c"][1], bias.pstyle_win[2, sid[1]])  # 遅いペース=区分2

    def test_distance_change_features_follow_each_horses_direction(self):
        ctx = make_ctx(n=3)
        ctx.distance_change_group = np.array([0, 1, 2])
        bias = make_bias()
        features = bias_feature_block(bias, ctx.wakuban, np.zeros((1, ctx.n)), np.zeros(1),
                                      distance_change_group=ctx.distance_change_group)
        np.testing.assert_array_equal(features["course_distance_change_win_bias_c"][0], bias.distance_change_win)
        np.testing.assert_array_equal(features["course_distance_change_place_bias_c"][0], bias.distance_change_place)

    def test_distance_change_level_is_experimental_and_not_the_default(self):
        from raceverse.backtest import ALL_LEVELS
        from raceverse.training import _performance_levels

        cfg = RaceverseConfig()
        self.assertNotIn("formation_bias_distance_change", _performance_levels(cfg))
        self.assertNotIn("pace_distance_change", _performance_levels(cfg))
        self.assertIn("formation_bias_distance_change", ALL_LEVELS)
        self.assertIn("pace_distance_change", ALL_LEVELS)
        cfg.performance.distance_change_experiment = True
        self.assertIn("formation_bias_distance_change", _performance_levels(cfg))
        self.assertIn("pace_distance_change", _performance_levels(cfg))

    def test_draw_features_do_not_depend_on_the_simulated_formation(self):
        ctx = make_ctx(n=8, seed=2)
        bias = make_bias(seed=5)
        a = bias_feature_block(bias, ctx.wakuban, np.random.default_rng(1).random((3, 8)), np.zeros(3))
        b = bias_feature_block(bias, ctx.wakuban, np.random.default_rng(2).random((3, 8)), np.zeros(3))
        np.testing.assert_array_equal(a["draw_win_bias_c"], b["draw_win_bias_c"])


class BiasSimulationTest(unittest.TestCase):
    def setUp(self):
        self.cfg = RaceverseConfig()
        self.bundle = make_bundle()
        self.snap = make_snapshot(n_horses=12)

    def _run(self, level, ctx, seed=7):
        return simulate_race(ctx, self.bundle, self.snap, self.cfg, n_sims=1500, perf_level=level, seed=seed, keep_samples=True)

    def test_invariants_and_same_random_stream_for_bias_levels(self):
        ctx = make_ctx(n=12, seed=4)
        ctx.bias = make_bias()
        for level in ("formation_bias", "pace_bias"):
            r = self._run(level, ctx)
            self.assertTrue(all(check_invariants(r).values()), level)
            self.assertIn("mean_rel_time_sec", r.horses)
        a, b = self._run("formation", ctx), self._run("formation_bias", ctx)
        np.testing.assert_array_equal(a.samples["q_adj"], b.samples["q_adj"])      # 同じ隊列抽選
        np.testing.assert_array_equal(a.samples["pace_delta"], b.samples["pace_delta"])

    def test_bias_coefficients_change_win_probability_through_the_performance_model_only(self):
        ctx = make_ctx(n=12, seed=4)
        ctx.bias = make_bias(seed=9)
        ctx.bias.style_win = np.array([2.0, 0.5, -0.5, -2.0])  # 逃げ・先行が非常に有利なコース
        model = self.bundle.perf_models["formation_bias"]
        base_coef = model.coef.copy()
        with_bias = base_coef.copy()
        with_bias[3] = -0.8  # style_win_bias_c の係数: 大きいほど走破時計が速い
        before = self._run("formation_bias", ctx).horses["win_probability"].to_numpy()
        model.coef = with_bias
        try:
            after = self._run("formation_bias", ctx)
        finally:
            model.coef = base_coef
        self.assertAlmostEqual(after.horses["win_probability"].sum(), 1.0)
        front_mean_q = after.samples["q_adj"].mean(axis=0)
        front = np.argsort(front_mean_q)[:3]
        rear = np.argsort(front_mean_q)[-3:]
        self.assertGreater(after.horses["win_probability"].to_numpy()[front].sum() - before[front].sum(),
                           after.horses["win_probability"].to_numpy()[rear].sum() - before[rear].sum())

    def test_jockey_course_rates_are_reported_and_change_simulated_win_probability(self):
        ctx = make_ctx(n=12, seed=4)
        ctx.jockey_course_rates = np.tile([0.05, 0.15, 0.28], (ctx.n, 1))
        ctx.jockey_course_rates[0] = [0.35, 0.55, 0.72]
        model = self.bundle.perf_models["formation_bias"]
        base_coef = model.coef.copy()
        with_rates = base_coef.copy()
        with_rates[-3] = -1.0
        before = self._run("formation_bias", ctx).horses
        model.coef = with_rates
        try:
            after = self._run("formation_bias", ctx).horses
        finally:
            model.coef = base_coef
        self.assertGreater(after.loc[0, "win_probability"], before.loc[0, "win_probability"])
        np.testing.assert_allclose(after["jockey_course_win_rate"], ctx.jockey_course_rates[:, 0])
        np.testing.assert_allclose(after["jockey_course_top2_rate"], ctx.jockey_course_rates[:, 1])
        np.testing.assert_allclose(after["jockey_course_place_rate"], ctx.jockey_course_rates[:, 2])
        result = self._run("formation_bias", ctx)
        payload = result_to_json(result)
        self.assertIn("jockey_course_rates", payload["horses"][0])
        self.assertIn("騎手コース勝率", race_markdown(result))

    def test_number_rank_profile_changes_simulated_win_probability_and_is_reported(self):
        ctx = make_ctx(n=12, seed=4)
        ctx.bias = make_bias()
        ctx.bias.number_rank_profile = np.linspace(0.5, -0.5, 9)
        self.cfg.course_bias.number_rank_enabled = True
        model = self.bundle.perf_models["formation_bias"]
        base_coef = model.coef.copy()
        before = self._run("formation_bias", ctx).horses
        with_bias = base_coef.copy()
        with_bias[PERF_LEVELS["formation_bias"].index("number_rank_advantage_c")] = -1.0
        model.coef = with_bias
        try:
            after = self._run("formation_bias", ctx)
        finally:
            model.coef = base_coef
        self.assertGreater(after.horses.loc[0, "win_probability"], before.loc[0, "win_probability"])
        self.assertGreater(after.horses.loc[0, "number_rank_advantage"],
                           after.horses.loc[ctx.n - 1, "number_rank_advantage"])
        payload = result_to_json(after)
        self.assertIn("number_rank_advantage", payload["horses"][0])
        self.assertIn("number_rank_profile", payload["race"])
        self.assertIn("人気対比の馬番傾向", race_markdown(after))

    def test_disabled_number_rank_switch_ignores_attached_profile(self):
        ctx = make_ctx(n=12, seed=4)
        ctx.bias = make_bias()
        ctx.bias.number_rank_profile = np.linspace(0.5, -0.5, 9)
        no_profile = dataclasses.replace(ctx, bias=dataclasses.replace(ctx.bias, number_rank_profile=None))

        disabled = self._run("formation_bias", ctx)
        baseline = self._run("formation_bias", no_profile)

        np.testing.assert_array_equal(disabled.horses["win_probability"], baseline.horses["win_probability"])
        self.assertFalse(disabled.race["number_rank_profile_enabled"])
        self.assertNotIn("number_rank_advantage", result_to_json(disabled)["horses"][0])
        self.assertNotIn("number_rank_profile", result_to_json(disabled)["race"])
        self.assertIn("人気対比の馬番プロファイル: 無効", race_markdown(disabled))

    def test_pace_fallback_keeps_bias_level_when_reference_is_missing(self):
        ctx = make_ctx(n=8, seed=6)
        ctx.bias = make_bias()
        ctx.early_ref = float("nan")
        r = self._run("pace_bias", ctx)
        self.assertEqual(r.perf_level, "formation_bias")
        ctx = make_ctx(n=8, seed=7)
        ctx.bias = make_bias()
        ctx.early_ref = float("nan")
        r = self._run("pace_distance_change", ctx)
        self.assertEqual(r.perf_level, "formation_bias_distance_change")


if __name__ == "__main__":
    unittest.main()
