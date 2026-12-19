import unittest

import numpy as np
import pandas as pd

from raceverse.v3 import furlong, going, position
from raceverse.v3.data import day_numbers, decay_matrix
from raceverse.v3.external import LOCAL_GRADE_SHADOW_COLUMNS, add_time_z, profile_with_external


def _runs(dates, going_codes, y, surface="turf", horse="h1"):
    return pd.DataFrame({
        "race_id": [f"r{i}" for i in range(len(dates))], "horse_id": horse, "date": pd.to_datetime(dates),
        "y": y, "surf_idx": 0 if surface == "turf" else 1, "going": going_codes})


class GoingTest(unittest.TestCase):
    def test_unseen_going_keeps_parent_and_zero_count(self):
        runs = _runs(["2024-01-01", "2024-02-01", "2024-03-01", "2024-04-01"], [1, 1, 1, 4], [1.0, 1.0, 1.0, 0.0])
        out = going.going_scenario_features(runs)
        last = out.iloc[-1]
        self.assertEqual(last["v3_going_n_s4"], 0.0)  # 不良の履歴は無い(直前の走は自分自身を含まない)
        self.assertGreater(last["v3_going_apt_s1"], last["v3_going_apt_s4"])
        self.assertGreater(last["v3_going_se_s4"], last["v3_going_se_s1"] - 1e-9)  # 履歴なしは不確実性が小さくならない
        self.assertTrue(np.isfinite(last["v3_going_apt_s4"]))  # 親(道悪→芝全体)から縮小した値で、平均能力とは確定しない

    def test_same_day_and_future_runs_are_not_used(self):
        runs = _runs(["2024-01-01", "2024-01-01", "2024-06-01"], [1, 1, 1], [5.0, 5.0, -5.0])
        out = going.going_scenario_features(runs)
        self.assertEqual(out["v3_going_n_s1"].iloc[0], 0.0)
        self.assertEqual(out["v3_going_n_s1"].iloc[1], 0.0)  # 同日の別走は使わない
        self.assertGreater(out["v3_going_n_s1"].iloc[2], 0.0)

    def test_select_scenario_picks_requested_going_and_invalid_is_nan(self):
        features = pd.DataFrame({f"v3_going_{n}_s{g}": [float(g)] * 2 for n in ("apt", "n", "se") for g in range(1, 5)})
        picked = going.select_scenario(features, pd.Series([3, 0]))
        self.assertEqual(picked["v3_going_apt"].iloc[0], 3.0)
        self.assertTrue(np.isnan(picked["v3_going_apt"].iloc[1]))

    def test_going_prior_uses_only_past_months(self):
        races = pd.DataFrame({"race_id": [f"r{i}" for i in range(4)], "date": pd.to_datetime(["2023-05-01", "2023-05-02", "2024-05-01", "2024-05-02"]),
                              "track": "05", "surface": "turf", "going": [4, 4, 1, 1]})
        prior = going.going_prior(races).set_index("race_id")
        self.assertAlmostEqual(prior.loc["r0", "going_p1"], 0.25, places=6)  # 履歴なしは一様
        self.assertGreater(prior.loc["r2", "going_p4"], prior.loc["r2", "going_p1"])  # 前年の同月が不良だった
        self.assertAlmostEqual(prior.loc["r2", ["going_p1", "going_p2", "going_p3", "going_p4"]].sum(), 1.0)


class FurlongTest(unittest.TestCase):
    def test_acceleration_length_and_decel(self):
        accel = np.array([12.8, 12.3, 12.4, 12.4, 12.3, 11.5, 11.3])
        self.assertEqual(furlong.detect_acceleration(accel), 2)
        self.assertEqual(furlong.detect_acceleration(np.array([12.0, 11.5, 11.8, 12.2, 12.5, 12.8])), 0)  # 加速なし=減速戦
        self.assertIsNone(furlong.detect_acceleration(np.array([12.0, 11.5, 11.8, 12.2])))  # 区間不足は判定不能

    def test_single_lap_blip_is_not_acceleration(self):
        blip = np.array([12.5, 12.4, 12.5, 12.4, 12.1, 12.5, 12.6])
        self.assertEqual(furlong.detect_acceleration(blip), 0)

    def test_undetermined_races_are_not_forced_to_decel(self):
        race = pd.DataFrame({"race_id": ["a", "b"], "distance_m": [1800, 1800], "lap_quality": ["ok", "reference_sparse"],
                             "laps_json": ["[12.8,12.4,12.4,12.4,12.4,12.2,11.6,11.4,11.2]", "[12.8,12.4,12.4,12.4,12.4,12.2,11.6,11.4,11.2]"]})
        out = furlong.classify_races(race)
        self.assertTrue(out["furlong_class"].iloc[0] in furlong.CLASSES)
        self.assertTrue(pd.isna(out["furlong_class"].iloc[1]) and np.isnan(out["accel_sections"].iloc[1]))

    def test_aptitude_is_past_only_and_unseen_class_has_zero_count(self):
        runs = _runs(["2024-01-01", "2024-02-01", "2024-03-01"], [1, 1, 1], [1.0, 1.0, -3.0])
        runs["furlong_class"] = ["f3", "f3", "decel"]
        apt, _ = furlong.furlong_aptitude(runs)
        self.assertEqual(apt["v3_apt_f2_n"].iloc[-1], 0.0)
        self.assertEqual(apt["v3_apt_f3_n"].iloc[0], 0.0)  # 最初の走は過去走なし
        self.assertEqual(apt["v3_apt_decel_n"].iloc[-1], 0.0)  # 今走(減速戦)の結果は自分の適性に入らない

    def test_expected_aptitude_weights_by_prior(self):
        apt = pd.DataFrame({"race_id": ["r"], "horse_id": ["h"], **{f"v3_apt_{c}": [float(i)] for i, c in enumerate(furlong.CLASSES)},
                            **{f"v3_apt_{c}_se": [0.5] for c in furlong.CLASSES}})
        prior = pd.DataFrame({"race_id": ["r"], **{f"p_{c}": [0.2] for c in furlong.CLASSES}})
        out = furlong.expected_aptitude(apt, prior)
        self.assertAlmostEqual(out["v3_apt_ev"].iloc[0], 0.2 * (0 + 1 + 2 + 3 + 4))


class PositionTest(unittest.TestCase):
    def test_history_excludes_same_day_and_future(self):
        runs = pd.DataFrame({"race_id": ["a", "b", "c"], "horse_id": "h", "date": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-03-01"]),
                             "first_corner_relative_position": [0.0, 0.0, 1.0]})
        out = position.horse_position_history(runs)
        self.assertEqual(out["pref_n"].iloc[0], 0.0)
        self.assertEqual(out["pref_n"].iloc[1], 0.0)
        self.assertLess(out["pref"].iloc[2], 0.5)  # 過去の先行傾向を反映(未来の追込は使わない)

    def test_unknown_dirt_course_is_dirt_start(self):
        runs = pd.DataFrame({"track": ["06", "06", "05"], "distance_m": [1200, 1800, 1600], "track_cd": ["24", "24", "23"],
                             "surf_idx": [1, 1, 1], "gp": [0.0, 0.5, 1.0]})
        out = position.add_turf_start(runs)
        self.assertEqual(out["turf_start"].tolist(), [1, 0, 1])  # 記述の無い中山ダ1800は、ダートスタートで確定
        self.assertEqual(out["turf_gate_x"].tolist(), [0.0, 0.0, 1.0])
        self.assertAlmostEqual(out["turf_start_m"].iloc[2], 180.0)  # 東京ダ1600: 外枠は内より約30m長い

    def test_prob_exceed_is_monotone_in_threshold(self):
        q = np.tile(np.array([[0.1, 0.3, 0.5, 0.7, 0.9]]), (3, 1))
        p = position.prob_exceed(q, np.array([0.2, 0.5, 0.8]))
        self.assertTrue(p[0] > p[1] > p[2])

    def test_race_context_marks_neighbors_and_front_counts(self):
        frame = pd.DataFrame({"race_id": "r", "umaban": [1, 2, 3, 4], "field_size": 4, "pref": [0.1, 0.9, 0.2, 0.8]})
        out = position.add_race_context(frame)
        self.assertEqual(out["nbr_in1"].iloc[0], 1.0)  # 内側に馬がいない端は競合なし扱い
        self.assertEqual(out["nbr_out1"].iloc[0], 0.9)
        self.assertEqual(out["front_cnt"].iloc[0], 2.0)
        self.assertEqual(out["front_cnt_in"].iloc[2], 1.0)


class ExternalTest(unittest.TestCase):
    def test_time_z_needs_past_reference_and_ignores_overseas_without_reference(self):
        rows = []
        for i in range(400):
            rows.append({"jyo": "42", "surface": "dirt", "distance_m": 1600, "going": 1, "time_s": 100.0 + (i % 5), "finish": 1.0,
                         "date": pd.Timestamp("2023-01-01") + pd.Timedelta(days=i % 20), "overseas": False})
        rows.append({"jyo": "42", "surface": "dirt", "distance_m": 1600, "going": 1, "time_s": 99.0, "finish": 1.0,
                     "date": pd.Timestamp("2023-06-01"), "overseas": False})
        rows.append({"jyo": "A4", "surface": "turf", "distance_m": 2400, "going": 1, "time_s": 150.0, "finish": 1.0,
                     "date": pd.Timestamp("2023-06-01"), "overseas": True})
        out = add_time_z(pd.DataFrame(rows))
        self.assertTrue(out["time_z"].iloc[:400].isna().all())  # 同月(基準の中身)には自分を使わない
        self.assertGreater(out["time_z"].iloc[400], 0)  # 速い時計は正
        self.assertTrue(np.isnan(out["time_z"].iloc[401]))  # 基準が作れない海外は能力に入れない
        self.assertTrue(np.isnan(out["intl_time_z"].iloc[401]))  # 海外時計も過去標本が無ければ出さない

    def test_international_time_z_uses_past_course_history_and_ignores_same_month(self):
        rows = []
        for i in range(40):
            rows.append({
                "jyo": "G0", "surface": "turf", "distance_m": 1600, "going": 1,
                "time_s": 100.0 + i % 5, "finish": 1.0, "overseas": True,
                "date": pd.Timestamp("2022-01-01") + pd.Timedelta(days=i * 3),
            })
        rows.extend([
            {"jyo": "G0", "surface": "turf", "distance_m": 1600, "going": 1, "time_s": 90.0,
             "finish": 1.0, "overseas": True, "date": pd.Timestamp("2023-02-05")},
            {"jyo": "G0", "surface": "turf", "distance_m": 1600, "going": 1, "time_s": 99.0,
             "finish": 1.0, "overseas": True, "date": pd.Timestamp("2023-02-20")},
        ])

        out = add_time_z(pd.DataFrame(rows))

        self.assertGreater(out["intl_time_z"].iloc[-1], 0.0)
        self.assertEqual(out["intl_time_ref_n"].iloc[-1], 40.0)

    def test_overseas_g1_and_hk_dubai_form_are_past_only(self):
        runs = pd.DataFrame({
            "race_id": ["same-day", "later"], "horse_id": ["h", "h"],
            "date": pd.to_datetime(["2024-06-02", "2024-07-02"]),
            "fig": [-2.0, -2.0], "base_ability_seconds": [-2.5, -2.0],
            "effective_race_count": [0.0, 1.0], "observed_skill_seconds": [np.nan, -2.0],
        })
        ext = pd.DataFrame({
            "horse_id": ["h", "h", "h", "h"],
            "date": pd.to_datetime(["2024-04-01", "2024-05-01", "2024-06-02", "2024-06-03"]),
            "overseas": [True, True, True, True], "jyo": ["G0", "A8", "C7", "C7"],
            "grade_code": ["A", "A", "A", "A"], "finish": [1, 2, 1, 1],
            "time_z": [np.nan] * 4, "intl_time_z": [0.5, 0.2, 0.8, 0.9],
            "intl_time_ref_n": [40.0, 20.0, 40.0, 40.0],
        })
        ext.loc[len(ext)] = {
            "horse_id": "h", "date": pd.Timestamp("2024-05-20"), "overseas": False,
            "jyo": "45", "grade_code": "A", "finish": 1, "time_z": 1.0,
            "intl_time_z": 1.0, "intl_time_ref_n": 100.0,
        }
        calibration = pd.DataFrame({"month": pd.to_datetime(["2024-01-01"]), "a": [np.nan], "b": [np.nan]})

        out = profile_with_external(runs, ext, calibration)

        self.assertTrue(set(LOCAL_GRADE_SHADOW_COLUMNS).isdisjoint(out.columns))
        first, later = out.iloc[0], out.iloc[1]
        self.assertGreater(first["v3_intl_g1_score"], 0.8)
        self.assertGreater(first["v3_intl_g1_win_count"], 0.9)
        self.assertGreater(first["v3_intl_hk_dubai_score"], 0.8)
        self.assertEqual(first["v3_intl_runs"], 2.0)  # 同日・未来・地方走は含めない
        self.assertAlmostEqual(first["v3_intl_best_time_z"], 0.5 * 0.5 ** (62 / 730.0))
        self.assertEqual(first["v3_intl_time_ref_n"], 40.0)
        self.assertEqual(later["v3_intl_runs"], 4.0)

    def test_overseas_placings_use_margin_and_ignore_unplaced_times(self):
        runs = pd.DataFrame({
            "race_id": ["close", "far", "unplaced"], "horse_id": ["close", "far", "unplaced"],
            "date": pd.to_datetime(["2024-06-01"] * 3),
            "fig": [np.nan] * 3, "base_ability_seconds": [0.0] * 3,
            "effective_race_count": [0.0] * 3, "observed_skill_seconds": [np.nan] * 3,
        })
        ext = pd.DataFrame({
            "horse_id": ["close", "far", "unplaced"],
            "date": pd.to_datetime(["2024-05-01"] * 3),
            "overseas": [True] * 3, "jyo": ["A6"] * 3,
            "grade_code": ["A"] * 3, "finish": [2, 2, 4],
            "margin_s": [0.1, 1.5, 0.1],
            "time_z": [np.nan] * 3, "intl_time_z": [1.0, 1.0, 3.0],
            "intl_time_ref_n": [40.0] * 3,
        })
        calibration = pd.DataFrame({
            "month": pd.to_datetime(["2024-01-01"]),
            "a": [np.nan], "b": [np.nan],
        })

        out = profile_with_external(runs, ext, calibration).set_index("horse_id")

        self.assertGreater(out.loc["close", "v3_intl_g1_score"], out.loc["far", "v3_intl_g1_score"])
        self.assertLess(out.loc["close", "v3_intl_g1_score"], 0.3)
        self.assertEqual(out.loc["unplaced", "v3_intl_g1_score"], 0.0)
        self.assertEqual(out.loc["unplaced", "v3_intl_best_time_z"], 0.0)

    def test_ext_runs_never_enter_last3_but_are_counted(self):
        runs = pd.DataFrame({"race_id": ["a", "b"], "horse_id": "h", "date": pd.to_datetime(["2024-01-01", "2024-06-01"]),
                             "fig": [-2.0, -2.0], "base_ability_seconds": [-2.5, -2.0], "effective_race_count": [0.0, 1.0],
                             "observed_skill_seconds": [np.nan, -2.0]})
        ext = pd.DataFrame({"horse_id": ["h"], "date": pd.to_datetime(["2024-03-01"]), "time_z": [np.nan], "overseas": [True]})
        cal = pd.DataFrame({"month": pd.to_datetime(["2024-01-01", "2024-06-01"]), "a": [-2.0, -2.0], "b": [0.5, 0.5], "pairs": [1000, 1000]})
        out = profile_with_external(runs, ext, cal)
        self.assertEqual(out["v3_ext_last3"].tolist(), [0.0, 1.0])  # 飛ばされた走の存在は件数で見える
        self.assertEqual(out["v3_ext_gap"].iloc[1], 0.0)  # 時計の無い走は強さの基準に入れない


class FormationShiftHookTest(unittest.TestCase):
    def test_gate_shift_is_off_by_default_and_moves_only_horses_with_history(self):
        from dataclasses import replace
        from raceverse.config import FormationConfig
        from raceverse.formation_sampler import sample_formation
        from raceverse_fixtures import make_ctx
        ctx = make_ctx(n=8, seed=3, cold_idx=(0,))
        frontness = np.zeros(6)
        base = sample_formation(ctx, np.random.default_rng(1), 200, FormationConfig(), frontness)
        ctx.formation_shift = np.full(ctx.n, 0.2)
        unchanged = sample_formation(ctx, np.random.default_rng(1), 200, FormationConfig(), frontness)  # 重み0 = 従来どおり
        shifted = sample_formation(ctx, np.random.default_rng(1), 200, replace(FormationConfig(), gate_shift_weight=1.0), frontness)
        np.testing.assert_allclose(base.q_adj, unchanged.q_adj)
        self.assertTrue((shifted.q_adj[:, 1:] >= base.q_adj[:, 1:]).all() and (shifted.q_adj[:, 1:] > base.q_adj[:, 1:]).any())
        np.testing.assert_allclose(shifted.q_adj[:, 0], base.q_adj[:, 0])  # 履歴なしの馬は事前分布のまま


class LiveAttachTest(unittest.TestCase):
    def _v3(self):
        rows = []
        for race, actual in (("old", 4), ("new", 0)):
            row = {"race_id": race, "horse_id": "h", "going_actual": actual}
            for g in (1, 2, 3, 4):
                row.update({f"v3_going_apt_s{g}": g * 1.0, f"v3_going_n_s{g}": 1.0, f"v3_going_se_s{g}": 0.5,
                            f"v3_apt_ev_s{g}": g * 10.0, f"v3_apt_ev_se_s{g}": 0.1, f"v3_p_decel_s{g}": 0.9, f"v3_exp_furlongs_s{g}": 0.1})
            rows.append(row)
        return pd.DataFrame(rows)

    def test_training_uses_actual_going_and_upcoming_uses_requested_scenario(self):
        from raceverse.v3.live import attach_v3_features
        v3 = self._v3()
        cols = ["v3_going_apt", "v3_apt_ev"]
        training, upcoming = pd.DataFrame({"race_id": ["old"], "horse_id": ["h"]}), pd.DataFrame({"race_id": ["new"], "horse_id": ["h"]})
        for scenario, expected in ((2, 2.0), (None, 1.0)):  # None = 公表済みの馬場。無効(0)なら良
            t, u, _ = attach_v3_features(training, upcoming, v3, scenario, cols)
            self.assertEqual(t["v3_going_apt"].iloc[0], 4.0)  # 学習行は実際の馬場(不良)
            self.assertEqual(u["v3_going_apt"].iloc[0], expected)
            self.assertEqual(u["v3_apt_ev"].iloc[0], expected * 10.0)  # ハロン戦の事前確率側もシナリオに連動

    def test_scenarios_are_independent_outputs(self):
        from raceverse.v3.live import select_scenario_columns
        v3 = self._v3()
        outs = [select_scenario_columns(v3, g)["v3_going_apt"].tolist() for g in (1, 4)]
        self.assertEqual(outs, [[1.0, 1.0], [4.0, 4.0]])
        self.assertEqual(v3["v3_going_apt_s1"].tolist(), [1.0, 1.0])  # 元の4シナリオ列は書き換えない


class HelperTest(unittest.TestCase):
    def test_decay_matrix_excludes_equal_and_future_days(self):
        w = decay_matrix(day_numbers(pd.Series(pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-31"]))), 30.0)
        self.assertEqual(w[0, 1], 0.0)
        self.assertEqual(w[0, 2], 0.0)
        self.assertAlmostEqual(w[2, 0], 0.5)


if __name__ == "__main__":
    unittest.main()
