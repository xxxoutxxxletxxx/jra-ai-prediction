import unittest

import numpy as np

from raceverse.performance import MULTI_ABILITY_NAMES, PACELESS_FALLBACK, PERF_FEATURES, PERF_LEVELS, perf_features
from tests.raceverse_fixtures import make_ctx


def _with_extras(n: int = 12, seed: int = 1):
    ctx = make_ctx(n=n, seed=seed)
    rng = np.random.default_rng(seed)
    ctx.ability_extra = rng.random((n, len(MULTI_ABILITY_NAMES)))
    ctx.ability_extra_names = MULTI_ABILITY_NAMES
    return ctx


class MultiAbilityFeatureTest(unittest.TestCase):
    def test_multi_levels_extend_existing_levels(self):
        self.assertEqual(PERF_LEVELS["formation_multi"][:3], ["ability_c", "q_c", "slot_c"])
        self.assertIn("ability_pace_x_pace", PERF_LEVELS["pace_multi"])
        self.assertNotIn("ability_pace_x_pace", PERF_LEVELS["formation_multi"])
        self.assertEqual(PACELESS_FALLBACK["pace_multi"], "formation_multi")

    def test_extra_abilities_are_centered_and_pace_interaction_uses_the_draw_pace(self):
        ctx = _with_extras()
        rng = np.random.default_rng(0)
        q, slot, pace = rng.random((20, 12)), np.zeros((20, 12)), rng.normal(0, 0.6, 20)
        f = perf_features(ctx, q, slot, pace)
        for name in MULTI_ABILITY_NAMES:
            col = f[:, :, PERF_FEATURES.index(f"ability_{name}_c")]
            np.testing.assert_allclose(col.mean(axis=1), 0.0, atol=1e-12)
        pace_c = f[:, :, PERF_FEATURES.index("ability_pace_c")]
        np.testing.assert_allclose(f[:, :, PERF_FEATURES.index("ability_pace_x_pace")], pace_c * pace[:, None])

    def test_missing_extra_values_are_neutral_and_absent_extras_leave_columns_zero(self):
        ctx = _with_extras()
        ctx.ability_extra[3, :] = np.nan
        rng = np.random.default_rng(1)
        q, slot, pace = rng.random((5, 12)), np.zeros((5, 12)), rng.normal(0, 0.6, 5)
        self.assertTrue(np.isfinite(perf_features(ctx, q, slot, pace)).all())
        plain = make_ctx(n=12, seed=1)
        f = perf_features(plain, q, slot, pace)
        for name in MULTI_ABILITY_NAMES:
            self.assertTrue((f[:, :, PERF_FEATURES.index(f"ability_{name}_c")] == 0).all())


if __name__ == "__main__":
    unittest.main()
