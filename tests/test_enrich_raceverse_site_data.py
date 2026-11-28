import unittest

from scripts.enrich_raceverse_site_data import race_labels


class EnrichRaceverseSiteDataTest(unittest.TestCase):
    def test_derives_named_race_age_and_win_class(self):
        self.assertEqual(
            race_labels("", ("010", "000", "000", "000", "000"), "13"),
            ("2勝クラス", "3歳以上"),
        )

    def test_grade_takes_precedence_and_unknown_age_is_not_guessed(self):
        self.assertEqual(
            race_labels("C", ("010", "000", "000", "000", "000"), "99"),
            ("G3", None),
        )

    def test_unknown_first_condition_code_is_not_overridden_by_later_code(self):
        self.assertEqual(
            race_labels("", ("099", "010", "000", "000", "000"), "13"),
            (None, "3歳以上"),
        )


if __name__ == "__main__":
    unittest.main()
