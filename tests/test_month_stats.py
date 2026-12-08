import unittest

import numpy as np

import support  # noqa: F401
from s2gcs.month_stats import combine, rounded, scene_indices
from s2gcs.truncation_check import CENTER, candidate_scenes, compare, day_of_year


def bands(value):
    return {name: np.array([value[name]], dtype="float32") for name in ("green", "red", "nir", "swir1", "swir2")}


CLEAR = dict(green=6, red=5, nir=30, swir1=20, swir2=9)
BURNED = dict(green=6, red=8, nir=9, swir1=25, swir2=24)


class MonthStatsTests(unittest.TestCase):
    def test_indices_of_one_scene(self):
        values = scene_indices(**bands(CLEAR))
        self.assertAlmostEqual(float(values["NBR2_min"][0]), (0.20 - 0.09) / (0.20 + 0.09), places=5)
        self.assertAlmostEqual(float(values["AWEInsh_min"][0]), 4 * (0.06 - 0.20) - (0.25 * 0.30 + 2.75 * 0.09), places=5)
        self.assertAlmostEqual(float(values["BAI_max"][0]), 1 / ((0.1 - 0.05) ** 2 + (0.06 - 0.30) ** 2), places=2)

    def test_one_scene_is_its_own_value_and_several_take_min_or_max(self):
        one = combine(None, scene_indices(**bands(CLEAR)))
        two = combine(one, scene_indices(**bands(BURNED)))
        burned = scene_indices(**bands(BURNED))
        clear = scene_indices(**bands(CLEAR))
        self.assertEqual(float(one["NBR2_min"][0]), float(clear["NBR2_min"][0]))
        for name in ("NBR2_min", "AWEInsh_min"):
            self.assertEqual(float(two[name][0]), min(float(clear[name][0]), float(burned[name][0])))
        self.assertEqual(float(two["BAI_max"][0]), max(float(clear["BAI_max"][0]), float(burned["BAI_max"][0])))

    def test_pixels_that_do_not_count_keep_what_they_had(self):
        base = combine(None, scene_indices(**bands(CLEAR)))
        after = combine(base, scene_indices(**bands(BURNED)), ok=np.array([False]))
        self.assertEqual(float(after["NBR2_min"][0]), float(base["NBR2_min"][0]))
        self.assertEqual(float(after["BAI_max"][0]), float(base["BAI_max"][0]))

    def test_a_pixel_without_data_is_nan_and_never_wins(self):
        empty = scene_indices(**bands(dict(green=0, red=0, nir=0, swir1=0, swir2=0)))
        self.assertTrue(np.isnan(empty["NBR2_min"][0]))
        merged = combine(combine(None, empty), scene_indices(**bands(CLEAR)))
        self.assertFalse(np.isnan(merged["NBR2_min"][0]))

    def test_rounding_is_the_one_of_the_exported_int16(self):
        self.assertEqual(float(rounded("NBR2_min", [0.123456])[0]), np.float32(0.1235))
        self.assertEqual(float(rounded("AWEInsh_min", [-1.23456])[0]), np.float32(-1.235))
        self.assertEqual(float(rounded("BAI_max", [104.77])[0]), np.float32(104.8))
        self.assertEqual(float(rounded("BAI_max", [9999.0])[0]), np.float32(3276.7))     # tope del int16 con factor 10
        with self.assertRaises(ValueError):
            rounded("NBR_min", [1.0])


class TruncationCheckTests(unittest.TestCase):
    def test_floor_matches_and_round_does_not_when_values_have_decimals(self):
        expected = np.array([[6, 5, 30, 20, 9], [6, 5, 29, 20, 9]])
        observed = np.zeros((2, 9, 5))
        observed[:] = np.array([6.9, 5.2, 30.8, 20.5, 9.99])           # el truncado da 6 5 30 20 9
        observed[1, CENTER] = [6.9, 5.2, 29.4, 20.5, 9.99]
        floor = compare(expected, observed, "truncar (quantize)")
        self.assertEqual(floor["center_all"], 1.0)
        self.assertEqual(floor["max_abs_diff"], 0.0)
        rounded_ = compare(expected, observed, "redondear")
        self.assertEqual(rounded_["center_all"], 0.0)

    def test_a_neighbour_can_match_when_the_center_does_not(self):
        expected = np.array([[6, 5, 30, 20, 9]])
        observed = np.full((1, 9, 5), [1.0, 1.0, 1.0, 1.0, 1.0])
        observed[0, 0] = [6.1, 5.9, 30.0, 20.2, 9.7]
        result = compare(expected, observed)
        self.assertEqual(result["center_all"], 0.0)
        self.assertEqual(result["neighborhood_all"], 1.0)

    def test_candidate_scenes_by_day_of_year(self):
        scenes = [dict(day="2025-02-05"), dict(day="2025-02-06"), dict(day="2025-02-10")]
        self.assertEqual(day_of_year("2025-02-06"), 37)
        self.assertEqual([s["day"] for s in candidate_scenes(scenes, 37)], ["2025-02-05", "2025-02-06"])
        self.assertEqual([s["day"] for s in candidate_scenes(scenes, 37, tolerance=0)], ["2025-02-06"])


if __name__ == "__main__":
    unittest.main()
