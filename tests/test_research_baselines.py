"""Regression tests for abstract examples, not model validation."""
import math
import unittest
from examples.research_baselines import (
    apply_direction, cosine, demo, evaluation_report, geometry_report,
)


class GeometryTests(unittest.TestCase):
    def test_identity(self):
        self.assertAlmostEqual(cosine((1, 2), (1, 2)), 1)

    def test_opposite(self):
        self.assertAlmostEqual(cosine((1, 0), (-1, 0)), -1)

    def test_orthogonal(self):
        self.assertEqual(cosine((1, 0), (0, 1)), 0)

    def test_row_and_flat_diverge(self):
        report = geometry_report(((1, 0), (0, 1)), ((3, 0), (0, 1)))
        self.assertAlmostEqual(report["mean_row_cosine"], 1)
        self.assertLess(report["flat_cosine"], 1)

    def test_invalid_geometry(self):
        for a, b in [((0, 0), (1, 0)), ((1,), (1, 2)), ((math.nan,), (1,))]:
            with self.assertRaises(ValueError):
                cosine(a, b)
        with self.assertRaises(ValueError):
            geometry_report(((1,), (1, 2)), ((1,), (1, 2)))


class DirectionTests(unittest.TestCase):
    def test_zero_control(self):
        self.assertEqual(apply_direction((1, 2), (5, -8), 0), (1, 2))

    def test_signed_control(self):
        self.assertEqual(apply_direction((1, 2), (2, 4), -.5), (0, 0))

    def test_input_unchanged(self):
        base = [1, 2]
        apply_direction(base, (2, 4), 1)
        self.assertEqual(base, [1, 2])

    def test_invalid_control(self):
        for d, a in [((1,), 1), ((1, 2), math.inf), ((1, math.nan), 0)]:
            with self.assertRaises(ValueError):
                apply_direction((1, 2), d, a)


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.base = dict(duration_s=4, clarity=.7, continuity=.8, noise=.1)

    def test_identity(self):
        self.assertTrue(all(x == 0 for x in evaluation_report(self.base, self.base).values()))

    def test_separate_indicators(self):
        changed = dict(self.base, duration_s=5, clarity=.9, continuity=.7)
        report = evaluation_report(self.base, changed)
        self.assertAlmostEqual(report["duration_relative_error"], .25)
        self.assertGreater(report["clarity_change"], 0)
        self.assertLess(report["continuity_change"], 0)

    def test_invalid_measurement(self):
        for changed in [dict(self.base, duration_s=0), dict(self.base, noise=1.1), {}]:
            with self.assertRaises(ValueError):
                evaluation_report(self.base, changed)

    def test_demo_coverage(self):
        self.assertEqual(set(demo()["results"]), {"v71", "v14", "v4c"})


if __name__ == "__main__":
    unittest.main()
