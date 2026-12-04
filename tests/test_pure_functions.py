"""Unit tests for the four pure functions the contribution rests on.

`src/policy/schedules.py` *is* the contribution: the three arms differ in
nothing else, so a silent error in `pass_fraction` would make every arm the same
experiment and produce a clean null for entirely the wrong reason. The 800-run
array cannot be re-run to check it. These tests are the standing check instead.

Stdlib `unittest`, deliberately: pytest is not in `requirements.txt` and the
pins there are load-bearing (docs/04). Run with

    python -m unittest discover -s tests -v

Properties asserted here, not just return values -- the arms' comparability is a
property (`fixed` and `curriculum` must finish at the same floor), and a test
that only pinned numbers would pass while that property broke.
"""
from __future__ import annotations

import math
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src.policy.schedules import (  # noqa: E402
    ARMS,
    SHAPES,
    floor_at,
    floor_for_pass_fraction,
    pass_fraction,
)
from src.reward.compose import weighted_geometric_mean  # noqa: E402

# A real mapping, copied from configs/cores.yaml (CHEMBL101801). Note it
# DECREASES in p: a higher pass fraction is a lower Tanimoto floor, so
# "tightening" means p falling and the floor rising.
MAPPING = {"0.10": 0.5479, "0.25": 0.5256, "0.50": 0.5000,
           "0.75": 0.4767, "0.90": 0.4598}
GRID = [i / 20 for i in range(21)]


class TestPassFraction(unittest.TestCase):

    def test_fixed_ignores_progress_and_shape(self):
        """`fixed` is the matched control: p_end at every t, in every shape."""
        for shape in SHAPES:
            for t in GRID:
                self.assertEqual(
                    pass_fraction("fixed", t, 0.5, 0.25, shape), 0.25,
                    f"fixed moved at t={t} shape={shape}")

    def test_curriculum_traverses_start_to_end(self):
        self.assertAlmostEqual(pass_fraction("curriculum", 0.0, 0.5, 0.25), 0.50)
        self.assertAlmostEqual(pass_fraction("curriculum", 1.0, 0.5, 0.25), 0.25)

    def test_loosening_traverses_end_to_start(self):
        self.assertAlmostEqual(pass_fraction("loosening", 0.0, 0.5, 0.25), 0.25)
        self.assertAlmostEqual(pass_fraction("loosening", 1.0, 0.5, 0.25), 0.50)

    def test_fixed_and_curriculum_share_their_destination(self):
        """The claim is about paths, not destinations (docs/00 section 7).

        If this fails the two arms are no longer comparable and the headline
        contrast is measuring floor height instead of the schedule.
        """
        for shape in SHAPES:
            self.assertAlmostEqual(
                pass_fraction("curriculum", 1.0, 0.5, 0.25, shape),
                pass_fraction("fixed", 1.0, 0.5, 0.25, shape),
                msg=f"arms end apart in shape={shape}")

    def test_loosening_is_the_exact_mirror_of_curriculum(self):
        """Without this, a curriculum win shows only that MOVING helps."""
        for shape in ("linear", "cosine"):
            for t in GRID:
                cur = pass_fraction("curriculum", t, 0.5, 0.25, shape)
                loose = pass_fraction("loosening", 1.0 - t, 0.5, 0.25, shape)
                self.assertAlmostEqual(
                    cur, loose, places=12,
                    msg=f"not mirrored at t={t} shape={shape}")

    def test_curriculum_is_monotone(self):
        for shape in ("linear", "cosine"):
            seq = [pass_fraction("curriculum", t, 0.5, 0.25, shape) for t in GRID]
            for a, b in zip(seq, seq[1:]):
                self.assertLessEqual(b, a + 1e-12, f"non-monotone in {shape}")

    def test_progress_is_clipped_not_extrapolated(self):
        self.assertAlmostEqual(pass_fraction("curriculum", -5.0, 0.5, 0.25), 0.50)
        self.assertAlmostEqual(pass_fraction("curriculum", 7.0, 0.5, 0.25), 0.25)

    def test_cosine_matches_its_closed_form(self):
        for t in GRID:
            w = 0.5 * (1.0 - math.cos(math.pi * t))
            self.assertAlmostEqual(
                pass_fraction("curriculum", t, 0.5, 0.25, "cosine"),
                0.5 + (0.25 - 0.5) * w, places=12)

    def test_step_switches_at_the_midpoint_inclusive(self):
        self.assertAlmostEqual(pass_fraction("curriculum", 0.49, 0.5, 0.25, "step"), 0.50)
        self.assertAlmostEqual(pass_fraction("curriculum", 0.50, 0.5, 0.25, "step"), 0.25)

    def test_unknown_arm_and_shape_raise(self):
        with self.assertRaises(ValueError):
            pass_fraction("tightening", 0.5, 0.5, 0.25)
        with self.assertRaises(ValueError):
            pass_fraction("curriculum", 0.5, 0.5, 0.25, "sigmoid")
        self.assertEqual(set(ARMS), {"fixed", "curriculum", "loosening"})


class TestFloorForPassFraction(unittest.TestCase):

    def test_tabulated_points_return_their_measured_value(self):
        for k, v in MAPPING.items():
            self.assertAlmostEqual(floor_for_pass_fraction(MAPPING, float(k)), v)

    def test_interpolates_linearly_between_points(self):
        mid = floor_for_pass_fraction(MAPPING, 0.375)
        self.assertAlmostEqual(mid, (0.5256 + 0.5000) / 2, places=6)

    def test_clamps_rather_than_extrapolating(self):
        """The probe never measured outside the table; an extrapolated floor
        would be a fabricated number (the module docstring says so)."""
        self.assertAlmostEqual(floor_for_pass_fraction(MAPPING, 0.0), MAPPING["0.10"])
        self.assertAlmostEqual(floor_for_pass_fraction(MAPPING, 1.0), MAPPING["0.90"])

    def test_decreasing_in_p(self):
        seq = [floor_for_pass_fraction(MAPPING, p) for p in GRID]
        for a, b in zip(seq, seq[1:]):
            self.assertLessEqual(b, a + 1e-12)

    def test_empty_mapping_raises(self):
        with self.assertRaises(ValueError):
            floor_for_pass_fraction({}, 0.25)

    def test_keys_must_be_two_decimal_strings(self):
        """Documents a real fragility rather than asserting it is fine.

        The lookup is `mapping[f"{x:.2f}"]`, so a table written `0.5:` instead
        of `"0.50":` raises KeyError -- it does not silently mis-interpolate.
        Loud is the right failure here; this test pins it so a future refactor
        cannot quietly make it silent.
        """
        with self.assertRaises(KeyError):
            floor_for_pass_fraction({"0.5": 0.5, "0.9": 0.46}, 0.5)


class TestFloorAt(unittest.TestCase):

    def test_the_three_arms_move_as_the_design_requires(self):
        """Curriculum tightens, loosening slackens, fixed is flat -- and
        curriculum lands exactly on the floor fixed held all run."""
        cur = [floor_at("curriculum", t, MAPPING, 0.5, 0.25)[1] for t in GRID]
        fix = [floor_at("fixed", t, MAPPING, 0.5, 0.25)[1] for t in GRID]
        loose = [floor_at("loosening", t, MAPPING, 0.5, 0.25)[1] for t in GRID]

        self.assertGreater(cur[-1], cur[0], "curriculum did not tighten")
        self.assertLess(loose[-1], loose[0], "loosening did not slacken")
        self.assertEqual(len(set(round(f, 12) for f in fix)), 1, "fixed moved")
        self.assertAlmostEqual(cur[-1], fix[-1], places=12,
                               msg="curriculum did not land on fixed's floor")
        self.assertAlmostEqual(cur[0], loose[-1], places=12)


class TestWeightedGeometricMean(unittest.TestCase):

    W = {"activity": 3.25, "qed": 1.0, "sa": 2.0}

    def parts(self, a, q, s):
        return {"activity": [a], "qed": [q], "sa": [s]}

    def test_a_single_zero_collapses_the_score(self):
        """The reason the mean is geometric: one unacceptable property must not
        be masked by two excellent ones (docs/00 section 5)."""
        for bad in ("activity", "qed", "sa"):
            p = self.parts(0.9, 0.9, 0.9)
            p[bad] = [0.0]
            self.assertEqual(weighted_geometric_mean(p, self.W)[0], 0.0,
                             f"a zero in {bad} did not collapse the score")

    def test_matches_the_closed_form(self):
        a, q, s = 0.8, 0.5, 0.3
        w = self.W
        expect = math.exp(
            (w["activity"] * math.log(a) + w["qed"] * math.log(q)
             + w["sa"] * math.log(s)) / sum(w.values()))
        self.assertAlmostEqual(
            weighted_geometric_mean(self.parts(a, q, s), w)[0], expect, places=12)

    def test_all_equal_components_return_that_value(self):
        self.assertAlmostEqual(
            weighted_geometric_mean(self.parts(0.7, 0.7, 0.7), self.W)[0], 0.7)

    def test_weights_are_scale_invariant(self):
        base = weighted_geometric_mean(self.parts(0.8, 0.5, 0.3), self.W)[0]
        scaled = {k: v * 7.0 for k, v in self.W.items()}
        self.assertAlmostEqual(
            weighted_geometric_mean(self.parts(0.8, 0.5, 0.3), scaled)[0],
            base, places=12)

    def test_strictly_below_the_arithmetic_mean_when_unequal(self):
        got = weighted_geometric_mean(self.parts(0.9, 0.9, 0.1), self.W)[0]
        w = self.W
        arith = ((w["activity"] * 0.9 + w["qed"] * 0.9 + w["sa"] * 0.1)
                 / sum(w.values()))
        self.assertLess(got, arith)

    def test_out_of_range_inputs_are_clipped(self):
        self.assertAlmostEqual(
            weighted_geometric_mean(self.parts(1.4, 1.0, 1.0), self.W)[0], 1.0)
        self.assertEqual(
            weighted_geometric_mean(self.parts(-0.2, 0.9, 0.9), self.W)[0], 0.0)

    def test_zero_weight_components_are_excluded(self):
        w = dict(self.W, sa=0.0)
        p = self.parts(0.8, 0.5, 0.0)
        self.assertGreater(weighted_geometric_mean(p, w)[0], 0.0,
                           "a zero-weight component still collapsed the score")

    def test_vectorized_over_a_batch(self):
        p = {"activity": [0.8, 0.0, 0.6], "qed": [0.5, 0.9, 0.6],
             "sa": [0.3, 0.9, 0.6]}
        out = weighted_geometric_mean(p, self.W)
        self.assertEqual(len(out), 3)
        self.assertEqual(out[1], 0.0)
        self.assertAlmostEqual(out[2], 0.6, places=12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
