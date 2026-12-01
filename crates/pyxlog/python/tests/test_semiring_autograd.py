import math
import unittest

from pyxlog.autograd import (
    SemiringAnnealingSchedule,
    SemiringCircuitLayer,
    parse_semiring_spec,
)


class SemiringAutogradUnitTests(unittest.TestCase):
    def test_parse_semiring_spec_canonicalizes_aliases_and_validates_beta(self) -> None:
        self.assertEqual(parse_semiring_spec("log_prob"), ("log_prob", 1.0))
        self.assertEqual(parse_semiring_spec("MPE"), ("tropical_max_plus", 1.0))
        self.assertEqual(parse_semiring_spec("viterbi"), ("tropical_max_plus", 1.0))
        self.assertEqual(parse_semiring_spec("min_plus"), ("tropical_min_plus", 1.0))
        self.assertEqual(parse_semiring_spec("smooth_max", 4.5), ("smooth_max", 4.5))
        self.assertEqual(parse_semiring_spec("smooth_min", 2.25), ("smooth_min", 2.25))

        with self.assertRaises(ValueError):
            parse_semiring_spec("unknown_semiring")
        for bad_beta in (0.0, -2.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                parse_semiring_spec("smooth_max", bad_beta)

    def test_annealing_schedule_exponential_and_linear(self) -> None:
        exp_sched = SemiringAnnealingSchedule(
            beta_start=1.0, beta_end=16.0, total_steps=4, mode="exponential"
        )
        self.assertAlmostEqual(exp_sched.beta_at(0), 1.0)
        self.assertAlmostEqual(exp_sched.beta_at(1), 2.0)
        self.assertAlmostEqual(exp_sched.beta_at(2), 4.0)
        self.assertAlmostEqual(exp_sched.beta_at(4), 16.0)
        self.assertAlmostEqual(exp_sched.beta_at(10), 16.0)

        lin_sched = SemiringAnnealingSchedule(
            beta_start=1.0, beta_end=5.0, total_steps=4, mode="linear"
        )
        self.assertAlmostEqual(lin_sched.beta_at(2), 3.0)
        self.assertAlmostEqual(lin_sched.beta_at(4), 5.0)

        layer = SemiringCircuitLayer(None, semiring="smooth_max", beta=1.0, schedule=exp_sched)
        self.assertTrue(math.isclose(layer.step_annealing(2), 4.0))
        self.assertTrue(math.isclose(layer.beta, 4.0))


if __name__ == "__main__":
    unittest.main()
