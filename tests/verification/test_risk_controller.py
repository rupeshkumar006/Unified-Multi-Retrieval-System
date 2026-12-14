import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.verification.risk_controller import (  # noqa: E402
    RiskController, compute_thresholds, conformal_threshold, min_calibration_negatives,
)
from src.verification.verification_result import (  # noqa: E402
    CONTRADICTED, FLAGGED, NEI, SUPPORTED, UNVERIFIED, VERIFIED, ClaimResult,
)


class TestConformalThreshold(unittest.TestCase):

    def test_threshold_is_order_statistic_of_negatives(self):
        # 19 negatives with scores 0.01..0.19; alpha=0.1 -> k = ceil(20*0.9) = 18
        neg = np.round(np.arange(1, 20) / 100, 2)
        scores = np.concatenate([neg, [0.9, 0.95]])
        labels = np.array([False] * 19 + [True, True])
        self.assertAlmostEqual(conformal_threshold(scores, labels, 0.10), 0.18)

    def test_too_few_negatives_rejects_everything(self):
        scores = np.array([0.1, 0.2, 0.9])
        labels = np.array([False, False, True])
        self.assertEqual(conformal_threshold(scores, labels, 0.01), 1.0)
        self.assertEqual(min_calibration_negatives(0.01), 99)

    def test_no_negatives_raises(self):
        with self.assertRaises(ValueError):
            conformal_threshold([0.9, 0.8], [True, True], 0.05)

    def test_invalid_alpha_raises(self):
        with self.assertRaises(ValueError):
            conformal_threshold([0.1], [False], 0.0)

    def test_guarantee_holds_on_average(self):
        """Simulate many calibration/test draws: average false acceptance <= alpha."""
        rng = np.random.default_rng(0)
        alpha = 0.05
        fars = []
        for _ in range(300):
            neg_cal = rng.beta(2, 5, size=400)       # scores of NOT-supported claims
            pos_cal = rng.beta(5, 2, size=400)
            scores = np.concatenate([neg_cal, pos_cal])
            labels = np.array([False] * 400 + [True] * 400)
            lam = conformal_threshold(scores, labels, alpha)
            neg_test = rng.beta(2, 5, size=2000)
            fars.append(float((neg_test > lam).mean()))
        self.assertLessEqual(np.mean(fars), alpha + 0.005)
        self.assertGreater(np.mean(fars), alpha - 0.02)   # not needlessly strict

    def test_smaller_alpha_gives_higher_threshold(self):
        rng = np.random.default_rng(1)
        scores = rng.random(1000)
        labels = rng.random(1000) > 0.5
        t = compute_thresholds(scores, labels, [0.01, 0.05, 0.10])
        self.assertGreaterEqual(t["0.01"], t["0.05"])
        self.assertGreaterEqual(t["0.05"], t["0.1"])


class TestRiskController(unittest.TestCase):

    def setUp(self):
        self.rc = RiskController({"0.01": 0.95, "0.05": 0.80, "0.1": 0.60}, alpha=0.05)

    def test_decisions(self):
        self.assertEqual(self.rc.decide({SUPPORTED: 0.90, CONTRADICTED: 0.05, NEI: 0.05}), VERIFIED)
        self.assertEqual(self.rc.decide({SUPPORTED: 0.70, CONTRADICTED: 0.05, NEI: 0.25}), UNVERIFIED)
        self.assertEqual(self.rc.decide({SUPPORTED: 0.10, CONTRADICTED: 0.85, NEI: 0.05}), FLAGGED)

    def test_threshold_is_strict(self):
        self.assertFalse(self.rc.accept(0.80))
        self.assertTrue(self.rc.accept(0.8001))

    def test_alpha_switch_changes_decision(self):
        probs = {SUPPORTED: 0.70, CONTRADICTED: 0.10, NEI: 0.20}
        self.assertEqual(self.rc.decide(probs), UNVERIFIED)
        self.rc.set_alpha(0.10)
        self.assertEqual(self.rc.decide(probs), VERIFIED)

    def test_unknown_alpha_raises(self):
        with self.assertRaises(ValueError):
            self.rc.set_alpha(0.2)

    def test_apply_sets_status_and_threshold(self):
        r = ClaimResult("Exam is on 15 Dec.", SUPPORTED, {SUPPORTED: 0.9, CONTRADICTED: 0.05, NEI: 0.05})
        self.rc.apply(r)
        self.assertEqual(r.status, VERIFIED)
        self.assertEqual(r.threshold, 0.80)

    def test_round_trip_file(self):
        import tempfile
        from src.verification.risk_controller import save_risk_config
        with tempfile.TemporaryDirectory() as d:
            save_risk_config(Path(d), {"0.05": 0.7})
            rc = RiskController.from_file(d, alpha=0.05)
            self.assertEqual(rc.threshold, 0.7)


if __name__ == "__main__":
    unittest.main()
