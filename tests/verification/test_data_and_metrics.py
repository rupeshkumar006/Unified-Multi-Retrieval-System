import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evidenceguard import config  # noqa: E402
from evidenceguard.data.generate_perturbations import (  # noqa: E402
    extract_names, generate_pairs, perturb_date, perturb_name, perturb_negation, perturb_number,
)
from evidenceguard.metrics import (  # noqa: E402
    acceptance_coverage, binary_f1, cohen_kappa, false_acceptance_rate, macro_f1,
)


class TestPerturbations(unittest.TestCase):

    def setUp(self):
        self.rng = random.Random(0)

    def test_date_changes_day_or_month(self):
        s = "The examination will be conducted on 15 December in the main hall."
        out = perturb_date(s, self.rng)
        self.assertIsNotNone(out)
        self.assertNotEqual(out, s)
        self.assertNotIn("15 December", out)

    def test_numeric_date(self):
        out = perturb_date("Submit the form before 12/03/2026 at the office.", self.rng)
        self.assertNotIn("12/03/2026", out)

    def test_number_skips_dates(self):
        s = "On 15 December 2026, a total of 240 students wrote the exam."
        out = perturb_number(s, self.rng)
        self.assertIn("15 December 2026", out)
        self.assertNotIn(" 240 ", out)

    def test_negation_both_directions(self):
        self.assertEqual(perturb_negation("The lab is open on Sunday.", self.rng), "The lab is not open on Sunday.")
        self.assertEqual(perturb_negation("The lab is not open on Sunday.", self.rng), "The lab is open on Sunday.")

    def test_name_swap(self):
        s = "The seminar was led by Ravi Kumar in the auditorium."
        self.assertIn("Ravi Kumar", extract_names(s))
        out = perturb_name(s, self.rng, ["Ravi Kumar", "Meena Raj"])
        self.assertEqual(out, "The seminar was led by Meena Raj in the auditorium.")

    def test_generate_pairs_has_all_labels(self):
        docs = {
            "circular": ["The end-semester examination will be held on 15 December 2026 in Hall 2. "
                         "The examination is compulsory for all 240 final-year students."],
            "notice": ["The library will remain closed on Sunday for maintenance work by the staff. "
                       "Books borrowed by students must be returned within 14 days of issue."],
        }
        pairs = generate_pairs(docs, seed=1)
        labels = {p["label"] for p in pairs}
        self.assertEqual(labels, {config.SUPPORTED, config.CONTRADICTED, config.NEI})
        for p in pairs:
            if p["label"] == config.CONTRADICTED:
                self.assertNotEqual(p["claim"], p["evidence"])


class TestMetrics(unittest.TestCase):

    def test_false_acceptance_and_coverage(self):
        is_sup = [True, True, False, False, False, False]
        accepted = [True, False, True, False, False, False]
        self.assertAlmostEqual(false_acceptance_rate(is_sup, accepted), 0.25)
        self.assertAlmostEqual(acceptance_coverage(is_sup, accepted), 0.5)

    def test_macro_f1_perfect_and_binary(self):
        self.assertEqual(macro_f1([0, 1, 2], [0, 1, 2], 3), 1.0)
        self.assertAlmostEqual(binary_f1([True, False], [True, True]), 2 / 3)

    def test_cohen_kappa(self):
        self.assertEqual(cohen_kappa(["S", "C", "N"], ["S", "C", "N"]), 1.0)
        a = ["S", "S", "C", "C"]
        b = ["S", "C", "S", "C"]
        self.assertAlmostEqual(cohen_kappa(a, b), 0.0)


if __name__ == "__main__":
    unittest.main()
