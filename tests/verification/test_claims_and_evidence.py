import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.verification.claim_splitter import split_claims, split_sentences  # noqa: E402
from src.verification.evidence_selector import EvidenceSelector, LexicalEmbedder  # noqa: E402
from src.verification.verification_result import (  # noqa: E402
    CONTRADICTED, FLAGGED, NEI, SUPPORTED, UNVERIFIED, VERIFIED, ClaimResult, overall_status,
)


class TestClaimSplitter(unittest.TestCase):

    def test_splits_sentences_after_month_abbreviation(self):
        claims = split_claims("The exam is on 15 Dec. It starts at 10 AM. It is in Hall 2.")
        self.assertEqual(claims, ["The exam is on 15 Dec.", "It starts at 10 AM.", "It is in Hall 2."])

    def test_keeps_title_abbreviations_together(self):
        self.assertEqual(split_sentences("Dr. Rao will invigilate the exam. Bring ID."),
                         ["Dr. Rao will invigilate the exam.", "Bring ID."])

    def test_removes_markdown_bullets_and_citations(self):
        answer = "**Key points:**\n- The exam is on 15 December [1].\n- Results come out in January (Source: circular.pdf)."
        self.assertEqual(split_claims(answer),
                         ["The exam is on 15 December.", "Results come out in January."])

    def test_drops_decline_phrases_and_questions(self):
        answer = "The documents do not contain the venue. Is it in Hall 2? The exam is at 10 AM."
        self.assertEqual(split_claims(answer), ["The exam is at 10 AM."])

    def test_splits_on_semicolon(self):
        self.assertEqual(split_claims("The exam starts at 10 AM; it ends at 1 PM."),
                         ["The exam starts at 10 AM.", "It ends at 1 PM."])

    def test_empty(self):
        self.assertEqual(split_claims(""), [])


class TestEvidenceSelector(unittest.TestCase):

    def setUp(self):
        self.selector = EvidenceSelector(LexicalEmbedder(), top_k=2)
        self.chunks = [
            {"chunk_text": "The library opens at 8 AM. The exam is on 15 December in Hall 2.",
             "source_file": "circular.pdf", "page": 1},
            "Results will be published in January. Bring your ID card to the exam hall.",
        ]

    def test_selects_most_related_sentence(self):
        (evidence,) = self.selector.select(["The exam is on 20 December."], self.chunks)
        self.assertEqual(len(evidence), 2)
        self.assertIn("The exam is on 15 December in Hall 2.", [e.text for e in evidence])

    def test_keeps_source_metadata(self):
        (evidence,) = self.selector.select(["The exam is in Hall 2."], self.chunks)
        top = max(evidence, key=lambda e: e.score)
        self.assertEqual(top.metadata.get("source_file"), "circular.pdf")

    def test_no_chunks(self):
        self.assertEqual(self.selector.select(["Any claim here."], []), [[]])


class TestOverallStatus(unittest.TestCase):

    def _claim(self, status):
        r = ClaimResult("x y z", SUPPORTED, {SUPPORTED: 1.0, CONTRADICTED: 0.0, NEI: 0.0})
        r.status = status
        return r

    def test_rules(self):
        self.assertEqual(overall_status([]), "NO_CLAIMS")
        self.assertEqual(overall_status([self._claim(VERIFIED)] * 2), VERIFIED)
        self.assertEqual(overall_status([self._claim(VERIFIED), self._claim(UNVERIFIED)]), "PARTIALLY_VERIFIED")
        self.assertEqual(overall_status([self._claim(VERIFIED), self._claim(FLAGGED)]), FLAGGED)
        self.assertEqual(overall_status([self._claim(UNVERIFIED)]), UNVERIFIED)


if __name__ == "__main__":
    unittest.main()
