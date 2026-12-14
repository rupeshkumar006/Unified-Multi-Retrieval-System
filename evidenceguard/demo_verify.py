"""Demo for the 1st review: verify an answer claim by claim, with risk control,
and compare with the Phase I rule-based validator.

    answer -> claims -> top-3 evidence sentences -> EvidenceGuard -> risk threshold

Usage:
    python evidenceguard/demo_verify.py                     # built-in exam example
    python evidenceguard/demo_verify.py --alpha 0.01
    python evidenceguard/demo_verify.py --evidence-file circular.txt --answer "The exam is on 20 December."

Before our model is trained, the demo uses the ready-made NLI model as a
stand-in and a fixed 0.5 threshold (no guarantee). After train.py,
calibrate.py and conformal.py it uses EvidenceGuard and the conformal threshold.
"""

import argparse
import importlib.util
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evidenceguard import config  # noqa: E402
from src.verification.claim_splitter import split_claims  # noqa: E402
from src.verification.evidence_guard import EvidenceGuard  # noqa: E402
from src.verification.evidence_selector import EvidenceSelector, LexicalEmbedder  # noqa: E402
from src.verification.risk_controller import RISK_CONFIG_FILE, RiskController  # noqa: E402
from src.verification.verification_result import (  # noqa: E402
    FLAGGED, LABELS, VERIFIED, AnswerVerdict, ClaimResult, overall_status,
)

EXAMPLE_EVIDENCE = (
    "Circular No. 42. The end-semester examination will be held on 15 December 2026. "
    "The examination starts at 10 AM in Hall 2. Students must carry their ID cards. "
    "Results will be published in January."
)
EXAMPLE_QUESTION = "When and where is the end-semester exam?"
# The Phase I validator accepts this answer (the "5" is found inside "15"),
# while EvidenceGuard flags the wrong date. Add a sentence such as
# "Calculators are allowed in the exam hall." to see a NOT ENOUGH EVIDENCE claim.
EXAMPLE_ANSWER = (
    "The end-semester examination will be held on 5 December 2026. "
    "It starts at 10 AM in Hall 2."
)

ICONS = {VERIFIED: "✅ VERIFIED  ", FLAGGED: "❌ FLAGGED   "}


def phase1_check(answer: str, evidence: str, question: str) -> str:
    path = config.REPO_ROOT / "src" / "llm" / "response_validator.py"
    try:
        spec = importlib.util.spec_from_file_location("phase1_response_validator", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        import logging
        logging.getLogger("offline_rag").setLevel(logging.ERROR)
        ok, diag = module.ResponseValidator.validate_detailed(answer, evidence, question)
        return "PASS (whole answer accepted)" if ok else f"FAIL ({diag.get('validation_reason')})"
    except Exception as exc:  # keep the demo running even if Phase I imports fail
        return f"not available ({exc})"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--evidence", default=None, help="Evidence text.")
    p.add_argument("--evidence-file", type=Path, default=None)
    p.add_argument("--answer", default=None)
    p.add_argument("--question", default=None)
    p.add_argument("--model", default=None, help="Model folder or Hugging Face id.")
    p.add_argument("--alpha", type=float, default=config.DEFAULT_ALPHA)
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--lexical", action="store_true",
                   help="Select evidence by word overlap instead of the Phase I embedding model.")
    args = p.parse_args()

    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")

    evidence_text = (args.evidence_file.read_text(encoding="utf-8") if args.evidence_file
                     else args.evidence or EXAMPLE_EVIDENCE)
    answer = args.answer or EXAMPLE_ANSWER
    question = args.question or (EXAMPLE_QUESTION if not args.answer else "")

    model = args.model
    if model is None:
        model = str(config.MODEL_OUTPUT_DIR) if (config.MODEL_OUTPUT_DIR / "config.json").exists() \
            else config.BASELINE_NLI_MODEL
    guard = EvidenceGuard(model, max_length=config.MAX_LENGTH)

    risk_file = Path(model) / RISK_CONFIG_FILE
    if risk_file.exists():
        risk = RiskController.from_file(risk_file, alpha=args.alpha)
        risk_note = f"conformal threshold for alpha={args.alpha:g}"
    else:
        risk = RiskController.fixed(0.5, alpha=args.alpha)
        risk_note = "fixed 0.5 threshold (NO guarantee: run conformal.py first)"

    if args.lexical:
        selector = EvidenceSelector(LexicalEmbedder(), top_k=args.top_k)
    else:
        try:
            from src.embedding.embedding_engine import EmbeddingEngine
            selector = EvidenceSelector(EmbeddingEngine(), top_k=args.top_k)
        except Exception as exc:
            print(f"(Phase I embedding model not available: {exc}. Using word overlap.)")
            selector = EvidenceSelector(LexicalEmbedder(), top_k=args.top_k)

    start = time.perf_counter()
    claims = split_claims(answer)
    evidence_per_claim = selector.select(claims, [evidence_text])
    evidence_texts = [EvidenceSelector.join(ev) or evidence_text for ev in evidence_per_claim]
    probs = guard.predict_proba(evidence_texts, claims)
    results = []
    for claim, ev, row in zip(claims, evidence_per_claim, probs):
        result = ClaimResult(claim=claim, label=LABELS[int(row.argmax())],
                             probabilities={lab: float(v) for lab, v in zip(LABELS, row)}, evidence=ev)
        results.append(risk.apply(result))
    verdict = AnswerVerdict(results, alpha=args.alpha, overall=overall_status(results),
                            latency_ms=(time.perf_counter() - start) * 1000)

    line = "=" * 78
    print(line)
    print(f"Model     : {model}")
    print(f"Decision  : {risk_note}, lambda = {risk.threshold:.3f}")
    print(line)
    print(f"Question  : {question or '-'}")
    print(f"Answer    : {answer}")
    print(line)
    for i, r in enumerate(verdict.claims, 1):
        pr = r.probabilities
        print(f"C{i} {ICONS.get(r.status, '⚠️ UNVERIFIED')} {r.claim}")
        print(f"     label={r.label}  p(sup)={pr['SUPPORTED']:.3f}  p(contra)={pr['CONTRADICTED']:.3f}"
              f"  p(nei)={pr['NOT_ENOUGH_EVIDENCE']:.3f}")
        if r.evidence:
            print(f"     evidence: {EvidenceSelector.join(r.evidence)}")
    print(line)
    s = verdict.summary()
    print(f"EvidenceGuard overall : {s['overall']}  ({s['verified']} verified, {s['flagged']} flagged, "
          f"{s['unverified']} unverified)  {s['latency_ms']} ms")
    print(f"Phase I validator     : {phase1_check(answer, evidence_text, question)}")
    print(line)


if __name__ == "__main__":
    main()
