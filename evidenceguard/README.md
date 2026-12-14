# EvidenceGuard (Phase II)

**Development of a Lightweight Evidence Verification Model for Hallucination
Detection in Offline Retrieval-Augmented Generation Systems**

EvidenceGuard is our fine-tuned verifier. It reads an evidence text and a claim
and predicts **Supported / Contradicted / Not enough evidence**.
**Risk-controlled answering** then picks a threshold λ on held-out data so that,
among claims that are *not* supported, at most α (for example 5%) are shown as
verified.

## Layout

| Path | Purpose |
|---|---|
| `evidenceguard/config.py` | Paths, labels, hyperparameters, α values |
| `evidenceguard/data/prepare_fever.py` | FEVER-NLI → `(evidence, claim, label)` CSVs |
| `evidenceguard/data/generate_perturbations.py` | Pairs from our own documents (date / number / name / negation changes) |
| `evidenceguard/data/build_splits.py` | train / val / calibration / test |
| `evidenceguard/data/labelling_app.py` | Streamlit hand-labelling app with Cohen's κ and gold-set export |
| `evidenceguard/train.py` | Fine-tune multilingual MiniLM (3 classes) |
| `evidenceguard/calibrate.py` | Temperature scaling |
| `evidenceguard/conformal.py` | Risk-control thresholds λ(α) and the guarantee check |
| `evidenceguard/evaluate.py` | Phase I validator vs ready-made NLI vs EvidenceGuard |
| `evidenceguard/demo_verify.py` | Claim-by-claim demo with the Phase I comparison |
| `evidenceguard/metrics.py` | Macro-F1, false acceptance, coverage, ECE, Cohen's κ |
| `src/verification/` | Runtime modules used by the app later: claim splitter, evidence selector, EvidenceGuard inference, risk controller |
| `tests/verification/` | Unit tests (run without PyTorch) |

`evidenceguard/datasets/` and `evidenceguard/models/` are git-ignored.
`evidenceguard/results/` is committed so the review numbers are in the repository.

## Setup (once)

```
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements-phase2.txt
```

Close Ollama while training so it does not hold GPU memory.

## Run order

```
# 1. Data (needs internet once)
python evidenceguard/data/prepare_fever.py --limit 20000      # pilot; drop --limit for the full data
python evidenceguard/data/generate_perturbations.py --from-db  # or --input-dir <folder of .txt files>
python evidenceguard/data/build_splits.py

# 2. Model
python evidenceguard/train.py --max-train 20000 --epochs 1     # pilot: check GPU memory and time
python evidenceguard/train.py                                  # full run (overnight)
python evidenceguard/calibrate.py

# 3. Risk control
python evidenceguard/conformal.py
python evidenceguard/conformal.py --model cross-encoder/nli-MiniLM2-L6-H768 --no-save --tag baseline

# 4. Results and demo
python evidenceguard/evaluate.py
python evidenceguard/demo_verify.py

# Labelling (any time after step 1)
streamlit run evidenceguard/data/labelling_app.py

# Tests
python -m unittest discover -s tests/verification -t .
```

If training runs out of GPU memory: `--batch-size 8 --grad-accum 4`.

## Notes

* **FEVER-NLI** (`pietrolesci/nli_fever`): `premise` is the claim and
  `hypothesis` is the evidence. Its `test` split has no labels, so the labelled
  `dev` split is divided into val / calibration / test.
* **What the guarantee says:** among claims that are not supported by the
  evidence, at most α are accepted as verified:
  `P(p_supported > λ | not supported) ≤ α`. It holds when new claims look like
  the calibration claims. It is not the same as "at most α of the shown claims
  are wrong". Each α needs at least `1/α − 1` not-supported calibration claims
  (99 for α = 1%).
* Before our model is trained, `demo_verify.py` uses the ready-made NLI model
  and a fixed 0.5 threshold, and says so in its output.
