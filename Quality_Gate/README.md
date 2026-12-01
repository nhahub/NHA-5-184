# Quality Gate: is the photo good enough to grade?

**In short:** a second EfficientNetB0 model sorts each photo into **Good** (grade it), **Usable** (grade it,
but a person should review the result) or **Reject** (ask for a new photo; no grade is shown).
It was trained on the EyeQ quality labels of EyePACS photos, split by patient.

| File | What it does |
|---|---|
| `quality.py` | `QualityGate().predict("eye.png")` → label, action ("ok" / "warn" / "retake"), message. |
| `train_quality.py` | Training recipe (224 px, 3 seeds; the app uses seed 42). Runs on a Kaggle GPU. |
| `quality_metrics.py`, `quality_eval.ipynb` | Accuracy, macro-F1 and the tables in `docs/components/quality_gate.md`. |

Result on EyePACS dev patients: accuracy 0.942, macro-F1 0.906. Why it matters: the grading model makes about
4 times more far-off mistakes on Reject photos than on Good ones. Details: `docs/components/quality_gate.md`.
