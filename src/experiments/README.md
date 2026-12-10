# Experiments (history)

**In short:** the one-off analyses that chose the final design. Each produced a table in `docs/experiments.md`.
They are kept unchanged (only the lines that find other files were updated in the 2026-12-01 reorganization),
so every number in that log can be traced to its script. The final system does not use these files.

Each analysis is a **notebook with its output saved inside** (tables ready to read). `compare_384` and
`eyepacs_gap` also keep a `.py` file because other analyses import them; `train_harness.py` and `predict.py`
are training code used by the Kaggle jobs.

| File | Question it answered |
|---|---|
| `train_harness.py` | The full training script used for every experiment: candidates A (two-model cascade), B (one 5-class model, the winner) and C (ordinal). For model B it trains bit-identically to `DR_Classification/training/train.py`. |
| `predict.py` | Re-scoring saved fold models, with test-time augmentation (TTA). |
| `compare_size.ipynb`, `compare_384.py` | 224 px vs 384 px images. |
| `compare_mix.ipynb`, `compare_mix3.ipynb`, `eyepacs_gap.py` | Adding EyePACS images to training; the APTOS → EyePACS gap. |
| `ensemble_gain.ipynb` | Does averaging several models help? |
| `any_dr.ipynb` | "Any DR" detection: cascade (A) vs one model (B). |
| `dup_cv.ipynb` | Effect of duplicate photos across folds. |
| `error_analysis.ipynb` | Which grades are confused with which. |
| `learning_curve.ipynb` | Would more data help? |
