# DR Classification: the grading model

**In short:** one EfficientNetB0 model looks at a fundus photo and gives 5 probabilities, one per grade
(0 No DR, 1 Mild, 2 Moderate, 3 Severe, 4 Proliferative DR). The grade is the most probable one.
Two flags mark eyes that should be referred: **referable** if P(grade ≥ 2) ≥ 0.3269 and
**sight-threatening** if P(grade ≥ 3) ≥ 0.0277 (both fixed before the final test).

| File | What it does |
|---|---|
| `retinograde_inference.py` | Loads the model and grades a photo: `RetinoGrade().predict("eye.png")`. Holds `preprocess_rgb` (crop, pad, resize to 384, CLAHE), the frozen preprocessing the model was trained on. |
| `data/aptos_v2.py` | Reads the prepared training images (stored on Kaggle), augmentation, batch-by-batch prediction. |
| `training/train.py` | The training recipe of the final model `B384-mix-v2`: APTOS + 8,000 EyePACS images, 384 px, two phases. |
| `evaluation/metrics.py` | QWK, accuracy, sensitivity/specificity, AUC, bootstrap confidence intervals. |
| `evaluation/final_test.ipynb` | The one-time test (APTOS 733, IDRiD 516, EyePACS 3,428 images): the scoring code and the saved report. |
| `evaluation/freeze.ipynb`, `evaluation/operating_points.ipynb` | How the flag thresholds and the final epoch count were chosen (cross-validation and EyePACS dev data only). |
| `evaluation/calibration.ipynb` | Calibrated confidence and the "needs human review" rule, with the reliability chart. |
| `evaluation/report.ipynb` | The results tables of `docs/experiments.md`, built from the Kaggle run files. |

The `.ipynb` files are notebooks with their outputs saved inside, ready to read. Where a `.py` file of the same
name exists (`operating_points`, `calibration`, `report`), other code imports it and the notebook runs it.
| `model_io.py` | Loads a saved model safely. |

## How to use it
```python
import sys; sys.path.insert(0, "DR_Classification")
from retinograde_inference import RetinoGrade
result = RetinoGrade().predict("eye.png")          # loads models/B_full_s42_384_mix_model.keras
print(result["grade_name"], result["referable"], result["sight_threatening"])
```
or `python DR_Classification/retinograde_inference.py eye.png`. Training runs on a Kaggle GPU (`kaggle/README.md`).

## Results (one-time test, 2026-11-21)
APTOS 733 images: QWK 0.898, accuracy 83.8% · EyePACS 3,428 images: QWK 0.669, referable AUC 0.907 ·
IDRiD 516 images: QWK 0.714. Details: `docs/v2_model_report.md`, `docs/test_results.md`, `docs/components/inference.md`.

**Charts:** `Notebooks/DR_Training.ipynb` (learning curves, cross-validation results) and
`Notebooks/DR_Testing.ipynb` (test results, confusion matrices, v1 vs v2).
