# Explainability: where did the model look?

**In short:** Grad-CAM colours the regions of the photo that pushed the model towards its answer
(red = strongest). The app shows it for the referral decision (default) or the predicted grade.
We checked it against expert lesion masks of the IDRiD dataset: the hottest point lies on a real lesion
in 32% of 81 images, against 5% by chance (4.0 times better than chance).

| File | What it does |
|---|---|
| `gradcam.py` | `gradcam(model, prepared_image, target)` → heatmap; `overlay(...)` draws it on the photo. Also the sanity check (the heatmap must change when the model's weights are randomised). |
| `lesion_overlap.py` | `retina_mask` (keeps the heatmap off the black background) and the IDRiD comparison metrics. |
| `gradcam_idrid.ipynb` | Builds the IDRiD tables in `docs/components/gradcam.md`. |

The heatmap is coarse (12 × 12 cells) and does not outline lesions. Details: `docs/components/gradcam.md`.
