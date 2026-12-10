# Docs

**In short:** everything written about the project. Start with the technical report; the other files hold the full detail behind it.

| File | What it is |
|---|---|
| [`report/RetinoGrade_AI_Technical_Report.pdf`](report/RetinoGrade_AI_Technical_Report.pdf) | **Start here.** The full technical report (data, model, experiments, results, quality gate, Grad-CAM, system, testing, limitations). Its charts are in [`report/figures/`](report/figures/). |
| [`v2_model_report.md`](v2_model_report.md) | What was done for model v2, what changed from v1, final performance and limitations |
| [`test_results.md`](test_results.md) | The one-shot test (APTOS 733, EyePACS 3,428, IDRiD 516) with confidence intervals |
| [`experiments.md`](experiments.md) | Every run and decision, with data versions and the results tables |
| [`frozen_config.json`](frozen_config.json) | The final model's settings and thresholds, committed before the test |
| [`PROGRESS.md`](PROGRESS.md) | Status of each part of the system |
| [`deployment.md`](deployment.md) | How to run the system as one Docker container, how we tested it, and the plan for Azure |
| [`components/`](components/) | One page per part: [inference](components/inference.md), [quality gate](components/quality_gate.md), [Grad-CAM](components/gradcam.md), [calibration and review](components/calibration_review.md), [API](components/api.md), [web page](components/app.md) |
| [`figures/calibration/`](figures/calibration/) | Calibration charts and tables |
| [`DR_Project_Proposal.pdf`](DR_Project_Proposal.pdf) | The approved project proposal (5 milestones) |

Early planning guides and the one-time GitHub sync plan are in [`archive/docs/`](../archive/docs/).
Galleries made from competition images are kept out of the repo (`figures_private/` is git-ignored).
