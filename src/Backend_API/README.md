# Backend API (FastAPI)

**In short:** the only program that loads and runs the models. Send it one photo; it answers with the quality
check, the grade, the probabilities, the calibrated confidence, the two referral flags, the "needs human review"
notice and the heatmap. The Streamlit page only displays this answer.

| File | What it does |
|---|---|
| `API.py` | The FastAPI app: `GET /health`, `POST /predict` (5 steps: read the file, quality gate, grade, review rule, heatmap). |
| `pipeline.py` | `RetinoPipeline`: quality gate + grading model, loaded once. |
| `review.py` | Calibrated confidence and the "needs human review" rule (proposed values, awaiting the team's decision). |
| `PREPOCESSING.py`, `testmodel.py`, `api_server.py` | The first API version by a teammate; no longer used by `API.py` (`api_server.py` is fully commented out). |

## How to run
From the project folder, with `requirements-app.txt` installed:
```bash
uvicorn Backend_API.API:app --host 127.0.0.1 --port 8000
```
Then open http://127.0.0.1:8000/docs to try it in the browser. Details and examiner questions:
`docs/components/api.md`.
