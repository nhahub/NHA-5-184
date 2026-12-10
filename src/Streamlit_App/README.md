# Streamlit App: the web page

**In short:** upload a fundus photo; the page sends it to the API and shows the quality message, the grade,
the probability chart, the calibrated confidence, the two referral flags, the "needs human review" notice and
the heatmap. It loads no model itself. It is a research prototype for decision support, not a medical device.

| File | What it does |
|---|---|
| `streamlit_app.py` | The page. |
| `streamlit_client.py` | An earlier client version by a teammate; fully commented out, not used. |

## How to run (two terminals, both from the project folder)
```bash
uvicorn Backend_API.API:app --host 127.0.0.1 --port 8000     # terminal 1: the API
streamlit run Streamlit_App/streamlit_app.py                 # terminal 2: the page
```
Open http://localhost:8501. The page listens on this computer only (`.streamlit/config.toml`). If the API is not
running, the page says so and shows the command above. Details and examiner questions: `docs/components/app.md`.
