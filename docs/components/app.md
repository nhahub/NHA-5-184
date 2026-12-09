# Component: Streamlit demo app

**In short:** a one-page demo. Upload one or more fundus photos; the page sends it to the RetinoGrade API (`Backend_API/API.py`, see [api.md](api.md)), which checks its quality, then shows the DR grade (0–4), the class probabilities, a calibrated confidence, whether a human should look at it, the referable and sight-threatening flags, and a Grad-CAM heatmap. It is a **research prototype for decision support, not a medical device**; the disclaimer is shown on the page and with every result.

## How to run (from a fresh clone)
Python 3.11–3.13, CPU only.
```bash
git clone https://github.com/OmarAshour1/Diabetic-Retinopathy-Project.git && cd Diabetic-Retinopathy-Project
python -m venv .venv-app
.venv-app\Scripts\activate                      # Windows   (Linux/macOS: source .venv-app/bin/activate)
pip install -r requirements-app.txt             # TensorFlow 2.21, Keras 3.13, Streamlit 1.48, ...
```
The two model files come with the clone, in `models/` (see `models/README.md`). To use other copies, set
`RG_MODEL=...` and `RG_QUALITY_MODEL=...`. Then start **two terminals, both from the project folder**:
```bash
uvicorn Backend_API.API:app --host 127.0.0.1 --port 8000          # terminal 1: the API loads the models (wait for "startup complete")
streamlit run Streamlit_App/streamlit_app.py                    # terminal 2: the page
```
Start it **from the project folder**: the server then listens on **localhost only** (`.streamlit/config.toml`), so other devices cannot reach it. Started from elsewhere, the page refuses to work unless `--server.address localhost` (or, for a deliberate deployment, `RG_ALLOW_NETWORK=1`) is given. It is not published anywhere, and it sends no usage statistics. Open http://localhost:8501. If the API is not running, the page says so and shows the command that starts it. If the quality model is missing the result says clearly that image quality was *not* checked; if the grading model is missing the API does not start and names the missing file. `RG_API_URL` points the page to an API elsewhere (default http://127.0.0.1:8000).

## What the page shows
1. **Upload**: one or several PNG or JPG photos, up to 25 MB each. Corrupt files, non-images, empty files, files under 64 pixels, over 25 MB or over 60 megapixels give a message naming the file instead of a crash; the other photos are still analysed.
2. **Screening list** (only with several photos): one row per photo with quality, grade, confidence, the two flags and the review notice, counts of referable and sight-threatening photos, and a selector to open any photo in detail.
3. **Quality**: Good (continue), Usable (continue with a warning and a review notice) or Reject (a new photo is requested and *no grade is shown*).
4. **Result**: the grade 0–4 with its name and a one-line description, a 0–4 scale with the grade highlighted, the calibrated confidence and the flags "Referable DR" (grade ≥ 2) and "Sight-threatening DR" (grade ≥ 3).
   - **Advice**: what the result means and what to do next (no referral needed / check again within a year / referral to an eye specialist / urgent referral). The referral flags have the last word: if a flag is on, the advice is at least that serious, and a note explains why when the grade is lower. Every piece of advice says that the eye-care team decides the actual follow-up.
   - **Warnings**: an urgent result also lists the warning signs that need same-day emergency eye care. A *needs human review* notice gives its reasons and says to treat the result as uncertain until a grader has looked. A "Usable" photo gets a reliability warning, and a rejected photo gets no grade, only tips for taking a better photo.
5. **Tabs** (plain text labels, no icons):
   - **Where the model looked**: Grad-CAM for the referral decision (default) or the predicted grade, a *strength* slider that fades the heatmap to show the retina underneath, and a colour legend. It is coarse and does not outline lesions.
   - **How sure the model is**: the five grade probabilities (the predicted grade in its colour) and a bar for each flag with its threshold marked.
   - **Report**: downloads a one-page HTML report (grade, flags, advice, confidence, review reasons, probabilities, heatmap and the disclaimer). The uploaded photo itself is not put in the report.
6. **Sidebar**: whether the API is reachable, the five grades with their colours, the disclaimer, and the photos analysed in this browser tab (kept in memory only).

The page uses the same teal colours as the technical report (`.streamlit/config.toml`, light theme) and no emoji icons. On a phone the sidebar starts closed and the result comes before the photo. When it runs as a deployed service (`RG_ALLOW_NETWORK=1`) and the API is not reachable yet, it says "starting up, try again in a minute" instead of showing developer commands.

The technical JSON is not shown on the page; the API returns it (`POST /predict`, see [api.md](api.md)).

## Evidence
- **2026-12-10, advice and warnings**: `tests/test_app.py` now has 30 tests (advice for every grade and flag combination, warning signs on urgent results, no emoji, the deployed "starting up" message); full suite 128 passed. An end-to-end check through the page and the running API with the 9 EyePACS dev photos and 10 problem files passed 154 of 154 checks (grade, confidence within 2 points, flags, review notice, quality message, advice, warning signs, report button, chart order, heatmap switch, screening list).
- **2026-12-10, redesigned page**: `tests/test_app.py` (20 tests, all passing with the real models) adds the report download, the report's content (file names and reasons are escaped), and a several-photo upload (screening list, a broken file explained, switching the detail view). In a headless Edge browser with the real API, 4 EyePACS dev photos gave the expected grade, confidence, flags, review notice and retake message (as in `test_photos/EXPECTED_RESULTS.txt`). Full test suite: 118 passed.
- **2026-12-01, page connected to the API** (teammate's API-backed version from `omar-khaled67/DR-project-1.2`, completed): `tests/test_app.py` now sends the page's calls to the real API in the test process (17 tests), plus "API not running" and "review notice shown". With the 9 EyePACS dev photos the page shows exactly the expected quality message, grade, calibrated confidence, flags and review notice (9 of 9), both heatmaps work, and the API and the page run together on localhost only.
- Headless tests of the page with the real models, `tests/test_app.py` (15 tests at the time, TensorFlow environment): waiting message, a photo produces grade/flags/confidence/disclaimer, the heatmap toggle, bad/empty/tiny/oversized files explained, a photo rejected by the real gate shows no grade, the probability chart's order and axis, no internal details on the page, and the network guard.
- Real-browser check (Edge, 2026-11-22, real upload button and real models): 9 of 9 EyePACS dev photos gave the expected quality message, grade, confidence, flags and review notice, and 10 of 10 problem files (text renamed to png, empty, tiny, huge, half a file, black, blurred, dark, Arabic file name, a landscape) gave the right message or grade with no crash.
- A server start check: the health endpoint answers 200.
- First use by a person in a browser (2026-11-22, one real photo without a known grade): quality message, grade, flags and both heatmaps worked. It showed one display bug, now fixed: heat was painted as speckles on the black background (`retina_mask` in `Explainability/lesion_overlap.py`). The referral heatmap is now the default, because it is the more reliable one. On 9 EyePACS dev photos (grades 0-4, one Usable, one Reject) the local pipeline gives the same grade as the stored predictions on 9 of 9 (largest probability difference 0.005) and the expected flags, review and quality messages. No photo of a patient is in the repository.

## Why this design
- **Streamlit** is the simplest tool the team can read and present, and it runs on a laptop CPU.
- **The models run only in the API**: the page loads no model, so another front end (or a test tool) gets exactly the same answer from `POST /predict`. The heatmap choice is sent with the request, so switching it asks the API again.
- **The quality gate comes first** because the grading model is measurably unreliable on poor photos (see the quality component: far errors on Reject photos are about 4× those on Good photos).
- **No grade for a rejected photo**: showing a number for an image the system calls ungradable invites misuse.
- **Flags and grade use raw probabilities** (frozen and tested); the calibrated confidence is display only.
- **Localhost by default**, no data stored: nothing is written to disk. The caches are small and their entries expire after 10 minutes; stopping the server clears everything.

## Limits
- One photo at a time, no user accounts, no storage.
- Calibration and the review rule are proposals awaiting the team's decision (`docs/components/calibration_review.md`).
- The referral flags can be on although the grade is lower, because they use their own thresholds.

## Five examiner questions
1. **What happens with a blurry photo?** The quality gate labels it Usable (warning and review notice) or Reject (asks for a new photo and shows no grade).
2. **Why two programs (API and page)?** The API holds the models and gives the same answer to any client; the page only displays it. Either can be changed or replaced without touching the other.
3. **Why not put the app online?** This is a research prototype; it handles medical photos, so it runs locally for now. Deployment is a later, separate decision.
4. **Why does the confidence say "calibrated"?** The raw confidence of the model is adjusted by temperature scaling fitted on cross-validation data; it changes only the displayed number, never the grade.
5. **What does "needs human review" mean?** The model is unsure (top probability below 50%), the referral decision is borderline, or the photo quality is only Usable. A person should decide.
6. **Can a wrong heatmap mislead users?** Yes, that's why the page says it is coarse and does not outline lesions, and the disclaimer says a professional must review every result.
