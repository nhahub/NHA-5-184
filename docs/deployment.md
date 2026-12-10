# Deployment: Docker

**In short:** the whole system (API + web page + both models) runs as **one Docker container**. Build it once, run it anywhere Docker runs: a laptop today, Microsoft Azure next.

## What is inside the container

```
Container (python:3.13-slim, runs as a normal user, not root)
├── API       FastAPI on port 8000, reachable only inside the container
│             quality gate + grading model + Grad-CAM (models/*.keras)
└── Web page  Streamlit on port 8501, the only port that is published
              calls the API at http://127.0.0.1:8000
```

- **Files:**
  - [`Dockerfile`](../Dockerfile) builds the image.
  - [`docker/start.sh`](../docker/start.sh) starts both services. If either one stops, the container stops too, so Docker or Azure restarts it.
  - [`.dockerignore`](../.dockerignore) is a whitelist. Only the 15 files the service needs go into the image. Datasets, test photos, notebooks, secrets and `.git` never do.
- **Versions:** TensorFlow 2.21.0, Keras 3.13.2 and Python 3.13. These are the versions the frozen model was tested with ([`requirements-app.txt`](../requirements-app.txt)).
- **Size and speed (measured on a laptop CPU):**
  - The image is about 4 GB. TensorFlow is most of it.
  - Both services are ready about 10 seconds after start.
  - The container uses about 0.8 GB of RAM.

## Run it on your computer

You need [Docker Desktop](https://www.docker.com/products/docker-desktop/). On Windows, pick the AMD64 or ARM64 version that matches your computer.

```bash
docker build -t retinograde-ai .
docker run --rm -p 127.0.0.1:8501:8501 retinograde-ai
```

Open http://localhost:8501.

- **`127.0.0.1:` in the port mapping:** only this computer can open the page.
- **To stop the container:** press Ctrl+C.

**Settings** (pass them with `-e NAME=value`):

| Setting | Default | Meaning |
|---|---|---|
| `PORT` | `8501` | port of the web page inside the container |
| `RG_API_HOST` | `127.0.0.1` | where the API listens. Set `0.0.0.0` only for local testing together with `-p 127.0.0.1:8000:8000`. |
| `RG_TEMPERATURE` | from the frozen config | calibration temperature (do not change without re-validation) |

The image already sets these, so a deployed page behaves like a service and not like a laptop demo:
- `RG_ALLOW_NETWORK=1`
- error details hidden from visitors
- usage statistics off

## How we tested the container

1. **Contents:** we listed every file in the image, and only the 15 intended files are there.
2. **Start-up:** the API loads both models (`/health` returns `{"status":"ok","model":"B384-mix-v2","quality_gate":true}`), and Docker reports the container as `healthy`.
3. **Same answers as the laptop:** the end-to-end check ran against the API inside the container. It covers:
   - 9 test photos with known results
   - 10 problem files (not a photo, empty, too big, a screenshot and others)
   - the screening list
4. **Through a real browser:** headless Edge opened the page served by the container, uploaded a fundus photo like a person would, and got the grade, the advice and the heatmap.

## Next: Microsoft Azure (not started)

The plan is to run this same image on **Azure Container Apps**:

1. Store the image in a **private** Azure Container Registry, because the image contains the model files.
2. Create one Container App from it, with port 8501, 2 CPU and 4 GB of memory.
3. Let it scale to zero when nobody uses it, so it costs nothing while idle. The first visit after a pause then waits about 30 seconds while the container starts.
4. Put Microsoft Entra sign-in in front of it, so only the team and the instructors can open the page.

Nothing has been created on Azure yet. Every step that costs money waits for the team's approval.
