# RetinoGrade AI in one container: the API (FastAPI, port 8000, inside the container only)
# and the web page (Streamlit, port 8501). CPU only.
#
#   docker build -t retinograde-ai .
#   docker run --rm -p 127.0.0.1:8501:8501 retinograde-ai      then open http://localhost:8501
#
# The image holds the two model files, so keep it in a private registry (see docs/deployment.md).
FROM python:3.13-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    CUDA_VISIBLE_DEVICES=-1

WORKDIR /app

# the libraries first, so a code change does not reinstall TensorFlow
COPY requirements-app.txt .
RUN pip install -r requirements-app.txt

# only what the service needs (.dockerignore keeps everything else out)
COPY .streamlit/config.toml .streamlit/config.toml
COPY Backend_API/API.py Backend_API/pipeline.py Backend_API/review.py Backend_API/
COPY DR_Classification/retinograde_inference.py DR_Classification/model_io.py DR_Classification/
COPY Quality_Gate/quality.py Quality_Gate/
COPY Explainability/gradcam.py Explainability/lesion_overlap.py Explainability/
COPY Streamlit_App/streamlit_app.py Streamlit_App/
COPY Streamlit_App/assets/ Streamlit_App/assets/
COPY models/B_full_s42_384_mix_model.keras models/quality_b0_224.keras models/
COPY docker/start.sh docker/start.sh

# a deployed service, not a laptop: listen on all addresses, hide error details from visitors
ENV RG_ALLOW_NETWORK=1 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_FILE_WATCHER_TYPE=none \
    STREAMLIT_CLIENT_SHOW_ERROR_DETAILS=none \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

RUN useradd --create-home --uid 1000 retino
USER retino

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD python -c "import os, urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=8); u.urlopen('http://127.0.0.1:%s/_stcore/health' % os.environ.get('PORT', '8501'), timeout=8)"

CMD ["bash", "docker/start.sh"]
