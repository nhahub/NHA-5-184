FROM python:3.13-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV RG_ALLOW_NETWORK=1

COPY requirements-app.txt .

RUN pip install --no-cache-dir -r requirements-app.txt

COPY . .

EXPOSE 8000
EXPOSE 8501

CMD ["bash", "-c", "uvicorn Backend_API.API:app --host 127.0.0.1 --port 8000 & exec streamlit run Streamlit_App/streamlit_app.py --server.address 0.0.0.0 --server.port 8501 --server.headless true"]