# The recipe for the container image: a small Linux + Python + our app, nothing else.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# 1. Dependencies first: Docker caches this layer, so editing app code does not reinstall them.
COPY requirements.txt .
RUN pip install -r requirements.txt

# 2. Download the re-ranker model now, at build time, so the container starts fast and offline.
RUN python -c "from flashrank import Ranker; Ranker(model_name='ms-marco-MiniLM-L-12-v2', cache_dir='/app/models')"

# 3. The app itself.
COPY app ./app
COPY data ./data
COPY ingest.py .

# 4. Never run as root inside the container.
RUN useradd --create-home appuser && mkdir -p /app/index && chown -R appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)"

# --no-access-log: our own JSON log line per request replaces uvicorn's plain-text one.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
