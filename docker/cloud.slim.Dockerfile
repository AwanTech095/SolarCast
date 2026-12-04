FROM python:3.11-slim-bookworm
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DEFAULT_TIMEOUT=180 \
    PIP_RETRIES=5
COPY requirements-serving.txt ./
RUN python -m pip install --no-cache-dir -r requirements-serving.txt && python -m pip check
COPY src/ ./src/
COPY configs/ ./configs/
RUN useradd --create-home --uid 10001 solarcast
USER solarcast
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"
CMD ["python", "-m", "src.serving.cloud_bootstrap"]
