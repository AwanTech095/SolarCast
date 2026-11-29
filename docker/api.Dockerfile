FROM python:3.11-trixie

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DEFAULT_TIMEOUT=180 \
    PIP_RETRIES=10

COPY requirements-serving.txt ./
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install -r requirements-serving.txt
COPY src/ ./src/
COPY configs/ ./configs/
RUN useradd --create-home --uid 10001 solarcast
USER solarcast
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "1", "--timeout", "120", "src.serving.app:create_app()"]
