FROM solarcast-api:local

USER root
COPY requirements-bento.txt /app/requirements-bento.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install -r /app/requirements-bento.txt && python -m pip check
COPY src/ /app/src/
COPY bentofile.yaml /app/bentofile.yaml
COPY scripts/package_bento_model.py /app/scripts/package_bento_model.py
ENV BENTOML_HOME=/tmp/bentoml \
    BENTOML_DO_NOT_TRACK=true
EXPOSE 3000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:3000/solar/health', timeout=3)"
CMD ["bentoml", "serve", "src.serving.bento_service:SolarCastBento", "--host", "0.0.0.0", "--port", "3000"]
