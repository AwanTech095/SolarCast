FROM solarcast-api:local
USER root
COPY requirements-serving.txt /app/requirements-serving.txt
RUN --mount=type=cache,target=/root/.cache/pip python -m pip install boto3==1.35.36 && python -m pip check
COPY --chown=10001:10001 src/ /app/src/
COPY --chown=10001:10001 configs/ /app/configs/
USER solarcast
CMD ["python", "-m", "src.serving.cloud_bootstrap"]
