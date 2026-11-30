FROM solarcast-api:local
COPY --chown=10001:10001 src/ /app/src/
