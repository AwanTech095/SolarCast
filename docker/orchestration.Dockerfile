FROM python:3.11-trixie

ARG SOURCE_REVISION
ARG PIP_DEFAULT_TIMEOUT=180
ARG PIP_RETRIES=10
WORKDIR /opt/solarcast
ENV CI=true \
    DVC_NO_ANALYTICS=true \
    DVC_SITE_CACHE_DIR=/tmp/dvc-site \
    AWS_EC2_METADATA_DISABLED=true \
    MPLBACKEND=Agg \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2

RUN test "${#SOURCE_REVISION}" -eq 40 \
    && git init \
    && git fetch --depth=1 https://github.com/AwanTech095/SolarCast.git "$SOURCE_REVISION" \
    && git checkout --detach FETCH_HEAD \
    && test "$(git rev-parse HEAD)" = "$SOURCE_REVISION"
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install -r requirements-ci.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m venv /opt/dvc \
    && /opt/dvc/bin/python -m pip install -r requirements-dvc.txt
