FROM apache/airflow:3.1.3-python3.11

COPY requirements-orchestration.txt /tmp/solarcast-orchestration.txt
RUN python -m venv /home/airflow/kfp \
    && /home/airflow/kfp/bin/python -m pip install --no-cache-dir -r /tmp/solarcast-orchestration.txt \
    && /home/airflow/kfp/bin/python -m pip check
