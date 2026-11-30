FROM python:3.12-slim

# LightGBM needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py detector.py dns_trace.py allowlist_extra.txt ./
COPY phishguard/ phishguard/
COPY templates/ templates/
COPY static/ static/
COPY artifacts/ artifacts/
COPY reports/evaluation.json reports/

EXPOSE 8000
CMD ["gunicorn", "-w", "2", "-b", "0.0.0.0:8000", "--access-logfile", "-", "main:create_app()"]
