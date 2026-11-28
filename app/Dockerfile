# Build from repository root:
#   docker build -f app/Dockerfile -t fraudshield-api .
# Run:
#   docker run -p 8000:8000 fraudshield-api

FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

# OpenMP runtime required by XGBoost / scikit-learn native extensions
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY app/ ./app/
COPY models/best_model.joblib ./models/best_model.joblib
COPY models/metadata.json ./models/metadata.json

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
