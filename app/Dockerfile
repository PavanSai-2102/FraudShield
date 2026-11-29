FROM python:3.11-slim

# Install system dependency for XGBoost / scikit-learn OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

# Set working directory
WORKDIR /app

# Copy and install slim API runtime dependencies (avoids pulling CUDA PyTorch wheels on Render)
COPY app/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code and model artifacts
COPY src/ ./src/
COPY app/ ./app/
COPY models/best_model.joblib ./models/best_model.joblib
COPY models/metadata.json ./models/metadata.json
COPY models/feature_engineer.joblib ./models/feature_engineer.joblib
COPY models/scaler.joblib ./models/scaler.joblib

# Render sets PORT dynamically; default to 8000 for local dev
ENV PORT=8000

# Start uvicorn, binding to 0.0.0.0 on the dynamic port (shell form expands $PORT)
CMD uvicorn app.main:app --host 0.0.0.0 --port $PORT
