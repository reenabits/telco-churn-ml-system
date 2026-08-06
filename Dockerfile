# Minimal container for the Telco Churn Prediction API.
#
# Build:
#   docker build -t telco-churn-api .
# Run:
#   docker run -p 8000:8000 telco-churn-api
# Test:
#   curl http://localhost:8000/health

FROM python:3.12-slim

WORKDIR /app

# Install dependencies first so this layer is cached unless requirements change
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Application code + shared feature module
COPY app.py feature_lib.py ./

# Trained model artifacts + metadata (production_model.joblib, model_metadata.json)
COPY models/ ./models/

EXPOSE 8000

# A basic container-level health check, backed by the API's own /health endpoint
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
