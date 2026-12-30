# QUOTEX AI PRO — Python FastAPI ML Service

Separately deployable machine learning ensemble service implementing:
- **XGBoost** (40% weight)
- **LightGBM** (35% weight)
- **Random Forest** (25% weight)
- Strict **chronological split** (70% train / 15% sigmoid calibration / 15% out-of-sample test)
- Honest `INSUFFICIENT_TRAINING_DATA` guard when fewer than 300 labeled samples exist.

## Local Development

```bash
cd ml_service
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8080 --reload
```

## Deploy to Google Cloud Run

```bash
gcloud run deploy quotex-ai-pro-ml \
  --source ./ml_service \
  --region us-central1 \
  --allow-unauthenticated
```

After deployment, set the returned HTTPS URL in the main backend environment:

```env
ML_SERVICE_URL=https://quotex-ai-pro-ml-xxxxx.a.run.app
```

> **Note:** Until this service is deployed and trained with verified historical candles, the Node.js backend reports `NOT_DEPLOYED` / `INSUFFICIENT_TRAINING_DATA` and never fabricates ML probabilities or accuracy metrics.
