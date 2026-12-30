import os
from datetime import datetime, timezone
from typing import Dict, List, Optional

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from lightgbm import LGBMClassifier
from pydantic import BaseModel, Field
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, brier_score_loss
from xgboost import XGBClassifier

from features import FEATURE_COLUMNS, feature_dict_to_vector

MODEL_DIR = os.environ.get("MODEL_DIR", "./artifacts")
MIN_TRAINING_SAMPLES = 300
MODEL_WEIGHTS = {
    "XGBoost": 0.40,
    "LightGBM": 0.35,
    "RandomForest": 0.25,
}

app = FastAPI(title="QUOTEX AI PRO — ML Ensemble Service", version="1.0.0")


class PredictRequest(BaseModel):
    symbol: str
    features: Dict[str, Optional[float]]


class TrainingSample(BaseModel):
    timestampUtcSec: int
    features: Dict[str, Optional[float]]
    label: int = Field(..., ge=0, le=2, description="0=DOWN, 1=NEUTRAL, 2=UP")


class TrainRequest(BaseModel):
    symbol: str
    samples: List[TrainingSample]
    neutral_threshold_pct: float = 0.01


def _artifact_path(symbol: str) -> str:
    safe = symbol.replace("/", "").replace(" ", "").upper()
    return os.path.join(MODEL_DIR, f"{safe}_ensemble.joblib")


@app.get("/health")
def health():
    return {
        "ok": True,
        "service": "quotex-ai-pro-ml",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/model/status")
def model_status(symbol: str = "EUR/USD"):
    path = _artifact_path(symbol)
    if not os.path.exists(path):
        return {
            "ready": False,
            "model_version": None,
            "trained_at": None,
            "message": f"INSUFFICIENT_TRAINING_DATA: No trained artifact found for {symbol}. POST >= {MIN_TRAINING_SAMPLES} chronological samples to /train.",
            "models": {
                "xgboost": False,
                "lightgbm": False,
                "random_forest": False,
            },
        }
    bundle = joblib.load(path)
    return {
        "ready": True,
        "model_version": bundle.get("version"),
        "trained_at": bundle.get("trained_at"),
        "samples": bundle.get("samples"),
        "metrics": bundle.get("metrics"),
        "message": "Ensemble calibrated and ready for inference.",
        "models": {
            "xgboost": "XGBoost" in bundle["models"],
            "lightgbm": "LightGBM" in bundle["models"],
            "random_forest": "RandomForest" in bundle["models"],
        },
    }


@app.post("/train")
def train_ensemble(req: TrainRequest):
    if len(req.samples) < MIN_TRAINING_SAMPLES:
        raise HTTPException(
            status_code=422,
            detail=f"INSUFFICIENT_TRAINING_DATA: Received {len(req.samples)} samples; minimum {MIN_TRAINING_SAMPLES} chronological samples required.",
        )

    # Strictly sort chronologically (never shuffle time-series!)
    ordered = sorted(req.samples, key=lambda s: s.timestampUtcSec)
    X = np.vstack([feature_dict_to_vector(s.features) for s in ordered])
    y = np.asarray([s.label for s in ordered], dtype=np.int32)

    unique_classes = np.unique(y)
    if len(unique_classes) < 3:
        raise HTTPException(
            status_code=422,
            detail=f"INSUFFICIENT_TRAINING_DATA: Need all 3 classes (DOWN/NEUTRAL/UP); found {unique_classes.tolist()}.",
        )

    # Chronological 70% train / 15% calibration / 15% test split
    n = len(y)
    tr_end = int(n * 0.70)
    cal_end = int(n * 0.85)
    X_train, y_train = X[:tr_end], y[:tr_end]
    X_cal, y_cal = X[tr_end:cal_end], y[tr_end:cal_end]
    X_test, y_test = X[cal_end:], y[cal_end:]

    base_models = {
        "XGBoost": XGBClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="mlogloss",
            random_state=42,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbose=-1,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=6,
            random_state=42,
        ),
    }

    calibrated = {}
    metrics = {}
    for name, clf in base_models.items():
        clf.fit(X_train, y_train)
        cal = CalibratedClassifierCV(clf, method="sigmoid", cv="prefit")
        cal.fit(X_cal, y_cal)
        probs = cal.predict_proba(X_test)
        preds = np.argmax(probs, axis=1)
        acc = float(accuracy_score(y_test, preds))
        up_brier = float(brier_score_loss((y_test == 2).astype(int), probs[:, 2]))
        calibrated[name] = cal
        metrics[name] = {
            "test_accuracy": round(acc, 4),
            "up_brier_score": round(up_brier, 4),
        }

    os.makedirs(MODEL_DIR, exist_ok=True)
    version = f"xgb-lgb-rf-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M')}"
    trained_at = datetime.now(timezone.utc).isoformat()
    joblib.dump(
        {
            "symbol": req.symbol,
            "version": version,
            "trained_at": trained_at,
            "samples": n,
            "feature_columns": FEATURE_COLUMNS,
            "models": calibrated,
            "metrics": metrics,
        },
        _artifact_path(req.symbol),
    )

    return {
        "ok": True,
        "symbol": req.symbol,
        "model_version": version,
        "trained_at": trained_at,
        "samples": n,
        "split": {"train": len(y_train), "calibration": len(y_cal), "test": len(y_test)},
        "metrics": metrics,
    }


@app.post("/predict")
def predict(req: PredictRequest):
    path = _artifact_path(req.symbol)
    if not os.path.exists(path):
        return {
            "ready": False,
            "model_version": None,
            "models": [
                {
                    "model_name": name,
                    "weight": w,
                    "available": False,
                    "up_prob": None,
                    "down_prob": None,
                    "neutral_prob": None,
                    "predicted_class": "UNAVAILABLE",
                }
                for name, w in MODEL_WEIGHTS.items()
            ],
        }

    bundle = joblib.load(path)
    X = feature_dict_to_vector(req.features)
    out = []
    for name, w in MODEL_WEIGHTS.items():
        clf = bundle["models"].get(name)
        if clf is None:
            out.append(
                {
                    "model_name": name,
                    "weight": w,
                    "available": False,
                    "up_prob": None,
                    "down_prob": None,
                    "neutral_prob": None,
                    "predicted_class": "UNAVAILABLE",
                }
            )
            continue
        p = clf.predict_proba(X)[0]  # [DOWN, NEUTRAL, UP]
        cls_idx = int(np.argmax(p))
        cls_map = {0: "DOWN", 1: "NEUTRAL", 2: "UP"}
        out.append(
            {
                "model_name": name,
                "weight": w,
                "available": True,
                "down_prob": round(float(p[0]), 4),
                "neutral_prob": round(float(p[1]), 4),
                "up_prob": round(float(p[2]), 4),
                "predicted_class": cls_map[cls_idx],
            }
        )

    return {
        "ready": True,
        "model_version": bundle.get("version"),
        "models": out,
    }
