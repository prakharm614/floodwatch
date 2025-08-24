

from __future__ import annotations
import os
from io import StringIO
import numpy as np
import pandas as pd
from joblib import dump, load
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split

APP_NAME = "FloodWatch"
MODEL_PATH = "model.joblib"
RANDOM_STATE = 42
FEATURES = [
    "rainfall_mm",
    "river_level_m",
    "soil_moisture_pct",
    "upstream_discharge_cumecs",
    "rain_24h_mm",
]
TARGET = "flood"


def synthesize_dataset(n: int = 2500, seed: int = RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rainfall = rng.gamma(2.0, 15.0, n)
    river_level = rng.normal(4.0, 1.2, n).clip(0, 12)
    soil_moisture = rng.normal(35, 12, n).clip(0, 100)
    discharge = rng.normal(180, 70, n).clip(10, 1000)
    rain24 = rng.gamma(1.8, 12.0, n)

    risk_score = (
        0.018 * rainfall +
        0.65 * np.maximum(0, river_level - 5.0) +
        0.012 * soil_moisture +
        0.003 * discharge +
        0.02 * rain24 +
        0.8 * (river_level > 6.5) +
        0.5 * (rain24 > 60)
    )
    prob = 1 / (1 + np.exp(-(risk_score - 3.5)))
    flood = (rng.uniform(0, 1, n) < prob).astype(int)

    return pd.DataFrame(
        {
            "rainfall_mm": rainfall.round(2),
            "river_level_m": river_level.round(2),
            "soil_moisture_pct": soil_moisture.round(2),
            "upstream_discharge_cumecs": discharge.round(2),
            "rain_24h_mm": rain24.round(2),
            "flood": flood,
        }
    )


def ensure_model() -> RandomForestClassifier:
    if os.path.exists(MODEL_PATH):
        return load(MODEL_PATH)
    # Train a baseline model so the app works immediately
    df = synthesize_dataset()
    X, y = df[FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    model = RandomForestClassifier(
        n_estimators=300,
        min_samples_split=4,
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_tr, y_tr)
    dump(model, MODEL_PATH)
    return model


def predict_payload(model: RandomForestClassifier, payload: dict) -> dict:
    import numpy as np
    try:
        x = np.array([[float(payload.get(f, float("nan"))) for f in FEATURES]], dtype=float)
        if np.isnan(x).any():
            missing = [f for f, v in zip(FEATURES, x[0]) if np.isnan(v)]
            return {"ok": False, "error": f"Missing/NaN features: {missing}"}
        proba = float(model.predict_proba(x)[0, 1])
        label = int(proba >= 0.5)
        level = "Low" if proba < 0.33 else ("Moderate" if proba < 0.66 else "High")
        importances = getattr(model, "feature_importances_", [0.0] * len(FEATURES))
        return {
            "ok": True,
            "probability": round(proba, 4),
            "label": label,
            "risk_level": level,
            "feature_importances": dict(zip(FEATURES, [round(v, 4) for v in importances])),
        }
    except Exception as e:
        return {"ok": False, "error": str(e)}


def train_from_csv(model_file: str, csv_text: str) -> dict:
    df = pd.read_csv(StringIO(csv_text))
    missing_cols = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing_cols:
        return {"ok": False, "error": f"Missing columns: {missing_cols}"}

    X = df[FEATURES].astype(float)
    y = df[TARGET].astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    model = RandomForestClassifier(
        n_estimators=400,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_tr, y_tr)

    y_proba = model.predict_proba(X_te)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)

    report = classification_report(y_te, y_pred, output_dict=True)
    auc = float(roc_auc_score(y_te, y_proba))

    dump(model, model_file)

    return {
        "ok": True,
        "message": "Model trained and saved.",
        "metrics": {
            "roc_auc": round(auc, 4),
            "precision": round(report["1"]["precision"], 4),
            "recall": round(report["1"]["recall"], 4),
            "f1": round(report["1"]["f1-score"], 4),
            "accuracy": round(report["accuracy"], 4),
        },
        "features": FEATURES,
    }

