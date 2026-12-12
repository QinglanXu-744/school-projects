"""Shared, deterministic data handling for the customer-spend competition."""
from pathlib import Path
import hashlib
import json
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent
OUT = ROOT / "results"
MODELS = ROOT / "models"
SEED = 5200
CATS = ["gender", "region", "preferred_category", "device_type",
        "membership_program", "newsletter_subscriber"]


def load_data():
    train = pd.read_csv(DATA / "analysis_data.csv", dtype={"customer_id": "string"})
    test = pd.read_csv(DATA / "scoring_data.csv", dtype={"customer_id": "string"})
    assert train.customer_id.is_unique and test.customer_id.is_unique
    assert not set(train.customer_id).intersection(test.customer_id)
    assert list(train.drop(columns="future_spend")) == list(test)
    assert train.future_spend.notna().all()
    return train, test


def features(frame, engineered=False):
    x = frame.drop(columns=["customer_id", "future_spend"], errors="ignore").copy()
    for col in CATS:
        x[col] = x[col].fillna("Unknown").astype(str)
    for col in ["income", "return_rate", "device_type"]:
        x[f"{col}_missing"] = frame[col].isna().astype("int8")
    if engineered:
        x["spend_proxy"] = x.purchase_frequency * x.average_order_value
        x["orders_per_observed_month"] = x.purchase_frequency / x.tenure_months.clip(upper=12)
        x["tickets_per_order"] = x.support_tickets / x.purchase_frequency.clip(lower=1)
        x["recency_in_order_intervals"] = x.recency_days * x.purchase_frequency / 365.0
        for col in ["income", "average_order_value", "recency_days", "purchase_frequency", "tenure_months"]:
            x[f"log1p_{col}"] = np.log1p(x[col])
    return x


def get_folds(y, seed=SEED):
    # Quantile bins stabilize the share of high-spend customers in each fold.
    bins = pd.qcut(pd.Series(y).rank(method="first"), 10, labels=False)
    folds = np.full(len(y), -1, dtype=np.int8)
    for f, (_, valid) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(y)), bins)):
        folds[valid] = f
    return folds


def rmse(y, prediction):
    return float(np.sqrt(np.mean(np.square(np.asarray(y) - np.asarray(prediction)))))


def save_result(name, y, oof, test_prediction, folds, metadata=None):
    OUT.mkdir(parents=True, exist_ok=True)
    oof, test_prediction = np.maximum(oof, 0), np.maximum(test_prediction, 0)
    assert len(oof) == len(y) and np.isfinite(oof).all()
    assert np.isfinite(test_prediction).all()
    scores = [rmse(np.asarray(y)[folds == f], oof[folds == f]) for f in range(5)]
    details = {"name": name, "rmse": rmse(y, oof), "fold_rmse": scores,
               "fold_std": float(np.std(scores)), "metadata": metadata or {}}
    np.savez_compressed(OUT / f"{name}.npz", oof=oof, test=test_prediction, folds=folds)
    (OUT / f"{name}.json").write_text(json.dumps(details, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(details, ensure_ascii=False), flush=True)
    return details


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def initialize():
    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    train, test = load_data()
    folds = get_folds(train.future_spend)
    pd.DataFrame({"customer_id": train.customer_id, "fold": folds}).to_csv(OUT / "validation_folds.csv", index=False)
    audit = {"train_rows": len(train), "test_rows": len(test), "feature_count": 18,
             "missing_train": train.isna().sum().to_dict(),
             "missing_test": test.isna().sum().to_dict(),
             "target": train.future_spend.describe(percentiles=[.01,.5,.9,.95,.99]).to_dict(),
             "seed": SEED, "validation": "5-fold shuffled stratification by target decile",
             "sha256": {p.name: sha256(p) for p in [DATA / "analysis_data.csv", DATA / "scoring_data.csv"]}}
    (OUT / "data_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"train": train.shape, "test": test.shape, "folds": np.bincount(folds).tolist()}))


if __name__ == "__main__":
    initialize()
