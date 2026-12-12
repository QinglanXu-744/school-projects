"""Train leakage-safe mean and Ridge baselines on the common five folds.

Run from any directory with the project environment:
    solution/.venv/bin/python solution/baseline_models.py
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

from pathlib import Path
import json
import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from common import CATS, MODELS, features, get_folds, load_data, rmse, save_result


def make_ridge(x, alpha=10.0):
    numeric = [c for c in x.columns if c not in CATS]
    preprocessing = ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("standardize", StandardScaler()),
        ]), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATS),
    ])
    return Pipeline([("preprocessing", preprocessing), ("regressor", Ridge(alpha=alpha))])


def run():
    train, test = load_data()
    y = train.future_spend.to_numpy()
    folds = get_folds(y)
    oof_mean = np.empty(len(y))
    test_mean = np.zeros(len(test))
    for f in range(5):
        tr, va = folds != f, folds == f
        constant = float(y[tr].mean())
        oof_mean[va] = constant
        test_mean += constant / 5
    save_result("base_mean", y, oof_mean, test_mean, folds,
                {"method": "training-fold target mean", "seed": 5200,
                 "target_scale": "original USD", "prediction_floor": 0})

    for engineered in [False, True]:
        name = "base_ridge_engineered" if engineered else "base_ridge_raw"
        x, xt = features(train, engineered), features(test, engineered)
        oof, test_prediction = np.empty(len(y)), np.zeros(len(test))
        model_dir = MODELS / name
        model_dir.mkdir(parents=True, exist_ok=True)
        fold_coefs = []
        for f in range(5):
            tr, va = folds != f, folds == f
            model = make_ridge(x)
            model.fit(x.loc[tr], y[tr])
            oof[va] = np.maximum(model.predict(x.loc[va]), 0)
            test_prediction += np.maximum(model.predict(xt), 0) / 5
            joblib.dump(model, model_dir / f"fold_{f}.joblib")
            fold_coefs.append({
                "fold": f,
                "intercept": float(model.named_steps["regressor"].intercept_),
                "feature_names": list(model.named_steps["preprocessing"].get_feature_names_out()),
                "coefficients": model.named_steps["regressor"].coef_.tolist(),
            })
            print(f"{name} fold={f} rmse={rmse(y[va], oof[va]):.6f}", flush=True)
        (model_dir / "coefficients.json").write_text(json.dumps(fold_coefs, indent=2), encoding="utf-8")
        save_result(name, y, oof, test_prediction, folds, {
            "model": "sklearn Ridge", "alpha": 10.0,
            "engineered_features": engineered, "seed": 5200,
            "feature_names": list(x.columns), "target_scale": "original USD",
            "numeric_preprocessing": "fold-fitted median imputation and StandardScaler",
            "categorical_preprocessing": "fold-fitted one-hot encoding, unknown categories ignored",
            "missingness_indicators": ["income_missing", "return_rate_missing", "device_type_missing"],
            "prediction_floor": 0, "test_prediction": "mean of five clipped fold predictions",
        })


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run()
