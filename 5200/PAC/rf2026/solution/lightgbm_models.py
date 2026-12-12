"""A small reproducible LightGBM comparison on the shared five folds.

Direct execution automatically locates the OpenMP library bundled by scikit-learn
on macOS; no system package installation is necessary.
"""
import importlib.util
import argparse
import json
import os
from pathlib import Path
import sys

if __name__ == "__main__" and sys.platform == "darwin" and not os.environ.get("PAC_LIBOMP_BOOTSTRAPPED"):
    spec = importlib.util.find_spec("sklearn")
    library_dir = Path(spec.origin).parent / ".dylibs" if spec else None
    if library_dir and (library_dir / "libomp.dylib").exists():
        os.environ["DYLD_LIBRARY_PATH"] = str(library_dir) + os.pathsep + os.environ.get("DYLD_LIBRARY_PATH", "")
        os.environ["PAC_LIBOMP_BOOTSTRAPPED"] = "1"
        os.execv(sys.executable, [sys.executable, *sys.argv])

import numpy as np
import pandas as pd

from common import CATS, MODELS, OUT, SEED, features, get_folds, load_data, rmse, save_result


CONFIGS = {
    "lgb_l2": {"objective": "regression", "num_leaves": 15, "min_child_samples": 40, "reg_lambda": 10.0},
    "lgb_l2_flexible": {"objective": "regression", "num_leaves": 31, "min_child_samples": 35, "reg_lambda": 15.0},
    "lgb_gamma": {"objective": "gamma", "num_leaves": 15, "min_child_samples": 50, "reg_lambda": 10.0},
    "lgb_tweedie": {"objective": "tweedie", "tweedie_variance_power": 1.5, "num_leaves": 15, "min_child_samples": 50, "reg_lambda": 10.0},
    "lgb_log": {"objective": "regression", "num_leaves": 15, "min_child_samples": 60, "reg_lambda": 10.0, "log_target": True},
}

# Fixed categorical schema; no categories are learned across validation folds.
# The supplementary dictionary lists None, but the CSV files contain Basic.
# Preserve that observed label; see ../data_description.md for reconciliation.
# Known levels retain their original alphabetic order. Unknown is appended so
# historical saved models retain the same category codes for all known values.
CATEGORY_LEVELS = {
    "gender": ["Female", "Male", "Non-binary", "Unknown"],
    "region": ["Midwest", "Northeast", "South", "West", "Unknown"],
    "preferred_category": ["Apparel", "Beauty", "Electronics", "Home", "Sports", "Unknown"],
    "device_type": ["Desktop", "Mobile", "Tablet", "Unknown"],
    "membership_program": ["Basic", "Gold", "Platinum", "Silver", "Unknown"],
    "newsletter_subscriber": ["No", "Yes", "Unknown"],
}


def lightgbm_module():
    # Delay native-library loading so importing helpers never restarts callers.
    import lightgbm
    return lightgbm


def prepare():
    train, test = load_data()
    x, xt = features(train, True), features(test, True)
    for col in CATS:
        levels = CATEGORY_LEVELS[col]
        dtype = pd.CategoricalDtype(levels)
        x[col] = x[col].where(x[col].isin(levels), "Unknown")
        xt[col] = xt[col].where(xt[col].isin(levels), "Unknown")
        x[col], xt[col] = x[col].astype(dtype), xt[col].astype(dtype)
    # Membership-dependent effects were suggested by exploratory data analysis.
    for tier in ["Basic", "Silver", "Gold", "Platinum"]:
        for col in ["recency_days", "purchase_frequency", "average_order_value"]:
            x[f"{tier}_{col}"] = x[col] * (x.membership_program == tier)
            xt[f"{tier}_{col}"] = xt[col] * (xt.membership_program == tier)
    return train, test, x, xt


def fit_one(x, y, xt, folds, name, fold, n_estimators=4000):
    lgb = lightgbm_module()
    params = CONFIGS[name].copy()
    log_target = params.pop("log_target", False)
    tr, va = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
    model = lgb.LGBMRegressor(n_estimators=n_estimators, learning_rate=0.035,
                             max_bin=127, colsample_bytree=1.0, subsample=1.0,
                             random_state=SEED + fold, n_jobs=3,
                             verbosity=-1, metric="None", deterministic=True,
                             force_col_wise=True, **params)
    if log_target:
        target = np.log1p(y)

        def metric(yt, yp):
            return "raw_rmse", rmse(np.expm1(yt), np.expm1(np.clip(yp, -10, 15))), False
    else:
        target = y

        def metric(yt, yp):
            return "raw_rmse", rmse(yt, yp), False

    model.fit(x.iloc[tr], target[tr], eval_set=[(x.iloc[va], target[va])],
              eval_metric=metric, callbacks=[lgb.early_stopping(220, verbose=False)])
    pv, pt = model.predict(x.iloc[va]), model.predict(xt)
    correction = 1.0
    if log_target:
        ptr = np.expm1(model.predict(x.iloc[tr]))
        # Learn a multiplicative original-dollar correction on training rows only.
        correction = float(np.dot(y[tr], ptr) / np.dot(ptr, ptr))
        pv, pt = np.expm1(pv) * correction, np.expm1(pt) * correction
    print(json.dumps({"model": name, "fold": fold, "rmse": rmse(y[va], pv),
                      "iterations": model.best_iteration_, "correction": correction}), flush=True)
    return va, pv, pt, model, correction


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train, test, x, xt = prepare()
    y = train.future_spend.to_numpy()
    folds = get_folds(y)
    cache = {}
    screen = []
    for name in CONFIGS:
        result = fit_one(x, y, xt, folds, name, 0)
        cache[name] = result
        score = rmse(y[result[0]], result[1])
        screen.append({"name": name, "fold0_rmse": score, "iterations": result[3].best_iteration_})
    screen.sort(key=lambda item: item["fold0_rmse"])
    (OUT / "lgb_screen.json").write_text(json.dumps(screen, indent=2), encoding="utf-8")
    # Promote only the top two screening configurations to the complete comparison.
    for item in screen[:2]:
        name = item["name"]
        folder = MODELS / name
        folder.mkdir(parents=True, exist_ok=True)
        oof, prediction = np.zeros(len(y)), np.zeros(len(test))
        metadata = {"config": CONFIGS[name], "folds": [], "screened_on_fold": 0,
                    "screening_candidates": list(CONFIGS), "test_aggregation": "mean of five folds"}
        for fold in range(5):
            result = cache[name] if fold == 0 else fit_one(x, y, xt, folds, name, fold)
            va, pv, pt, model, correction = result
            oof[va], prediction = pv, prediction + pt / 5
            model.booster_.save_model(str(folder / f"fold_{fold}.txt"))
            metadata["folds"].append({"fold": fold, "iterations": model.best_iteration_, "correction": correction})
        (folder / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        save_result(name, y, oof, prediction, folds, metadata)


def predict_saved(name):
    """Return customer_id and predictions from the five persisted fold models.

    On macOS, invoke the standalone --predict CLI to set the native-library
    environment without changing or restarting a calling Python process.
    """
    lgb = lightgbm_module()
    _, test, _, xt = prepare()
    folder = MODELS / name
    metadata = json.loads((folder / "metadata.json").read_text())
    prediction = np.zeros(len(test))
    for item in metadata["folds"]:
        booster = lgb.Booster(model_file=str(folder / f"fold_{item['fold']}.txt"))
        fold_prediction = booster.predict(xt, num_threads=3)
        if metadata["config"].get("log_target"):
            fold_prediction = np.expm1(fold_prediction) * item["correction"]
        prediction += fold_prediction / len(metadata["folds"])
    assert np.isfinite(prediction).all()
    return pd.DataFrame({"customer_id": test.customer_id, "future_spend": np.maximum(prediction, 0)})


def verify_saved():
    for name in ["lgb_tweedie", "lgb_gamma"]:
        folder = MODELS / name
        if not (folder / "metadata.json").exists():
            continue
        prediction = predict_saved(name).future_spend.to_numpy()
        saved = np.load(OUT / f"{name}.npz")["test"]
        assert np.allclose(prediction, saved, rtol=1e-11, atol=1e-8)
        print(json.dumps({"name": name, "saved_model_test_prediction_max_abs_diff": float(np.max(np.abs(prediction-saved)))}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument("--verify", action="store_true", help="Verify reloaded model predictions against saved arrays")
    operation.add_argument("--predict", metavar="NAME", help="Predict with a saved five-fold model, e.g. lgb_tweedie")
    parser.add_argument("--output", type=Path, help="CSV path for --predict")
    args = parser.parse_args()
    if args.output is not None and not args.predict:
        parser.error("--output requires --predict")
    if args.verify:
        verify_saved()
    elif args.predict:
        output = args.output or OUT / f"{args.predict}_reloaded_submission.csv"
        output.parent.mkdir(parents=True, exist_ok=True)
        submission = predict_saved(args.predict)
        submission.to_csv(output, index=False)
        print(json.dumps({"model": args.predict, "output": str(output), "rows": len(submission)}))
    else:
        main()
