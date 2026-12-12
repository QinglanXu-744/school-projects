"""CatBoost candidates evaluated on the shared five validation folds."""
import argparse
import json
import time

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from common import CATS, MODELS, OUT, SEED, features, get_folds, load_data, rmse, save_result

CONFIGS = {
    "cat_raw_d6": dict(depth=6, iterations=2400, learning_rate=.035, l2_leaf_reg=8, mode="raw", engineered=True),
    "cat_log_d5": dict(depth=5, iterations=2800, learning_rate=.035, l2_leaf_reg=10, mode="log", engineered=True),
    "cat_raw_d4": dict(depth=4, iterations=3200, learning_rate=.035, l2_leaf_reg=12, mode="raw", engineered=True),
    "cat_tweedie_d5": dict(depth=5, iterations=3400, learning_rate=.035, l2_leaf_reg=4, mode="tweedie", engineered=True),
}


def run(name, only_fold=None, seed=SEED):
    train, test = load_data()
    y = train.future_spend.to_numpy()
    config = CONFIGS[name].copy()
    mode, engineered = config.pop("mode"), config.pop("engineered")
    x, xt = features(train, engineered), features(test, engineered)
    folds = get_folds(y, seed)
    oof, pred = np.full(len(y), np.nan), np.zeros(len(test))
    metadata = {"config": config, "mode": mode, "engineered": engineered,
                "seed": seed, "categorical_features": CATS, "folds": []}
    result_name = name if seed == SEED else f"{name}_seed{seed}"
    folder = MODELS / result_name
    folder.mkdir(parents=True, exist_ok=True)
    start = time.time()
    for f in range(5):
        if only_fold is not None and f != only_fold:
            continue
        tr, va = np.where(folds != f)[0], np.where(folds == f)[0]
        loss = "Tweedie:variance_power=1.5" if mode == "tweedie" else "RMSE"
        model = CatBoostRegressor(**config, loss_function=loss, eval_metric=loss,
                                  random_seed=seed + f, thread_count=3,
                                  allow_writing_files=False, verbose=False)
        target = np.log(y) if mode == "log" else (y / 1000 if mode == "tweedie" else y)
        model.fit(x.iloc[tr], target[tr], cat_features=CATS,
                  eval_set=(x.iloc[va], target[va]), early_stopping_rounds=180)
        selected_trees = model.tree_count_
        if mode == "tweedie":
            # The log-link training objective differs from RMSE. Choose the
            # stopping point using validation predictions in original dollars.
            best_score = float("inf")
            for j, stage in enumerate(model.staged_predict(x.iloc[va], prediction_type="Exponent", eval_period=100, thread_count=3)):
                trees = min((j + 1) * 100, model.tree_count_)
                score = rmse(y[va], stage * 1000)
                if score < best_score:
                    best_score, selected_trees = score, trees
            model.shrink(selected_trees)
        valid_prediction = model.predict(x.iloc[va], thread_count=3)
        test_prediction = model.predict(xt, thread_count=3)
        calibration = 1.0
        if mode == "log":
            # Estimate the retransformation factor on training rows only.
            # The structural model independently compares fold-only alternatives.
            fitted = model.predict(x.iloc[tr])
            calibration = float(np.mean(np.exp(np.clip(np.log(y[tr]) - fitted, -10, 10))))
            valid_prediction = np.exp(np.clip(valid_prediction, -10, 15)) * calibration
            test_prediction = np.exp(np.clip(test_prediction, -10, 15)) * calibration
        elif mode == "tweedie":
            valid_prediction *= 1000
            test_prediction *= 1000
        oof[va] = np.maximum(valid_prediction, 0)
        pred += np.maximum(test_prediction, 0) / 5
        model.save_model(str(folder / f"fold_{f}.cbm"))
        detail = {"fold": f, "rmse": rmse(y[va], oof[va]),
                  "best_iteration": int(model.get_best_iteration()), "selected_trees": selected_trees,
                  "calibration": calibration}
        metadata["folds"].append(detail)
        print(name, json.dumps(detail), "seconds", round(time.time() - start, 1), flush=True)
    if only_fold is None:
        metadata["elapsed_seconds"] = time.time() - start
        return save_result(result_name, y, oof, pred, folds, metadata)
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["cat_raw_d6", "cat_log_d5"])
    parser.add_argument("--fold", type=int)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    for name in args.models:
        run(name, args.fold, args.seed)
