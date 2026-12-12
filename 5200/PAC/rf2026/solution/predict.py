"""Regenerate submission_final.csv using the saved models, without retraining."""
from runtime import bootstrap
bootstrap()

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from common import DATA, MODELS, OUT, features, load_data


def predict_component(name):
    train, test = load_data()
    if name.startswith("lgb_"):
        from lightgbm_models import predict_saved
        result = predict_saved(name)
        assert result.customer_id.equals(test.customer_id)
        return result.future_spend.to_numpy()
    if name.startswith("cat_"):
        details = json.loads((OUT / f"{name}.json").read_text())["metadata"]
        xt = features(test, details["engineered"])
        prediction = np.zeros(len(test))
        for item in details["folds"]:
            model = CatBoostRegressor()
            model.load_model(str(MODELS / name / f"fold_{item['fold']}.cbm"))
            p = model.predict(xt, thread_count=3)
            if details["mode"] == "tweedie":
                p *= 1000
            elif details["mode"] == "log":
                p = np.exp(np.clip(p, -10, 15)) * item["calibration"]
            prediction += np.maximum(p, 0) / 5
        return prediction
    raise ValueError(f"Unsupported final component: {name}")


def main(output=None):
    _, test = load_data()
    selection = json.loads((OUT / "final_selection.json").read_text())
    prediction = np.zeros(len(test))
    for name, weight in selection["weights"].items():
        component = predict_component(name)
        cached = np.load(OUT / f"{name}.npz")["test"]
        assert np.allclose(component, cached, rtol=1e-10, atol=1e-7), name
        prediction += weight * component
    prediction = np.maximum(prediction, 0)
    if selection.get("upper_clip") is not None:
        prediction = np.minimum(prediction, selection["upper_clip"])
    saved_final = np.load(OUT / "final_predictions.npz")["test"]
    assert np.allclose(prediction, saved_final, rtol=1e-10, atol=1e-7)
    assert len(prediction) == 10000 and np.isfinite(prediction).all()
    output = Path(output) if output else DATA / "submission_final.csv"
    pd.DataFrame({"customer_id": test.customer_id, "future_spend": prediction}).to_csv(output, index=False, float_format="%.8f")
    print(json.dumps({"output": str(output), "rows": len(test), "saved_model_max_abs_diff": float(np.max(np.abs(prediction - saved_final)))}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    main(args.output)
