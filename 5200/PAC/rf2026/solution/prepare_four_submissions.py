"""Export four distinct, validated competition candidates from saved predictions.

The models were fitted during the earlier comparison. This command exports
their saved five-fold predictions; it does not retrain or upload any model.
"""
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import DATA, OUT, get_folds, load_data, rmse, sha256

OUTPUT = DATA / "submissions_2026_11_19"


def main():
    train, scoring = load_data()
    y = train.future_spend.to_numpy()
    folds = get_folds(y)
    audit = json.loads((OUT / "data_audit.json").read_text())
    for filename, expected in audit["sha256"].items():
        assert sha256(DATA / filename) == expected, f"Source data changed: {filename}"
    previous_final_hash = sha256(DATA / "submission_final.csv")
    previous_final = pd.read_csv(DATA / "submission_final.csv").future_spend.to_numpy()

    sources = {}
    for name in ["cat_raw_d6", "lgb_gamma", "lgb_tweedie", "cat_tweedie_d5"]:
        with np.load(OUT / f"{name}.npz") as archive:
            assert np.array_equal(archive["folds"], folds), name
            assert archive["oof"].shape == (len(train),), name
            assert archive["test"].shape == (len(scoring),), name
            sources[name] = {key: archive[key].copy() for key in ["oof", "test"]}
        for values in sources[name].values():
            assert np.isfinite(values).all() and np.all(values >= 0), name
        expected = json.loads((OUT / f"{name}.json").read_text())["rmse"]
        assert abs(rmse(y, sources[name]["oof"]) - expected) < 1e-8, name

    candidates = [
        {"file": "submission_01_catboost_rmse.csv", "label": "CatBoost, original-scale RMSE objective",
         "weights": {"cat_raw_d6": 1.0}, "cap": False},
        {"file": "submission_02_lightgbm_gamma.csv", "label": "LightGBM, Gamma objective",
         "weights": {"lgb_gamma": 1.0}, "cap": False},
        {"file": "submission_03_lightgbm_tweedie.csv", "label": "LightGBM, Tweedie objective",
         "weights": {"lgb_tweedie": 1.0}, "cap": False},
        {"file": "submission_04_tweedie_blend.csv", "label": "90% CatBoost Tweedie + 10% LightGBM Tweedie",
         "weights": {"cat_tweedie_d5": .9, "lgb_tweedie": .1}, "cap": True},
    ]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    records, rounded_predictions = [], {}
    for candidate in candidates:
        weights = candidate["weights"]
        oof = sum(w * sources[name]["oof"] for name, w in weights.items())
        prediction = sum(w * sources[name]["test"] for name, w in weights.items())
        fold_bounds = None
        if candidate["cap"]:
            fold_bounds = [float(y[folds != f].max()) for f in range(5)]
            for f, bound in enumerate(fold_bounds):
                oof[folds == f] = np.clip(oof[folds == f], 0, bound)
            prediction = np.clip(prediction, 0, float(y.max()))
        oof, prediction = np.maximum(oof, 0), np.maximum(prediction, 0)
        path = OUTPUT / candidate["file"]
        pd.DataFrame({"customer_id": scoring.customer_id, "future_spend": prediction}).to_csv(
            path, index=False, float_format="%.8f")
        reread = pd.read_csv(path, dtype={"customer_id": "string"})
        assert list(reread) == ["customer_id", "future_spend"]
        assert len(reread) == 10000 and reread.customer_id.is_unique
        assert reread.customer_id.equals(scoring.customer_id)
        assert reread.notna().all().all() and np.isfinite(reread.future_spend).all()
        assert reread.future_spend.ge(0).all()
        assert np.allclose(reread.future_spend, prediction, rtol=0, atol=1e-7)
        rounded_predictions[candidate["file"]] = reread.future_spend.to_numpy()
        records.append({
            "filename": candidate["file"], "model": candidate["label"], "weights": weights,
            "local_pooled_oof_rmse_usd": rmse(y, oof),
            "fold_rmse_usd": [rmse(y[folds == f], oof[folds == f]) for f in range(5)],
            "rows": len(reread), "columns": list(reread),
            "prediction_postprocessing": "nonnegative floor and training-derived upper cap" if candidate["cap"] else "nonnegative floor",
            "test_upper_cap": float(y.max()) if candidate["cap"] else None,
            "validation_fold_upper_caps": fold_bounds,
            "source_prediction_sha256": {name: sha256(OUT / f"{name}.npz") for name in weights},
            "csv_sha256": sha256(path),
            "test_rows_different_from_previous_final": int(np.sum(np.abs(reread.future_spend.to_numpy() - previous_final) > 1e-7)),
        })
    differences = []
    for first, second in itertools.combinations(rounded_predictions, 2):
        a, b = rounded_predictions[first], rounded_predictions[second]
        different = int(np.sum(np.abs(a - b) > 1e-7))
        assert different > 0, "Submission candidates must have different predictions."
        differences.append({"first": first, "second": second, "different_rows": different,
                            "mean_absolute_prediction_difference": float(np.mean(np.abs(a - b)))})
    assert all(record["test_rows_different_from_previous_final"] > 0 for record in records)
    assert sha256(DATA / "submission_final.csv") == previous_final_hash
    manifest = {
        "prepared_for_date": "2026-11-19", "language": "English",
        "prepared_files": len(records), "uploaded_by_this_script": False, "retrained_by_this_script": False,
        "course_requirements": {"maximum_submissions_per_day": 4, "minimum_submissions_in_total": 10,
                                "source": "Course project slides PAC.pdf, pages 2 and 12"},
        "validation": "Shared seed-5200 shuffled five-fold split, stratified by target decile",
        "score_note": "Local OOF scores are used for model selection; they are not Kaggle scores.",
        "source_data_sha256": audit["sha256"], "previous_final_sha256": previous_final_hash,
        "previous_final_local_oof_rmse": json.loads((OUT / "final_selection.json").read_text())["oof_rmse"],
        "submissions": records, "pairwise_prediction_differences": differences,
    }
    (OUTPUT / "submission_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    lines = [
        "FOUR SUBMISSION CANDIDATES - NOVEMBER 19, 2026", "",
        "Upload each of the four submission_*.csv files separately to Kaggle.",
        "Do not upload this guide, the JSON manifest, or the complete project ZIP as a prediction file.",
        "Each CSV has exactly customer_id and future_spend, with 10,000 scoring customers in the original order.", "",
        "CANDIDATES AND LOCAL VALIDATION SCORES", "",
    ]
    for record in records:
        lines += [record["filename"], record["model"], f"Local pooled OOF RMSE: {record['local_pooled_oof_rmse_usd']:.2f} USD", ""]
    lines += [
        "The fourth candidate has the lowest local RMSE in this batch. It is a 90/10 blend of two trained model families.",
        "The earlier submission_final.csv is preserved and remains slightly better locally (457.45 versus 457.53).",
        "The four candidates use different predictions. The models were trained previously; this export did not retrain them.",
        "Local scores do not guarantee the same ranking on the public or private leaderboard.", "",
        "COURSE REQUIREMENTS", "",
        "PAC.pdf page 2 allows up to four submissions per day. Page 12 requires at least ten submissions in total,",
        "along with a first submission before the specified date and consistent work on the project.",
        "Four files prepared here do not create four submission records. Uploads must finish successfully on Kaggle.",
        "Check the competition page for today's remaining submission allowance before uploading.", "",
        "The upper cap used for candidate 04 is derived from training targets and is not a guaranteed competition boundary.",
        "submission_manifest.json records model weights, source hashes, validation scores, and file checks.", "",
    ]
    (OUTPUT / "UPLOAD_GUIDE.txt").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"folder": OUTPUT.name, "files": records,
                      "pairwise_differences_verified": True, "previous_final_preserved": True}, indent=2), flush=True)


if __name__ == "__main__":
    main()
