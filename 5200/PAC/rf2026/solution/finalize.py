"""Compare complete OOF runs, choose a small blend, and create deliverables."""
from runtime import bootstrap
bootstrap()

import json
import platform
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from common import CATS, DATA, MODELS, OUT, ROOT, features, get_folds, load_data, rmse, sha256

BLEND_CANDIDATES = ["cat_raw_d6", "cat_tweedie_d5", "lgb_tweedie"]


def main():
    train, test = load_data()
    y = train.future_spend.to_numpy()
    folds = get_folds(y)
    results = {}
    for path in sorted(OUT.glob("*.json")):
        info = json.loads(path.read_text())
        if not isinstance(info, dict) or "rmse" not in info or "name" not in info:
            continue
        name = info["name"]
        archive = OUT / f"{name}.npz"
        if not archive.exists() or name.startswith("final_") or "_seed" in name:
            continue
        a = np.load(archive)
        assert np.array_equal(a["folds"], folds), name
        assert a["oof"].shape == (len(train),) and a["test"].shape == (len(test),), name
        assert np.isfinite(a["oof"]).all() and np.isfinite(a["test"]).all(), name
        assert abs(info["rmse"] - rmse(y, a["oof"])) < 1e-8, name
        results[name] = {**info, "oof": a["oof"], "test": a["test"]}
    assert all(n in results for n in BLEND_CANDIDATES), "Finish the three main candidates before finalizing."

    # Only fifteen coarse, nonnegative weight combinations; no unrestricted stacking.
    blend_trials = []
    for counts in product(range(5), repeat=3):
        if sum(counts) != 4:
            continue
        weights = np.asarray(counts) / 4
        prediction = sum(w * results[n]["oof"] for n, w in zip(BLEND_CANDIDATES, weights))
        blend_trials.append({**dict(zip(BLEND_CANDIDATES, weights)), "rmse": rmse(y, prediction)})
    grid = pd.DataFrame(blend_trials).sort_values("rmse").reset_index(drop=True)
    grid.to_csv(OUT / "blend_comparison.csv", index=False)
    weights = {n: float(grid.iloc[0][n]) for n in BLEND_CANDIDATES if grid.iloc[0][n] > 0}
    oof = sum(w * results[n]["oof"] for n, w in weights.items())
    prediction = sum(w * results[n]["test"] for n, w in weights.items())
    oof, prediction = np.maximum(oof, 0), np.maximum(prediction, 0)
    uncapped_score = rmse(y, oof)
    # Test one data-derived boundary treatment. Each validation row uses only
    # its training fold's maximum, never its own fold's observed labels.
    fold_upper = [float(y[folds != f].max()) for f in range(5)]
    capped_oof = oof.copy()
    for f, upper in enumerate(fold_upper):
        capped_oof[folds == f] = np.minimum(capped_oof[folds == f], upper)
    cap_score = rmse(y, capped_oof)
    use_cap = cap_score < uncapped_score - 0.1
    upper_clip = float(y.max()) if use_cap else None
    pd.DataFrame([{"postprocessing": "nonnegative_only", "oof_rmse": uncapped_score},
                  {"postprocessing": "training_fold_maximum", "oof_rmse": cap_score}]).to_csv(OUT / "postprocessing_comparison.csv", index=False)
    if use_cap:
        oof, prediction = capped_oof, np.minimum(prediction, upper_clip)
    fold_scores = [rmse(y[folds == f], oof[folds == f]) for f in range(5)]
    score = rmse(y, oof)
    selection = {"weights": weights, "oof_rmse": score, "fold_rmse": fold_scores,
                 "fold_std": float(np.std(fold_scores)), "validation_seed": 5200,
                 "validation": "5-fold target-decile-stratified shuffled cross-validation",
                 "test_aggregation": "weighted mean of five-fold model means",
                 "prediction_postprocessing": "nonnegative floor; training-derived upper cap" if use_cap else "nonnegative floor only",
                 "upper_clip": upper_clip, "fold_upper_clip": fold_upper if use_cap else None,
                 "uncapped_oof_rmse": uncapped_score,
                 "weight_search": "15 nonnegative combinations at increments of 0.25",
                 "score_limitation": "OOF scores used for model and weight selection; not an untouched test score."}
    (OUT / "final_selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    np.savez_compressed(OUT / "final_predictions.npz", oof=oof, test=prediction, folds=folds)
    metrics = [{"model": n, "oof_rmse": v["rmse"], "fold_std": v["fold_std"],
                **{f"fold_{i}": s for i, s in enumerate(v["fold_rmse"])}} for n, v in results.items()]
    metrics.append({"model": "final_model", "oof_rmse": score, "fold_std": float(np.std(fold_scores)),
                    **{f"fold_{i}": s for i, s in enumerate(fold_scores)}})
    metrics = pd.DataFrame(metrics).sort_values("oof_rmse")
    metrics.to_csv(OUT / "model_comparison.csv", index=False)
    pd.DataFrame({"customer_id": train.customer_id, "future_spend": y,
                  "oof_prediction": oof, "fold": folds, "residual": y - oof}).to_csv(OUT / "oof_predictions.csv", index=False)
    submission = pd.DataFrame({"customer_id": test.customer_id, "future_spend": prediction})
    submission_path = DATA / "submission_final.csv"
    submission.to_csv(submission_path, index=False, float_format="%.8f")
    reread = pd.read_csv(submission_path, dtype={"customer_id": "string"})
    assert list(reread) == ["customer_id", "future_spend"] and len(reread) == len(test)
    assert reread.customer_id.equals(test.customer_id) and reread.customer_id.is_unique
    assert reread.notna().all().all() and np.isfinite(reread.future_spend).all()
    assert (reread.future_spend >= 0).all()
    assert np.allclose(reread.future_spend, prediction, atol=1e-7, rtol=0)
    audit = json.loads((OUT / "data_audit.json").read_text())
    for name, expected in audit["sha256"].items():
        assert sha256(DATA / name) == expected, f"Original data changed: {name}"

    groups = []
    for column in ["membership_program", "income_missing", "return_rate_missing", "target_decile"]:
        if column == "target_decile":
            values = pd.qcut(train.future_spend.rank(method="first"), 10, labels=False) + 1
        elif column.endswith("_missing"):
            values = train[column.removesuffix("_missing")].isna().astype(str)
        else:
            values = train[column]
        for label in sorted(values.unique()):
            mask = np.asarray(values == label)
            groups.append({"group_type": column, "group": label, "n": int(mask.sum()),
                           "actual_mean": float(y[mask].mean()), "predicted_mean": float(oof[mask].mean()),
                           "rmse": rmse(y[mask], oof[mask]), "bias_prediction_minus_actual": float((oof[mask] - y[mask]).mean())})
    group_df = pd.DataFrame(groups)
    group_df.to_csv(OUT / "group_diagnostics.csv", index=False)

    # Native importance is reported for one model family, without mixing unlike metrics.
    cat_name = min([n for n in results if n.startswith("cat_")], key=lambda n: results[n]["rmse"])
    importance = []
    for f in range(5):
        model = CatBoostRegressor()
        model.load_model(str(MODELS / cat_name / f"fold_{f}.cbm"))
        training_pool = Pool(features(train.loc[folds != f], True), cat_features=CATS)
        importance.append(model.get_feature_importance(training_pool, type="PredictionValuesChange", thread_count=3))
    importance_df = pd.DataFrame({"feature": model.feature_names_, "catboost_prediction_values_change": np.mean(importance, axis=0)})
    importance_df.sort_values("catboost_prediction_values_change", ascending=False).to_csv(OUT / "feature_importance.csv", index=False)

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained")
    selected = ["base_mean", "base_ridge_raw", "base_ridge_engineered", "parametric_spline_exp", "lgb_tweedie", "cat_raw_d6", "cat_tweedie_d5", "final_model"]
    plot_metrics = metrics[metrics.model.isin(selected)].sort_values("oof_rmse", ascending=False)
    labels = {"base_mean": "Mean baseline", "base_ridge_raw": "Ridge", "base_ridge_engineered": "Ridge + features",
              "parametric_spline_exp": "Membership spline", "lgb_tweedie": "LightGBM Tweedie",
              "cat_raw_d6": "CatBoost RMSE", "cat_tweedie_d5": "CatBoost Tweedie", "final_model": "Final model"}
    colors = ["#146b62" if n == "final_model" else "#8aa4b2" for n in plot_metrics.model]
    axes[0].barh([labels[n] for n in plot_metrics.model], plot_metrics.oof_rmse, color=colors)
    axes[0].set(xlabel="5-fold OOF RMSE (USD), lower is better", title="Model comparison")
    axes[0].set_xlim(0, plot_metrics.oof_rmse.max() * 1.18)
    for i, value in enumerate(plot_metrics.oof_rmse):
        axes[0].text(value + 15, i, f"{value:.1f}", va="center", fontsize=9)
    axes[1].hexbin(y, np.maximum(oof, 1), gridsize=45, xscale="log", yscale="log", bins="log", mincnt=1, cmap="Blues")
    axes[1].plot([10, 30000], [10, 30000], color="#b14a40", linewidth=1)
    axes[1].set(xlabel="Actual spend (USD, log scale)", ylabel="OOF prediction (USD, log scale)", title="Validation predictions")
    deciles = group_df[group_df.group_type == "target_decile"]
    axes[2].plot(deciles.group.astype(int), deciles.rmse, marker="o", color="#146b62")
    axes[2].set(xlabel="Actual-spend decile (10 = highest)", ylabel="OOF RMSE (USD)", title="Error by customer spend", xticks=range(1, 11))
    fig.savefig(OUT / "validation_summary.png", dpi=170)
    plt.close(fig)

    reduction = 100 * (1 - score / results["base_mean"]["rmse"])
    rows = "\n".join(f"| {row.model} | {row.oof_rmse:.2f} | {row.fold_std:.2f} |" for row in metrics.itertuples())
    weight_text = ", ".join(f"{n}: {w:.0%}" for n, w in weights.items())
    model_description = (f"The selected model is `{next(iter(weights))}`. Blending with the other candidates did not improve validation RMSE." if len(weights) == 1
                         else f"The final model combines the following components: {weight_text}.")
    boundary_description = (f"Final predictions use a training-derived upper cap of ${upper_clip:,.2f}. During out-of-fold evaluation, each validation fold uses only the maximum target observed in its corresponding training folds. This reduced RMSE from {uncapped_score:.2f} to {score:.2f}. The cap is an empirical postprocessing choice, not a guaranteed boundary in the competition rules, and may underestimate customers whose future spending exceeds it."
                            if use_cap else "Final predictions are floored at zero, with no upper cap.")
    high = group_df[(group_df.group_type == "target_decile") & (group_df.group.astype(str) == "10")].iloc[0]
    importance_names = importance_df.nlargest(8, "catboost_prediction_values_change").feature.tolist()
    report = f"""# Customer Spending Prediction: Final Modeling Report

## Final Result

`submission_final.csv` contains predictions for 10,000 customers, with two columns and no exported index. Customer IDs follow the original scoring-data order. All predictions are finite and nonnegative.

{model_description} Test predictions are averaged across the five fitted fold models. Each fold model was trained on 32,000 rows; collectively, the training folds cover all 40,000 labeled customers. This is a five-model average, rather than a single model retrained on the full dataset.

{boundary_description}

Final pooled out-of-fold (OOF) RMSE: **${score:.2f}**, a **{reduction:.1f}%** reduction relative to the mean baseline. Individual fold RMSE values are {', '.join(f'{v:.2f}' for v in fold_scores)}, with a standard deviation of {np.std(fold_scores):.2f}.

These are local validation results. Model configurations, stopping iterations, blend weights, and postprocessing were selected using validation results, so the reported performance may contain selection optimism. It is not an untouched test-set score or a Kaggle score. The submission has not been uploaded to Kaggle; no public or private leaderboard rank is available.

## Data Checks and Preparation

- The training set contains 40,000 rows and the scoring set contains 10,000 rows, with 18 original predictive features. Customer IDs are unique within each set, do not overlap across sets, and have matching feature schemas.
- In the training set, `income` is missing in 6,466 rows, `return_rate` in 5,177 rows, and `device_type` in 2,025 rows. Missingness indicators are retained, and missing devices are labeled `Unknown`. Numerical imputation and scaling, where required, are fitted within each training fold. The boosting models retain numerical missing values.
- The target mean is $1,108.68, the median is $544.39, and the 99th percentile is $8,586.92. Customers were not removed merely because they had high spending.
- `customer_id` is used for alignment and submission, not as a predictive feature.
- The supplementary dictionary lists `None` as a membership tier, whereas both original CSV files use `Basic` and contain no literal `None` or missing membership values. The project retains the observed `Basic` label without assuming equivalence; see `../data_description.md` for the full dictionary and observed category counts.
- `submission_file_1.csv` is the supplied sample submission and is used only as a format reference, not as test-set ground truth or a source of final predictions.
- Engineered features include purchase frequency multiplied by average order value, orders per observed account month, support tickets per order, recency multiplied by purchase frequency, and selected `log1p` inputs. Frequency multiplied by average order value is a spending-scale proxy: the two source fields have different observation windows, so their product is not treated as exact spending during the previous year.
- SHA-256 hashes of the original training and scoring files match their values before modeling. The original datasets and existing example submission have been preserved.

## Validation and Model Comparison

All candidates use the same shuffled five-fold split, stratified by target decile, with seed 5200 and 8,000 validation rows per fold. Each customer's OOF prediction comes from a model that was not trained on that customer's row. RMSE is calculated on the original dollar scale. Categorical handling preserves the observed CSV labels; the `Basic` versus documented `None` discrepancy is recorded in `../data_description.md`.

| Model | Pooled OOF RMSE (USD) | Standard Deviation Across Folds |
|---|---:|---:|
{rows}

LightGBM configurations using L2, Gamma, Tweedie, and a log-transformed target were first screened on the same validation fold. The two best configurations were then evaluated on all five folds. CatBoost models using RMSE and Tweedie were compared, with a log-target configuration also screened on one fold. Blending was limited to 15 nonnegative weight combinations, in increments of 0.25, across the three main boosting candidates.

An additional stratified 80/20 split with seed 2026 gave the structural spline model an RMSE of 653.20 for its exponential mean prediction, or 652.62 after clipping to its training-set target range. This is a sensitivity check for that structural model only. It does not replace validation of the final boosting model and is not a completely independent test on new data.

Both log-target modeling and direct original-scale fitting were evaluated; a log transformation was not assumed to improve RMSE automatically. Structural variants named `exp_clip` use the target range observed within each training fold. The final boosting model's empirical upper-cap treatment is compared separately in `results/postprocessing_comparison.csv`; the cap is not a boundary promised by the competition rules.

![Validation summary](results/validation_summary.png)

## Error Analysis and Interpretation

For customers in the highest actual-spending decile, OOF RMSE is ${high.rmse:.2f}, actual mean spending is ${high.actual_mean:.2f}, and mean predicted spending is ${high.predicted_mean:.2f}. Membership, missingness, and target-decile diagnostics are available in `results/group_diagnostics.csv`.

The better-performing CatBoost model's leading native feature-importance variables include {', '.join(importance_names)}. Full results are in `results/feature_importance.csv`. These values describe the information used by the model. Correlated and engineered features can share importance, and the results do not establish that changing membership tiers or issuing coupons would cause higher spending.

The task predicts spending over the next 12 months for customers with prior purchases. It does not directly estimate lifetime profit or incremental marketing returns, and it does not automatically generalize to new customers with no purchase history.

## Deliverables and Reproduction

- `../README.md`: Package navigation and submission instructions.
- `../data_description.md`: File descriptions, the supplementary dictionary, and metadata reconciliation.
- `../submission_final.csv`: Final predictions for Kaggle upload.
- `../submission_file_1.csv`: Supplied sample showing the required submission format.
- `results/model_comparison.csv`: Complete five-fold model comparison.
- `results/blend_comparison.csv`: Limited blend-weight comparison.
- `results/postprocessing_comparison.csv`: Validation comparison with and without the empirical upper cap.
- `results/oof_predictions.csv`: Customer-level OOF predictions and residuals.
- `results/group_diagnostics.csv`: Group-level errors and prediction bias.
- `models/`: Saved fitted models.
- `predict.py`: Regenerate the final CSV from saved models without retraining.
- `train.py`: Retrain the main models from the original CSV files and regenerate the main results.

Use Python 3.12. Keep the `solution` directory beside `analysis_data.csv` and `scoring_data.csv`. From the `solution` directory, run:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python train.py
```

To regenerate predictions from the saved models only:

```bash
.venv/bin/python predict.py
```

The additional structural sensitivity checks are implemented in `structure_refinement.py` and recorded under `structure_research/`; they are separate from the main training entry point.

Recorded platform: {platform.system()} {platform.machine()}, Python {platform.python_version()}. On macOS, the required OpenMP library is supplied by scikit-learn in the project environment, without modifying the system installation. The data is used solely for this course competition. Customer data has not been uploaded to an external training service.

Implementation references: [Cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html), [Preventing data leakage](https://scikit-learn.org/stable/common_pitfalls.html), [CatBoost categorical features](https://catboost.ai/docs/en/features/categorical-features), and [CatBoost regression objectives](https://catboost.ai/docs/en/concepts/loss-functions-regression).
"""
    (ROOT / "modeling_report.md").write_text(report, encoding="utf-8")
    manifest = {"selection": selection, "submission_sha256": sha256(submission_path),
                "data_sha256": audit["sha256"], "checks": {"row_count": len(reread), "columns": list(reread),
                "ids_in_test_order": True, "unique_ids": True, "finite_nonnegative": True,
                "original_data_unchanged": True}, "prediction_summary": reread.future_spend.describe().to_dict()}
    (OUT / "submission_checks.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"submission": str(submission_path), "oof_rmse": score, "weights": weights,
                      "fold_rmse": fold_scores, "prediction_summary": manifest["prediction_summary"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
