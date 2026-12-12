# PAC — Customer Spending Prediction

An individual predictive-analysis project for an online retailer. The task is to estimate each customer's spending in the next 12 months from demographic, shopping-history, loyalty and engagement features.

## Results

All figures below are local five-fold out-of-fold validation RMSE in USD.

| Model | RMSE |
| --- | ---: |
| Training-fold mean | 1,708.19 |
| Ridge with engineered features | 950.31 |
| LightGBM Tweedie | 482.65 |
| CatBoost Tweedie, uncapped | 458.66 |
| Final CatBoost Tweedie with a training-derived cap | 457.45 |

The final method averages five fold models. The same validation folds were used for model selection; these figures are local validation scores, not Kaggle leaderboard results.

## Files

- [Best-submission notebook](notebooks/01_Best_Submission_Report.ipynb): written analysis, feature preparation, final-model code, validation and error analysis.
- [Other-experiments notebook](notebooks/02_Other_Experiments.ipynb): baselines, LightGBM and CatBoost alternatives, membership splines, blends and candidate-file recipes.
- [One-slide presentation](presentation/PAC_Presentation.pptx) and [speaking notes](presentation/PAC_Presentation_Speaking_Notes.txt).
- [Modeling source](rf2026/solution/): the original training, inference, validation and packaging scripts.
- [Aggregate results](results_summary/): saved model comparisons, configuration metadata and grouped diagnostics.

Notebook outputs are cleared in this public copy to avoid publishing customer-level rows. The executed course-submission notebooks remain in the local project. Charts and tables can be regenerated with the authorized course data.

## Reproduce

Use Python 3.12. Obtain the two original course files through the course's authorized channel and place them in `rf2026/`:

```text
rf2026/
├── analysis_data.csv
├── scoring_data.csv
├── submission_file_1.csv
└── solution/
```

The labeled file has `customer_id`, 18 predictors and `future_spend`; the scoring file has the same predictors and IDs without the outcome. `submission_file_1.csv` is the organizer's format example. The full packaging command also expects this file and generates the final prediction CSV.

```bash
cd rf2026/solution
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py
```

The notebooks locate `rf2026/` automatically from the project directory. To rerun Notebook 1 without the original saved models, set `RETRAIN_BEST = True`. Notebook 2 recomputes the mean and Ridge baselines by default; its boosting and spline training cells are optional. On macOS, LightGBM may require an OpenMP runtime.

## Data use

The dataset was supplied for this course only. Original data, customer-level outputs, fitted model files and the private handoff ZIP are not published here. The `.gitignore` excludes these generated and course-only artifacts.
