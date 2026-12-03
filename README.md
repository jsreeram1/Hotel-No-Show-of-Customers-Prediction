# Hotel Booking No-Show Prediction

## 1. Project Overview & Business Objective
Last-minute booking cancellations and customer **No-Shows (`no_show = 1`)** cause significant revenue loss, unutilized room inventory, and staffing inefficiencies for hotel chains. Predicting No-Show probability at booking time enables hotel management to formulate targeted, data-driven policies—such as requiring upfront deposits, sending automated confirmation reminders, or calibrating overbooking buffers.

This repository provides a modular, reproducible, configuration-driven machine learning pipeline that:
1. Validates configuration structure and input data schemas (`119,391` raw records -> `119,390` valid bookings).
2. Normalizes mixed currency strings (`SGD$` and `USD$`), converts word-number strings (`"one"`, `"two"`), handles missing fields cleanly inside cross-validation folds, and engineers temporal, financial, and interaction features.
3. Benchmarks **4 distinct classifiers** (`LogisticRegression`, `RandomForest`, `GradientBoosting`, `HistGradientBoosting`) against a naive `DummyBaseline` using **5-Fold Stratified Cross-Validation** (`GridSearchCV`).
4. Saves full experiment traceability artifacts (`split_indices_<UTC>.json`, `logs/pipeline_<UTC>.log`, `reports/experiment_history.csv`, diagnostic ROC/PR & Confusion Matrix plots) and provides a CLI for batch booking risk scoring.

## 2. Repository Structure

    hotel_noshow_prediction/
    ├── config.yaml                          # Centralized paths, logging, USD->SGD rate, word maps, & model grids
    ├── main.py                              # CLI entry point supporting --mode train and --mode predict
    ├── requirements.txt                     # Pinned core runtime dependencies
    ├── requirements-dev.txt                 # Development, EDA, testing, & linting dependencies
    ├── README.md                            # Project documentation, schema, EDA findings, & benchmark results
    ├── data/
    │   ├── hotel_bookings.csv               # Raw hotel booking dataset (119,391 rows, 15 columns)
    │   └── processed_hotel_bookings.csv     # Cleaned & feature-engineered dataset generated during training
    ├── logs/
    │   └── pipeline_<UTC>.log               # Timestamped execution logs for runtime auditability
    ├── models/
    │   ├── best_noshow_model.joblib         # Serialized winning classification pipeline (HistGradientBoosting)
    │   ├── fitted_preprocessor.joblib       # Standalone fitted ColumnTransformer artifact
    │   ├── split_indices_<UTC>.json         # Exact train/test booking IDs for partition reproducibility
    │   └── evaluation_metrics.json          # Cross-validation & holdout test metrics across all models
    ├── reports/
    │   ├── latest_roc_pr_curves.png         # Comparative ROC & Precision-Recall curves across all models
    │   ├── latest_confusion_matrix.png      # Holdout confusion matrix heatmap for HistGradientBoosting
    │   ├── experiment_history.csv           # Cumulative cross-run experiment comparison table
    │   └── config_snapshot_<UTC>.yaml       # Exact YAML configuration snapshot saved per training run
    ├── notebooks/
    │   └── eda.ipynb                        # EDA: 20% sample check, Chi-Square tests, IQR audit, VIF, & RF probe
    ├── src/
    │   ├── __init__.py
    │   ├── data_preparation.py              # Config/schema validation, currency/word parsing, & feature engineering
    │   └── model_training.py                # Stratified GridSearchCV tuning, visual diagnostics, & artifact saving
    └── tests/
        └── test_pipeline.py                 # Automated pytest suite (unit, negative-case, CLI, & E2E tests)

## 3. Input Dataset Schema & Feature Engineering
Input validation (`validate_schema()`) enforces the presence of all required columns prior to preprocessing:

| Category | Attributes | Handling & Domain Role |
| :--- | :--- | :--- |
| **Target** | `no_show` | Binary indicator (`0 = Show`, `1 = No-Show`). `1` row with `NaN` target is dropped during training (`119,390` valid records). |
| **Identifiers & Raw Dates** | `booking_id`, `booking_month`, `arrival_month`, `checkout_month`, `price` | `booking_id` used for deduplication and prediction tracking; raw month names and unparsed currency strings are dropped after feature extraction. |
| **Numeric & Stay Dates** | `arrival_day`, `checkout_day`, `num_adults`, `num_children` | Word-numbers (`"one"` -> `1`, `"two"` -> `2`) coerced to numeric; missing numeric fields median-imputed inside CV folds. |
| **Categorical Context** | `branch`, `country`, `first_time`, `room`, `platform` | Missing `room` (`18.10%`) imputed as `"unknown"`; rare `country` categories grouped via `OneHotEncoder(min_frequency=20, handle_unknown="ignore")`. |
| **Engineered Features (`8`)** | `price_sgd`, `price_currency`, `arrival_month_num`, `lead_time_months`, `stay_duration_days`, `total_guests`, `price_per_person`, `branch_x_platform` | Mixed `SGD$` / `USD$` strings standardized to `price_sgd` (`1 USD = 1.35 SGD`); booking horizon (`lead_time_months`); stay length (`stay_duration_days`); party size (`total_guests`); normalized guest rate (`price_per_person`); and joint `branch_x_platform` interaction. |

## 4. Exploratory Data Analysis & Statistical Findings

Key empirical findings verified in `notebooks/eda.ipynb`:
1. **Sampling & Target Imbalance (`1.70 : 1` Ratio)**:
   * A reproducible `20%` random working sample (`23,878` rows, `random_state=42`) closely mirrors the full dataset's No-Show base rate (`36.47%` vs. `37.04%`), validating representativeness for rapid exploratory diagnostics.
   * Across all `119,390` valid bookings, **`62.96%` (`75,166`) are Shows (`0`)** and **`37.04%` (`44,224`) are No-Shows (`1`)** (`1.70 : 1` majority-to-minority ratio). Consequently, all classifiers use stratified splitting, `class_weight="balanced"`, and **ROC-AUC / PR-AUC / No-Show Recall** rather than raw accuracy alone.
2. **Missing Data & Outlier Retention**:
   * Missing values in `price` (`24,882` rows / `20.84%`) and `room` (`21,613` rows / `18.10%`) are **retained** and imputed inside cross-validation folds so live inference handles incomplete bookings smoothly.
   * High-price reservations (`price_sgd > 1,269.37 SGD`, `22.65%` above the `1.5 * IQR` fence) reflect multi-night and `President Suite` bookings rather than data errors and are retained.
3. **Hypothesis Testing (`Chi-Square`) & Non-Linear Dynamics**:
   * **Significant Associations (`p < 0.0001`)**: `branch` (`chi2 = 2,224.92, p < 1e-16`, Orchard `~42%` vs. Changi `~28%` No-Show rate), `first_time` (`chi2 = 857.41, p = 1.78e-188`), `room` (`chi2 = 469.75, p = 2.33e-100`), and `branch_x_platform` (`chi2 = 2,232.05, p < 1e-16`).
   * **Null Finding**: Standalone `platform` shows no statistically significant independent association with `no_show` (`chi2 = 5.38, p = 0.1459`), staying flat at `~37%` across Website, Agent, Email, and Phone.
   * **Non-Linear Lead-Time Curve**: `lead_time_months` exhibits a pronounced **U-shaped relationship**—No-Show rates peak at `0–1` months (`~41.5%`), dip at `3–5` months (`~32–33%`), and rise again at `8–11` months (`~39–40%`).
4. **Multicollinearity (`VIF`) & Random Forest Feature Ranking**:
   * Exact linear combinations (`total_guests = num_adults + num_children`) produce `VIF > 10` (`total_guests = 27,202.18`), whereas `price_sgd` (`1.90`) and `lead_time_months` (`1.00`) have low collinearity (`VIF < 5`).
   * A Random Forest probe ranks **`country_china` (`0.3942`)**, **`price_sgd` (`0.0753`)**, **`lead_time_months` (`0.0728`)**, **`branch_orchard` (`0.0593`)**, **`first_time_yes` (`0.0508`)**, and **`price_per_person` (`0.0452`)** as the top predictive features.

## 5. Model Comparison & Benchmark Results

All models were trained and evaluated using an **80/20 stratified train-test split** (`95,512` train / `23,878` holdout test bookings) and **5-Fold Stratified Cross-Validation** (`GridSearchCV`, `random_state=42`, operating threshold = `0.50`):

| Model | 5-Fold CV ROC-AUC | Holdout Test ROC-AUC | Holdout Test PR-AUC | Holdout Test F1 (No-Show) | No-Show Recall (Class `1`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **HistGradientBoosting (Selected)** | **0.7891** | **0.7960** | **0.7162** | **0.6495** | **0.6533** |
| **Random Forest** | 0.7822 | 0.7878 | 0.7030 | 0.6378 | 0.6179 |
| **Gradient Boosting** | 0.7812 | 0.7871 | 0.6977 | 0.6127 | 0.5419 |
| **Logistic Regression** | 0.7400 | 0.7473 | 0.6199 | 0.6182 | 0.6523 |
| **Dummy Baseline (`most_frequent`)** | 0.5000 | 0.5000 | 0.3704 | 0.0000 | 0.0000 |

### Key Analytical Takeaways
1. **Substantial Improvement Over Naive Baseline**: All trained models outperform `DummyBaseline` (`0.5000` ROC-AUC, `0.3704` PR-AUC, `0.0000` No-Show Recall), with **`HistGradientBoosting` increasing PR-AUC by `+0.3458`** (`0.3704` -> `0.7162`) and capturing **`65.33%` of all No-Shows** at the default `0.50` threshold.
2. **Non-Linearity Advantage**: Tree-based ensembles (`HistGradientBoosting`, `RandomForest`, `GradientBoosting`) outperform linear `LogisticRegression` (`0.7473` Test ROC-AUC) by **~4–5 percentage points in ROC-AUC** and **~8–10 points in PR-AUC**, confirming the importance of capturing non-linear U-shaped `lead_time_months` patterns and multi-feature interactions (`branch`, `country`, `price_sgd`, `first_time`).
3. **Production Model Selection (`HistGradientBoosting`)**: Selected as the production artifact (`models/best_noshow_model.joblib`) for achieving the highest **CV ROC-AUC (`0.7891`)**, **Test ROC-AUC (`0.7960`)**, **PR-AUC (`0.7162`)**, **F1-Score (`0.6495`)**, and **No-Show Recall (`0.6533`)**, while training **~11x faster** (`2m 20s` vs. `25m 05s` for standard `GradientBoostingClassifier`) on `119,390` records.

## 6. Setup, Reproducibility & Usage

### Environment & Dependencies
* **Python**: `3.11+` (tested on `Python 3.11.17` in `prj2env`)
* Global random seeds (`random`, `numpy`) and estimator seeds are pinned via `training.random_state: 42` in `config.yaml`.

Create and activate Conda environment, then install dependencies:

    conda create -n prj2env python=3.11.17 -y
    conda activate prj2env

    # Install core runtime dependencies only:
    pip install -r requirements.txt

    # Or install full development, EDA, testing, and linting dependencies:
    pip install -r requirements-dev.txt

### Code Quality Checks & Automated Tests

    black --check src tests main.py
    flake8 src tests main.py --max-line-length=120
    python -m pytest -v

### Train & Evaluate Models

    python main.py --mode train --config config.yaml

*Generates `models/best_noshow_model.joblib`, `models/fitted_preprocessor.joblib`, `models/split_indices_<UTC>.json`, `models/evaluation_metrics.json`, `reports/experiment_history.csv`, ROC/PR & Confusion Matrix plots in `reports/`, and execution logs in `logs/`.*

### Generate No-Show Risk Predictions & Policy Actions on New Bookings

    python main.py --mode predict --input data/new_bookings.csv --output data/predictions.csv

*Produces `booking_id`, `Predicted_No_Show` (`0`/`1`), `No_Show_Probability`, and actionable `Policy_Action` tiers:*
* **`Probability >= 0.70`**: `High Risk: Require Deposit / Overbook Buffer`
* **`0.50 <= Probability < 0.70`**: `Moderate Risk: Send Automated Confirmation Reminder`
* **`Probability < 0.50`**: `Low Risk: Standard Check-In`

## 7. Policy Recommendations & Limitations
* **Targeted Deposit & Reminder Policy**: Because **Orchard** bookings (`~42%` No-Show rate), short (`0–1` month) or extended (`8–11` month) lead times, and specific international segments exhibit elevated No-Show risk, the hotel chain can apply non-refundable deposits or cancellation fees selectively to `High Risk (>= 0.70)` bookings while sending automated SMS/email confirmations to `Moderate Risk (0.50–0.70)` guests—minimizing friction for low-risk repeat guests.
* **Dataset Limitations & Future Work**: Booking and arrival dates are recorded without explicit calendar years or day-of-week metadata, and historical cancellation counts per guest are absent. Incorporating exact calendar timestamps and guest cancellation history would further improve predictive precision.
