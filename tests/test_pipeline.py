import copy
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from main import load_config, main, run_predict, run_train
from src.data_preparation import (
    build_preprocessor,
    clean_hotel_data,
    load_raw_data,
    split_features_target,
)


@pytest.fixture
def project_config():
    """Load project YAML configuration."""
    return load_config("config.yaml")


@pytest.fixture
def sample_hotel_df():
    """Create synthetic hotel booking records matching all spreadsheet anomalies."""
    rows = []
    patterns = [
        (94113, 0, "Changi", "November", "June", 25, "June", 27, "Singapore", "Yes", "Single", "SGD$ 492.00", "Website", 1, 0),
        (109456, 1, "Changi", "January", "June", 27, "June", 28, "China", "Yes", None, "USD$ 658.00", "Email", 2, 1),
        (108345, 1, "Changi", "March", "June", 9, "June", 10, "China", "Yes", "King", "SGD$ 867.00", "Website", "one", 2),
        (28009, 0, "Changi", "June", "July", 30, "July", 31, "Japan", "Yes", "King", None, "Agent", "two", 2),
    ]
    for batch in range(5):
        for idx, p in enumerate(patterns):
            base_id = next(iter(p))
            # Duplicate ID on batch=0, idx=3 to verify deduplication
            bid = base_id * 10 + batch if not (batch == 0 and idx == 3) else 941130
            rows.append([bid] + list(p[1:]))

    columns = [
        "booking_id", "no_show", "branch", "booking_month", "arrival_month",
        "arrival_day", "checkout_month", "checkout_day", "country", "first_time",
        "room", "price", "platform", "num_adults", "num_children",
    ]
    return pd.DataFrame(rows, columns=columns)


def test_clean_hotel_data_currency_and_word_numbers(sample_hotel_df, project_config):
    """Verify deduplication, SGD/USD currency parsing, word-number cleaning, and engineered features."""
    cleaned, booking_ids = clean_hotel_data(sample_hotel_df, project_config, is_training=True)

    assert len(cleaned) == 19, "Expected 19 unique bookings after removing 1 duplicate ID"
    assert len(booking_ids) == 19
    assert (cleaned["num_adults"].dropna() >= 1).all(), "Word numbers ('one', 'two') must convert to numeric"
    # Verify USD$ 658.00 converted to SGD (658 * 1.35 = 888.3)
    assert np.isclose(cleaned.loc[1, "price_sgd"], 888.3)
    assert {"lead_time_months", "stay_duration_days", "total_guests", "price_per_person", "branch_x_platform"}.issubset(cleaned.columns)


def test_preprocessor_transforms_cleanly(sample_hotel_df, project_config):
    """Verify leak-free preprocessor imputes missing prices/rooms and outputs zero NaNs."""
    cleaned, _ = clean_hotel_data(sample_hotel_df, project_config, is_training=True)
    X, _ = split_features_target(cleaned, "no_show")
    preprocessor = build_preprocessor(project_config)
    X_transformed = preprocessor.fit_transform(X)

    assert len(X_transformed) == 19
    assert not np.isnan(X_transformed).any()


def test_negative_cases_missing_file_schema_and_model(tmp_path, sample_hotel_df, project_config):
    """Verify defensive exceptions on missing data, missing columns, and missing trained model."""
    with pytest.raises(FileNotFoundError):
        load_raw_data(tmp_path / "missing.csv")

    broken = sample_hotel_df.drop(columns=["price"])
    with pytest.raises(ValueError, match="missing required schema columns"):
        clean_hotel_data(broken, project_config, is_training=True)

    cfg = copy.deepcopy(project_config)
    cfg["paths"]["model_output"] = str(tmp_path / "nonexistent_model.joblib")
    unlabeled = tmp_path / "in.csv"
    sample_hotel_df.drop(columns=["no_show"]).to_csv(unlabeled, index=False)
    with pytest.raises(FileNotFoundError, match="Trained model not found"):
        run_predict(cfg, unlabeled, tmp_path / "out.csv")


def test_end_to_end_train_predict_and_cli(tmp_path, sample_hotel_df, project_config):
    """Verify full classification train -> predict lifecycle, artifact contents, and CLI return codes."""
    raw_csv = tmp_path / "bookings.csv"
    sample_hotel_df.to_csv(raw_csv, index=False)

    cfg = copy.deepcopy(project_config)
    cfg["paths"]["raw_data"] = str(raw_csv)
    cfg["paths"]["processed_data"] = str(tmp_path / "processed.csv")
    cfg["paths"]["model_output"] = str(tmp_path / "model.joblib")
    cfg["paths"]["preprocessor_output"] = str(tmp_path / "prep.joblib")
    cfg["paths"]["metrics_output"] = str(tmp_path / "metrics.json")
    cfg["paths"]["reports_dir"] = str(tmp_path / "reports")
    cfg["paths"]["logs_dir"] = str(tmp_path / "logs")
    cfg["training"]["cv_folds"] = 2
    for m_name in cfg["models"]:
        cfg["models"][m_name]["enabled"] = m_name in {"DummyBaseline", "LogisticRegression"}

    summary = run_train(cfg)
    assert summary["selected_best_model"] == "LogisticRegression"
    assert (tmp_path / "metrics.json").exists()
    assert (tmp_path / "reports" / "experiment_history.csv").exists()
    assert Path(summary["split_manifest"]).exists()

    with open(tmp_path / "metrics.json", "r", encoding="utf-8") as mf:
        saved_metrics = json.load(mf)
    assert "LogisticRegression" in saved_metrics["model_comparisons"]

    unlabeled = tmp_path / "unlabeled.csv"
    sample_hotel_df.drop(columns=["no_show"]).to_csv(unlabeled, index=False)
    out_csv = tmp_path / "preds.csv"

    preds_df = run_predict(cfg, unlabeled, out_csv)
    assert len(preds_df) == 19
    assert {"booking_id", "Predicted_No_Show", "No_Show_Probability", "Policy_Action"}.issubset(preds_df.columns)

    exit_code = main(["--mode", "train", "--config", str(tmp_path / "missing_cfg.yaml")])
    assert exit_code == 1
