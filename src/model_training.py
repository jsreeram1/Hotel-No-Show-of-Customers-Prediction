import csv
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
import yaml

from src.data_preparation import build_preprocessor

logger = logging.getLogger(__name__)


def build_classifier_registry(random_state: int) -> dict[str, Any]:
    """Return mapping of supported model names to instantiated scikit-learn classifiers."""
    return {
        "DummyBaseline": DummyClassifier(),
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state),
        "RandomForest": RandomForestClassifier(class_weight="balanced", random_state=random_state, n_jobs=-1),
        "GradientBoosting": GradientBoostingClassifier(random_state=random_state),
        "HistGradientBoosting": HistGradientBoostingClassifier(class_weight="balanced", random_state=random_state),
    }


def _tune_and_score_model(
    base_clf: Any,
    model_cfg: dict,
    base_preprocessor: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv: StratifiedKFold,
    primary_metric: str,
    threshold: float,
) -> tuple[Any, np.ndarray, np.ndarray, dict]:
    """Tune a single classifier via GridSearchCV and compute holdout metrics."""
    pipeline = Pipeline(steps=[
        ("preprocessor", clone(base_preprocessor)),
        ("classifier", base_clf),
    ])
    grid = GridSearchCV(
        estimator=pipeline,
        param_grid=model_cfg.get("params", {}),
        scoring=primary_metric,
        cv=cv,
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)

    best_est = grid.best_estimator_
    y_prob = best_est.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    metrics = {
        "best_params": grid.best_params_,
        "cv_roc_auc": round(float(grid.best_score_), 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "test_pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
        "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "test_f1_noshow": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "test_precision_noshow": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "test_recall_noshow": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "classification_threshold": threshold,
        "classification_report": classification_report(y_test, y_pred, output_dict=True, zero_division=0),
    }
    return best_est, y_prob, y_pred, metrics


def save_evaluation_plots(
    y_test: pd.Series,
    model_curves: dict[str, tuple],
    best_model_name: str,
    best_y_pred: np.ndarray,
    reports_dir: Path,
    timestamp: str,
) -> None:
    """Save comparative ROC & PR curves and best-model Confusion Matrix heatmap."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(14, 5))
    for name, (y_prob, roc_auc, pr_auc) in model_curves.items():
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        ax_roc.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.3f})")
        ax_pr.plot(rec, prec, label=f"{name} (AP = {pr_auc:.3f})")

    diag = [0.0, 1.0]
    ax_roc.plot(diag, diag, "k--", alpha=0.5)
    ax_roc.set_title("Holdout ROC Curves Across Models")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.legend(loc="lower right", fontsize=8)

    ax_pr.set_title("Holdout Precision-Recall Curves")
    ax_pr.set_xlabel("Recall (No-Show Sensitivity)")
    ax_pr.set_ylabel("Precision")
    ax_pr.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    plt.savefig(reports_dir / f"roc_pr_curves_{timestamp}.png", dpi=150)
    plt.savefig(reports_dir / "latest_roc_pr_curves.png", dpi=150)
    plt.close(fig)

    cm = confusion_matrix(y_test, best_y_pred)
    fig_cm, ax_cm = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Pred: Show (0)", "Pred: No-Show (1)"],
        yticklabels=["Actual: Show (0)", "Actual: No-Show (1)"],
        ax=ax_cm,
    )
    ax_cm.set_title(f"Confusion Matrix — {best_model_name}")
    plt.tight_layout()
    plt.savefig(reports_dir / f"confusion_matrix_{timestamp}.png", dpi=150)
    plt.savefig(reports_dir / "latest_confusion_matrix.png", dpi=150)
    plt.close(fig_cm)

def _persist_run_artifacts(
    config: dict,
    best_pipeline: Any,
    best_model_name: str,
    best_auc: float,
    imbalance_ratio: float,
    results: dict,
    train_ids: list,
    test_ids: list,
    timestamp: str,
) -> dict:
    """Persist serialized pipeline, split indices, config snapshot, metrics JSON, and experiment CSV."""
    reports_dir = Path(config["paths"].get("reports_dir", "reports"))
    reports_dir.mkdir(parents=True, exist_ok=True)

    model_path = Path(config["paths"]["model_output"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, model_path)
    joblib.dump(best_pipeline, model_path.with_name(f"{model_path.stem}_{timestamp}.joblib"))

    if "preprocessor_output" in config["paths"]:
        prep_path = Path(config["paths"]["preprocessor_output"])
        prep_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_pipeline.named_steps["preprocessor"], prep_path)

    split_path = model_path.parent / f"split_indices_{timestamp}.json"
    with open(split_path, "w", encoding="utf-8") as sf:
        json.dump({"train_ids": train_ids, "test_ids": test_ids}, sf)

    with open(reports_dir / f"config_snapshot_{timestamp}.yaml", "w", encoding="utf-8") as cfg_out:
        yaml.safe_dump(config, cfg_out, sort_keys=False)

    history_csv = reports_dir / "experiment_history.csv"
    file_exists = history_csv.exists()
    with open(history_csv, "a", newline="", encoding="utf-8") as hf:
        writer = csv.writer(hf)
        if not file_exists:
            writer.writerow([
                "timestamp_utc", "model", "is_selected", "cv_roc_auc",
                "test_roc_auc", "test_pr_auc", "test_f1_noshow", "test_recall_noshow",
            ])
        for m_name, m_vals in results.items():
            writer.writerow([
                timestamp,
                m_name,
                m_name == best_model_name,
                m_vals["cv_roc_auc"],
                m_vals["test_roc_auc"],
                m_vals["test_pr_auc"],
                m_vals["test_f1_noshow"],
                m_vals["test_recall_noshow"],
            ])

    summary = {
        "run_timestamp_utc": timestamp,
        "selected_best_model": best_model_name,
        "best_test_roc_auc": round(float(best_auc), 4),
        "imbalance_ratio": round(imbalance_ratio, 2),
        "split_sizes": {"train_rows": len(train_ids), "test_rows": len(test_ids)},
        "split_manifest": str(split_path),
        "model_comparisons": results,
    }

    metrics_path = Path(config["paths"]["metrics_output"])
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def train_and_evaluate(
    X: pd.DataFrame,
    y: pd.Series,
    config: dict,
    booking_ids: pd.Series | None = None,
) -> dict:
    """Split data, tune config-defined classifiers via Stratified CV, and persist all artifacts."""
    test_size = config["training"]["test_size"]
    random_state = config["training"]["random_state"]
    cv_folds = config["training"]["cv_folds"]
    primary_metric = config["training"]["primary_metric"]
    threshold = float(config["training"].get("classification_threshold", 0.50))

    imbalance_ratio = float(y.value_counts().max() / y.value_counts().min())
    logger.info("Target class imbalance ratio (majority:minority) = %.2f : 1", imbalance_ratio)

    ids_series = booking_ids if booking_ids is not None else pd.Series(X.index, index=X.index)
    X_train, X_test, y_train, y_test, ids_train, ids_test = train_test_split(
        X, y, ids_series, test_size=test_size, stratify=y, random_state=random_state
    )
    logger.info(
        "Leakage Prevention: Preprocessing fit strictly inside %d-fold Stratified CV on %d rows (holdout=%d rows).",
        cv_folds,
        len(X_train),
        len(X_test),
    )

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    base_preprocessor = build_preprocessor(config)
    registry = build_classifier_registry(random_state)

    results = {}
    model_curves = {}
    best_model_name = None
    best_pipeline = None
    best_y_pred = None
    best_auc = -np.inf

    for name, model_cfg in config["models"].items():
        if not model_cfg.get("enabled", True):
            continue
        if name not in registry:
            raise ValueError(f"Unsupported model '{name}' in config['models'].")

        logger.info("Tuning classifier: %s", name)
        try:
            est, y_prob, y_pred, metrics = _tune_and_score_model(
                registry[name], model_cfg, base_preprocessor,
                X_train, y_train, X_test, y_test, cv, primary_metric, threshold
            )
        except Exception as exc:
            logger.error("Classifier training failed for '%s': %s", name, exc)
            raise RuntimeError(f"Training crashed on model '{name}': {exc}") from exc

        results[name] = metrics
        model_curves[name] = (y_prob, metrics["test_roc_auc"], metrics["test_pr_auc"])
        if name != "DummyBaseline" and metrics["test_roc_auc"] > best_auc:
            best_auc = metrics["test_roc_auc"]
            best_model_name = name
            best_pipeline = est
            best_y_pred = y_pred

    if best_pipeline is None or best_model_name is None:
        raise RuntimeError("No non-baseline classifier was enabled or successfully trained.")

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    reports_dir = Path(config["paths"].get("reports_dir", "reports"))
    save_evaluation_plots(y_test, model_curves, best_model_name, best_y_pred, reports_dir, timestamp)

    return _persist_run_artifacts(
        config=config,
        best_pipeline=best_pipeline,
        best_model_name=best_model_name,
        best_auc=best_auc,
        imbalance_ratio=imbalance_ratio,
        results=results,
        train_ids=ids_train.tolist(),
        test_ids=ids_test.tolist(),
        timestamp=timestamp,
    )

