"""Churn classification models — logistic regression and random forest."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def prepare_churn_data(
    features: pd.DataFrame,
    labels: pd.Series,
    test_size: float = 0.25,
    random_state: int = 42,
    exclude_features: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, StandardScaler, list[str]]:
    """Prepare features and split for classification.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test, scaler, feature_names).
    """
    # Select numeric features only (Segment is already numeric from cluster labels)
    feature_cols = [
        "Recency",
        "Frequency",
        "Monetary",
        "Segment",
        "AvgOrderValue",
        "AvgDaysBetween",
        "UniqueProducts",
        "Tenure",
    ]
    available = [c for c in feature_cols if c in features.columns]
    if exclude_features:
        available = [c for c in available if c not in exclude_features]

    X = features[available].copy()
    y = labels.loc[X.index]

    # Drop any rows with NaN
    mask = X.notna().all(axis=1)
    X = X[mask]
    y = y.loc[X.index]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        index=X_train.index,
        columns=X_train.columns,
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        index=X_test.index,
        columns=X_test.columns,
    )

    print(f"Train: {len(X_train):,} samples, Test: {len(X_test):,} samples")
    print(f"Churn rate — Train: {y_train.mean():.1%}, Test: {y_test.mean():.1%}")
    print(f"Features: {available}")

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, available


def train_logistic_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
) -> LogisticRegression:
    """Train logistic regression with class weight balancing."""
    model = LogisticRegression(
        class_weight="balanced",
        random_state=random_state,
        max_iter=1000,
    )
    model.fit(X_train, y_train)
    return model


def train_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
) -> RandomForestClassifier:
    """Train random forest with class weight balancing."""
    model = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=random_state,
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(
    model: LogisticRegression | RandomForestClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
) -> dict[str, Any]:
    """Evaluate a classification model and return metrics.

    Returns:
        Dict with predictions, probabilities, and metric values.
    """
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    auc = roc_auc_score(y_test, y_prob)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    fpr, tpr, thresholds_roc = roc_curve(y_test, y_prob)
    precision_arr, recall_arr, thresholds_pr = precision_recall_curve(y_test, y_prob)

    print(f"\n{model_name} Results:")
    print(f"  AUC-ROC: {auc:.3f}")
    print(f"  F1:      {f1:.3f}")
    print(classification_report(y_test, y_pred, target_names=["Active", "Churned"]))

    # Feature importance
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])
    else:
        importances = np.zeros(X_test.shape[1])

    feature_importance = pd.Series(importances, index=X_test.columns).sort_values(
        ascending=False
    )

    return {
        "name": model_name,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "auc": auc,
        "f1": f1,
        "confusion_matrix": cm,
        "fpr": fpr,
        "tpr": tpr,
        "precision_curve": precision_arr,
        "recall_curve": recall_arr,
        "feature_importance": feature_importance,
    }
