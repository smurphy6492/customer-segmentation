"""Feature selection, scaling discipline, and the Recency ablation."""

import pandas as pd

from customer_segmentation.classification import (
    evaluate_model,
    prepare_churn_data,
    train_logistic_regression,
)


def test_prepare_splits_and_aligns(
    churn_feature_frame: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Train and test are disjoint, labelled, and cover every row."""
    features, labels = churn_feature_frame

    X_train, X_test, y_train, y_test, _, available = prepare_churn_data(
        features, labels, test_size=0.25, random_state=42
    )

    assert len(X_train) + len(X_test) == len(features)
    assert set(X_train.index).isdisjoint(X_test.index)
    assert list(X_train.index) == list(y_train.index)
    assert len(available) == 8


def test_scaler_is_fitted_on_train_only(
    churn_feature_frame: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Test rows are transformed by the train scaler, not re-fitted.

    A scaler fitted on the full frame would centre the test set too. Train centres
    at zero; test is only incidentally near it.
    """
    features, labels = churn_feature_frame

    X_train, X_test, _, _, _, _ = prepare_churn_data(
        features, labels, test_size=0.25, random_state=42
    )

    for col in X_train.columns:
        assert abs(X_train[col].mean()) < 1e-9
    assert any(abs(X_test[col].mean()) > 1e-9 for col in X_test.columns)


def test_exclude_features_drops_recency(
    churn_feature_frame: tuple[pd.DataFrame, pd.Series],
) -> None:
    """The no-Recency ablation is driven by this argument.

    Recency is days-since-last-order and churn is no-order-after-cutoff, so the two
    are related by construction. Refitting without Recency is what shows how much
    of the model's performance rests on that relationship.
    """
    features, labels = churn_feature_frame

    _, _, _, _, _, available = prepare_churn_data(
        features, labels, exclude_features=["Recency"]
    )

    assert "Recency" not in available
    assert "Frequency" in available
    assert len(available) == 7


def test_evaluate_returns_metrics_and_importances(
    churn_feature_frame: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Evaluation reports AUC, F1, and one importance per surviving feature."""
    features, labels = churn_feature_frame

    X_train, X_test, y_train, y_test, _, available = prepare_churn_data(
        features, labels, random_state=42
    )
    model = train_logistic_regression(X_train, y_train)
    result = evaluate_model(model, X_test, y_test, "LR")

    assert 0.0 <= result["auc"] <= 1.0
    assert 0.0 <= result["f1"] <= 1.0
    assert result["confusion_matrix"].shape == (2, 2)
    assert len(result["feature_importance"]) == len(available)
    assert len(result["y_prob"]) == len(X_test)
