"""Orchestration script: runs the full segmentation + churn analysis pipeline."""

import json
from pathlib import Path

import pandas as pd
import plotly.io as pio

from customer_segmentation.charts import (
    chart_churn_by_segment,
    chart_confusion_matrix,
    chart_dendrogram,
    chart_elbow,
    chart_feature_importance,
    chart_interpurchase_distribution,
    chart_pca_scatter,
    chart_precision_recall,
    chart_radar,
    chart_retention_curve,
    chart_rfm_distributions,
    chart_roc_curves,
    chart_segment_bars,
    chart_silhouette,
)
from customer_segmentation.churn_threshold import (
    compute_interpurchase_intervals,
    compute_retention_curve,
    recommend_churn_threshold,
)
from customer_segmentation.classification import (
    evaluate_model,
    prepare_churn_data,
    train_logistic_regression,
    train_random_forest,
)
from customer_segmentation.cleaning import load_and_clean
from customer_segmentation.clustering import (
    fit_hierarchical,
    fit_kmeans,
    run_elbow_analysis,
    run_pca,
)
from customer_segmentation.config import (
    CHARTS_DIR,
    DATA_OUT_DIR,
    DATASET_PATH,
    K_RANGE,
    OUTPUT_DIR,
    RANDOM_STATE,
)
from customer_segmentation.features import (
    compute_churn_features,
    compute_rfm,
    compute_rfm_scaled,
    define_churn_labels,
)
from customer_segmentation.profiling import (
    compute_churn_by_segment,
    get_cluster_name_mapping,
    profile_segments,
)

ROOT = Path(__file__).parent.parent

ROOT = Path(__file__).parent.parent


def save_chart(fig, name: str) -> None:
    """Save a Plotly figure as JSON, sanitizing NaN/Infinity."""
    import re

    # Write via plotly, then reload and sanitize
    path = str(CHARTS_DIR / f"{name}.json")
    pio.write_json(fig, path)

    with open(path) as f:
        raw = f.read()

    # Replace JavaScript NaN/Infinity with null (valid JSON)
    raw = re.sub(r"\bNaN\b", "null", raw)
    raw = re.sub(r"\bInfinity\b", "null", raw)
    raw = re.sub(r"\b-Infinity\b", "null", raw)

    with open(path, "w") as f:
        f.write(raw)


def main() -> None:
    # Create output dirs
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_OUT_DIR.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # PART 1: DATA CLEANING
    # =========================================================================
    print("=" * 60)
    print("PART 1: DATA CLEANING")
    print("=" * 60)

    df = load_and_clean(DATASET_PATH)
    df.to_csv(DATA_OUT_DIR / "cleaned_transactions.csv", index=False)

    # =========================================================================
    # PART 2: RFM FEATURES
    # =========================================================================
    print("\n" + "=" * 60)
    print("PART 2: RFM FEATURES")
    print("=" * 60)

    # For segmentation, use all data
    rfm = compute_rfm(df)
    rfm.to_csv(DATA_OUT_DIR / "rfm.csv")

    rfm_log, rfm_scaled = compute_rfm_scaled(rfm)

    fig_rfm = chart_rfm_distributions(rfm)
    save_chart(fig_rfm, "rfm_distributions")

    # =========================================================================
    # PART 3: CLUSTERING
    # =========================================================================
    print("\n" + "=" * 60)
    print("PART 3: CLUSTERING")
    print("=" * 60)

    # Elbow analysis
    print("\nElbow & Silhouette Analysis:")
    k_values, inertias, silhouettes = run_elbow_analysis(
        rfm_scaled, K_RANGE, RANDOM_STATE
    )

    # Choose K: the data favors K=3 on silhouette, but 3 clusters collapse
    # lifecycle stages (new vs. lapsed) into one group. K=5 gives enough
    # resolution to distinguish Champions, Loyal, New/Potential, At Risk, and Lost.
    # Silhouette at K=5 is still reasonable (>0.30).
    chosen_k = 5
    print(
        f"\nChosen K={chosen_k} (fixed for business interpretability — lifecycle stages need 5 groups)"
    )

    fig_elbow = chart_elbow(k_values, inertias, chosen_k)
    save_chart(fig_elbow, "elbow")

    fig_sil = chart_silhouette(k_values, silhouettes, chosen_k)
    save_chart(fig_sil, "silhouette")

    # K-Means
    print("\nK-Means Clustering:")
    km_model, km_labels = fit_kmeans(rfm_scaled, chosen_k, RANDOM_STATE)

    # Hierarchical
    print("\nHierarchical Clustering:")
    Z, hier_labels = fit_hierarchical(rfm_scaled, chosen_k)

    fig_dendro = chart_dendrogram(Z)
    save_chart(fig_dendro, "dendrogram")

    # PCA visualization (using K-Means labels)
    pca_data, pca_model = run_pca(rfm_scaled)

    # =========================================================================
    # PART 4: SEGMENT PROFILING
    # =========================================================================
    print("\n" + "=" * 60)
    print("PART 4: SEGMENT PROFILING")
    print("=" * 60)

    profile = profile_segments(rfm, km_labels)
    profile.to_csv(DATA_OUT_DIR / "segment_profiles.csv")

    name_mapping = get_cluster_name_mapping(profile)

    fig_pca = chart_pca_scatter(pca_data, km_labels, name_mapping)
    save_chart(fig_pca, "pca_scatter")

    fig_radar = chart_radar(profile)
    save_chart(fig_radar, "radar")

    fig_bars = chart_segment_bars(profile)
    save_chart(fig_bars, "segment_bars")

    # =========================================================================
    # PART 5: CHURN THRESHOLD ANALYSIS
    # =========================================================================
    print("\n" + "=" * 60)
    print("PART 5: CHURN THRESHOLD ANALYSIS")
    print("=" * 60)

    # Inter-purchase interval distribution
    print("\nInter-purchase interval analysis:")
    intervals = compute_interpurchase_intervals(df)
    intervals.to_csv(DATA_OUT_DIR / "interpurchase_intervals.csv", index=False)

    fig_intervals = chart_interpurchase_distribution(intervals)
    save_chart(fig_intervals, "interpurchase_distribution")

    # Retention curve
    print("\nRetention curve analysis:")
    retention_curve = compute_retention_curve(df, max_days=365, day_step=5)
    retention_curve.to_csv(DATA_OUT_DIR / "retention_curve.csv", index=False)

    # Data-driven threshold
    churn_threshold = recommend_churn_threshold(intervals, retention_curve)

    fig_retention = chart_retention_curve(retention_curve, churn_threshold)
    save_chart(fig_retention, "retention_curve")

    # =========================================================================
    # PART 6: CHURN PREDICTION
    # =========================================================================
    print("\n" + "=" * 60)
    print("PART 6: CHURN PREDICTION")
    print("=" * 60)

    # Temporal split using the data-driven threshold
    cutoff_date = df["InvoiceDate"].max() - pd.Timedelta(days=churn_threshold)
    print(
        f"\nTemporal split: features before {cutoff_date.date()}, churn = no purchase in {churn_threshold} days"
    )

    # Re-compute RFM on pre-cutoff data only
    df_pre = df[df["InvoiceDate"] < cutoff_date]
    rfm_pre = compute_rfm(df_pre, reference_date=cutoff_date)

    # Only keep customers present in pre-cutoff period
    # Re-run clustering on pre-cutoff RFM
    _, rfm_pre_scaled = compute_rfm_scaled(rfm_pre)
    _, pre_labels = fit_kmeans(rfm_pre_scaled, chosen_k, RANDOM_STATE)

    cluster_series = pd.Series(pre_labels, index=rfm_pre.index, name="Cluster")

    # Churn labels
    churn_labels = define_churn_labels(df, cutoff_date, rfm_pre.index)

    # Extended features
    print("\nBuilding churn features...")
    churn_features = compute_churn_features(
        df_pre, cutoff_date, rfm_pre, cluster_series
    )

    # Churn by segment
    pre_profile = profile_segments(rfm_pre, pre_labels)
    pre_name_mapping = get_cluster_name_mapping(pre_profile)
    churn_by_seg = compute_churn_by_segment(
        churn_labels, cluster_series, pre_name_mapping
    )
    churn_by_seg.to_csv(DATA_OUT_DIR / "churn_by_segment.csv")

    fig_churn_seg = chart_churn_by_segment(churn_by_seg)
    save_chart(fig_churn_seg, "churn_by_segment")

    # =========================================================================
    # PART 7: CLASSIFICATION MODELS
    # =========================================================================
    print("\n" + "=" * 60)
    print("PART 6: CLASSIFICATION MODELS")
    print("=" * 60)

    X_train, X_test, y_train, y_test, scaler, feature_names = prepare_churn_data(
        churn_features,
        churn_labels,
    )

    # Logistic Regression
    lr_model = train_logistic_regression(X_train, y_train, RANDOM_STATE)
    lr_results = evaluate_model(lr_model, X_test, y_test, "Logistic Regression")

    # Random Forest
    rf_model = train_random_forest(X_train, y_train, RANDOM_STATE)
    rf_results = evaluate_model(rf_model, X_test, y_test, "Random Forest")

    # Charts
    fig_roc = chart_roc_curves([lr_results, rf_results])
    save_chart(fig_roc, "roc_curves")

    fig_pr = chart_precision_recall([lr_results, rf_results])
    save_chart(fig_pr, "precision_recall")

    # Use the better model for feature importance and confusion matrix
    best = rf_results if rf_results["auc"] >= lr_results["auc"] else lr_results
    fig_fi = chart_feature_importance(best["feature_importance"], best["name"])
    save_chart(fig_fi, "feature_importance")

    fig_cm = chart_confusion_matrix(best["confusion_matrix"], best["name"])
    save_chart(fig_cm, "confusion_matrix")

    # =========================================================================
    # PART 8: WITHOUT-RECENCY COMPARISON
    # =========================================================================
    print("\n" + "=" * 60)
    print("PART 8: CLASSIFICATION WITHOUT RECENCY")
    print("=" * 60)
    print("\nRecency has an inherent correlation with the churn definition.")
    print("Running models without it to see what else predicts churn.\n")

    X_train_nr, X_test_nr, y_train_nr, y_test_nr, scaler_nr, feat_nr = (
        prepare_churn_data(
            churn_features,
            churn_labels,
            exclude_features=["Recency"],
        )
    )

    lr_nr = train_logistic_regression(X_train_nr, y_train_nr, RANDOM_STATE)
    lr_nr_results = evaluate_model(lr_nr, X_test_nr, y_test_nr, "LR (no Recency)")

    rf_nr = train_random_forest(X_train_nr, y_train_nr, RANDOM_STATE)
    rf_nr_results = evaluate_model(rf_nr, X_test_nr, y_test_nr, "RF (no Recency)")

    best_nr = (
        lr_nr_results if lr_nr_results["auc"] >= rf_nr_results["auc"] else rf_nr_results
    )
    fig_fi_nr = chart_feature_importance(best_nr["feature_importance"], best_nr["name"])
    save_chart(fig_fi_nr, "feature_importance_no_recency")

    fig_roc_nr = chart_roc_curves([best, best_nr])
    save_chart(fig_roc_nr, "roc_comparison")

    # =========================================================================
    # METRICS SUMMARY
    # =========================================================================
    print("\n" + "=" * 60)
    print("SUMMARY METRICS")
    print("=" * 60)

    metrics = {
        "total_customers": int(rfm.shape[0]),
        "total_transactions": int(len(df)),
        "n_segments": chosen_k,
        "kmeans_silhouette": float(silhouettes[k_values.index(chosen_k)]),
        "top_segment_revenue_share": float(profile["Revenue_Share"].max()),
        "top_segment_name": str(profile.iloc[0]["Name"]),
        "churn_threshold_days": churn_threshold,
        "interpurchase_p90": int(intervals.quantile(0.90)),
        "churn_rate": float(churn_labels.mean()),
        "lr_auc": lr_results["auc"],
        "rf_auc": rf_results["auc"],
        "best_model": best["name"],
        "best_auc": best["auc"],
        "best_f1": best["f1"],
        "top_churn_segment": str(
            churn_by_seg.sort_values("ChurnRate", ascending=False).iloc[0]["Segment"]
        ),
        "top_churn_rate": float(churn_by_seg["ChurnRate"].max()),
        "date_range": f"{df['InvoiceDate'].min().date()} to {df['InvoiceDate'].max().date()}",
        "pca_variance_explained": float(sum(pca_model.explained_variance_ratio_)),
        "no_recency_best_model": best_nr["name"],
        "no_recency_auc": best_nr["auc"],
        "auc_drop": best["auc"] - best_nr["auc"],
    }

    with open(OUTPUT_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    for k, v in metrics.items():
        print(f"  {k}: {v}")

    print(f"\nAll outputs saved to {OUTPUT_DIR}")
    print("Done!")


if __name__ == "__main__":
    main()
