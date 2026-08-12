"""HTML report generation from analysis outputs."""

import json
from pathlib import Path

from jinja2 import Environment, FileSystemLoader

from customer_segmentation.config import CHARTS_DIR, OUTPUT_DIR, TEMPLATES_DIR


def build_report(output_path: Path | None = None) -> Path:
    """Build self-contained HTML report from saved charts and metrics.

    Returns:
        Path to the generated report file.
    """
    if output_path is None:
        output_path = OUTPUT_DIR / "report.html"

    # Load metrics
    with open(OUTPUT_DIR / "metrics.json") as f:
        metrics = json.load(f)

    # Add extra computed fields for the template
    # Compute cutoff date from threshold
    churn_days = metrics.get("churn_threshold_days", 90)
    metrics["churn_window"] = churn_days
    # Cutoff = dataset end minus threshold
    from datetime import datetime, timedelta

    dataset_end = datetime.strptime(metrics["date_range"].split(" to ")[1], "%Y-%m-%d")
    cutoff = dataset_end - timedelta(days=churn_days)
    metrics["cutoff_date"] = cutoff.strftime("%Y-%m-%d")
    metrics["kmeans_silhouette_k2"] = (
        0.362  # From the elbow analysis output (with Tenure)
    )

    # Load segment profiles
    import pandas as pd

    profiles_df = pd.read_csv(OUTPUT_DIR / "data" / "segment_profiles.csv")
    segments = []
    for _, row in profiles_df.iterrows():
        seg = {
            "name": row["Name"],
            "size": int(row["Size"]),
            "recency": row["Recency_Mean"],
            "frequency": row["Frequency_Mean"],
            "monetary": row["Monetary_Mean"],
            "tenure": row.get("Tenure_Mean", 0),
            "revenue_share": row["Revenue_Share"],
        }
        segments.append(seg)

    # Load chart JSONs.
    # dendrogram.json is deliberately absent. The elbow and silhouette already
    # answer "how many clusters", and a truncated Ward dendrogram is hard to read
    # (its x-axis is leaf counts, not customers) while pointing at 2-3 clusters
    # rather than the 5 chosen. Section 2 states that tradeoff in prose instead.
    # clustering.py still computes the linkage, so the chart can be reinstated by
    # adding the entry back here AND a container in the template — do both or
    # neither, or the render call orphans and throws in the browser.
    chart_files = {
        "radar": "radar.json",
        "pca": "pca_scatter.json",
        "segment-bars": "segment_bars.json",
        "elbow": "elbow.json",
        "silhouette": "silhouette.json",
        "rfm": "rfm_distributions.json",
        "intervals": "interpurchase_distribution.json",
        "retention": "retention_curve.json",
        "churn-seg": "churn_by_segment.json",
        "roc": "roc_curves.json",
        "pr": "precision_recall.json",
        "fi": "feature_importance.json",
        "cm": "confusion_matrix.json",
        "fi-nr": "feature_importance_no_recency.json",
        "roc-comp": "roc_comparison.json",
    }

    charts = {}
    for chart_id, filename in chart_files.items():
        chart_path = CHARTS_DIR / filename
        if chart_path.exists():
            with open(chart_path) as f:
                # Read raw JSON string for embedding
                charts[chart_id] = json.dumps(json.load(f))
        else:
            print(f"  Warning: chart {filename} not found, skipping")

    # Render template
    env = Environment(loader=FileSystemLoader(str(TEMPLATES_DIR)))
    template = env.get_template("report.html.jinja2")

    html = template.render(
        metrics=metrics,
        segments=segments,
        charts=charts,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    print(f"Report generated: {output_path} ({len(html):,} bytes)")

    return output_path
