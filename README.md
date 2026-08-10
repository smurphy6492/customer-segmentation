# Customer Segmentation & Churn Prediction

Segments a UK online retailer's customers into lifecycle stages and predicts which ones stop buying, from 805,549 raw transactions.

Pure Python and scikit-learn. No AI tooling — this one is statistics and ML end to end.

## Results

| | |
|---|---|
| Transactions cleaned | 805,549 |
| Customers segmented | 5,878 |
| Date range | 2009-12-01 to 2011-12-09 |
| Segments found | 5 (K-Means, silhouette 0.34) |
| Revenue in the top segment | 74.8% ("Champions") |
| Churn threshold | 180 days, derived from the retention curve |
| Churn rate at that threshold | 48.2% |
| Best model | Logistic Regression, AUC 0.802, F1 0.744 |
| Random Forest | AUC 0.801 |
| Highest-churn segment | "Lost", 83.6% |

The two models land within 0.001 AUC of each other, so the simpler one wins.

## Quickstart

```bash
make install     # editable install plus dev dependencies
make download    # fetch Online Retail II from the UCI repository (~44MB)
make report      # run the analysis and write output/report.html
```

`make check` runs lint, type-check, and tests.

Python 3.11+. The dataset is not committed — `make download` fetches it.

## Method

**Cleaning.** Drop transactions with no customer ID, cancelled invoices (`Invoice` starting with `C`), and non-positive quantities or prices. Both sheets of the source workbook are concatenated first.

**Features.** Recency, Frequency, Monetary, and Tenure per customer. Frequency, Monetary, and Tenure are log-transformed before standardizing, because all three are heavily right-skewed.

**Segmentation.** K-Means over the scaled RFMT space, with K chosen from an elbow plot and silhouette scores across K=2..10. Five segments, projected to two PCA components that retain 90.4% of the variance for the scatter plot.

**Churn threshold.** Rather than assume 90 days, the threshold comes from the data. For every inactivity length N, the retention curve measures the share of customers who ever came back after going quiet that long. Return probability falls below 10% at 175 days, which rounds to **180**. The inter-purchase P90 is 134 days, so nine of ten repeat purchases fall inside that window — the two methods agree.

**Classification.** Customers are labelled churned if they make no purchase after a cutoff date. Features are computed strictly from transactions before that cutoff. Logistic Regression and Random Forest, both with balanced class weights, evaluated on a held-out 25%.

## What to be skeptical about

**Recency is related to the label by construction.** Churn is "no purchase after the cutoff," and Recency is "days since last purchase at the cutoff." They are not the same quantity — a recently active customer can still leave — but they are close enough that Recency deserves scrutiny rather than a place in the feature list by default.

So the model is refit without it. AUC falls from 0.802 to **0.769**, a drop of 3.3 points. The other features carry most of the signal, and the number is published rather than the ablation being skipped. `tests/test_classification.py` pins the mechanism that produces it.

**Other limits.** One retailer, two years, one country's holiday and seasonality pattern. The train/test split is random across customers within a single temporal cutoff, so this measures which customers churn, not how the model would hold up as the business changes. Silhouette at 0.34 says the segments are usable, not that they are cleanly separated — RFM clusters rarely are.

## Tests

14 tests covering RFM arithmetic against hand-checked values, the churn labelling boundary, the threshold rounding rule that produces the 180-day figure, and scaling discipline.

The one worth reading is `test_churn_features_ignore_post_cutoff_transactions`. It places a deliberately extreme order after the cutoff and asserts that no feature can see it, which is the failure this design is most exposed to.

```bash
make test
```

## Layout

```
src/customer_segmentation/
  cleaning.py           # load and filter the raw workbook
  features.py           # RFMT, churn features, churn labels
  churn_threshold.py    # inter-purchase intervals, retention curve
  clustering.py         # K-Means, elbow, silhouette
  classification.py     # LR and RF, split, evaluation
  profiling.py          # segment naming and revenue share
  charts.py             # Plotly figures
  report.py             # renders templates/report.html.jinja2
scripts/
  download_data.py      # fetch the dataset
  run_analysis.py       # full pipeline
  build_report.py       # render the report
tests/
```

## Data

[Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii), UCI Machine Learning Repository. Transactions from a UK-based online gift retailer, December 2009 to December 2011.
