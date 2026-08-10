"""K-Means and hierarchical clustering with evaluation."""

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score


def run_elbow_analysis(
    rfm_scaled: pd.DataFrame,
    k_range: range,
    random_state: int = 42,
) -> tuple[list[int], list[float], list[float]]:
    """Run K-Means for each K, collecting inertia and silhouette scores.

    Returns:
        Tuple of (k_values, inertias, silhouette_scores).
    """
    k_values = list(k_range)
    inertias: list[float] = []
    silhouettes: list[float] = []

    for k in k_values:
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = km.fit_predict(rfm_scaled)
        inertias.append(float(km.inertia_))
        sil = silhouette_score(rfm_scaled, labels)
        silhouettes.append(float(sil))
        print(f"  K={k}: inertia={km.inertia_:,.0f}, silhouette={sil:.3f}")

    return k_values, inertias, silhouettes


def fit_kmeans(
    rfm_scaled: pd.DataFrame,
    n_clusters: int,
    random_state: int = 42,
) -> tuple[KMeans, np.ndarray]:
    """Fit final K-Means model.

    Returns:
        Tuple of (fitted KMeans model, cluster labels).
    """
    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = km.fit_predict(rfm_scaled)

    sil = silhouette_score(rfm_scaled, labels)
    print(f"K-Means (K={n_clusters}): silhouette={sil:.3f}")

    return km, labels


def fit_hierarchical(
    rfm_scaled: pd.DataFrame,
    n_clusters: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit agglomerative hierarchical clustering with Ward linkage.

    Returns:
        Tuple of (linkage matrix, cluster labels).
    """
    Z = linkage(rfm_scaled, method="ward")
    labels = fcluster(Z, t=n_clusters, criterion="maxclust") - 1  # 0-indexed

    sil = silhouette_score(rfm_scaled, labels)
    print(f"Hierarchical (K={n_clusters}): silhouette={sil:.3f}")

    return Z, labels


def run_pca(
    rfm_scaled: pd.DataFrame,
    n_components: int = 2,
) -> tuple[np.ndarray, PCA]:
    """Reduce to 2D for visualization.

    Returns:
        Tuple of (transformed data, fitted PCA model).
    """
    pca = PCA(n_components=n_components)
    transformed = pca.fit_transform(rfm_scaled)

    explained = pca.explained_variance_ratio_
    print(
        f"PCA: {explained[0]:.1%} + {explained[1]:.1%} = "
        f"{sum(explained):.1%} variance explained"
    )

    return transformed, pca
