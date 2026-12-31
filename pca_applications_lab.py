"""
Applications of Principal Component Analysis (PCA).

Part I: Project correlated bivariate normal data onto its principal axes.
Part II: Standardize the Iris dataset and reduce its four features to two
principal components, then inspect explained variance.

Run from the repository root:
    python pca_applications_lab.py
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from numpy.typing import NDArray
from sklearn import datasets
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

FloatArray = NDArray[np.float64]
RANDOM_SEED = 42


def make_bivariate_data(
    n_samples: int = 200,
    random_state: int = RANDOM_SEED,
) -> FloatArray:
    """Generate 2-D normal data with the lab's specified covariance matrix."""
    rng = np.random.default_rng(random_state)
    mean = np.array([0.0, 0.0])
    covariance = np.array([[3.0, 2.0], [2.0, 2.0]])
    return rng.multivariate_normal(mean=mean, cov=covariance, size=n_samples)


def plot_bivariate_pca(data: FloatArray) -> PCA:
    """Fit PCA to 2-D data and plot observations and PC-axis projections."""
    model = PCA(n_components=2)
    transformed = model.fit_transform(data)
    components = model.components_

    # Project centered observations onto each principal axis. PCA centers the
    # data internally, so use the same centered coordinates for this geometry.
    centered = data - model.mean_
    projection_pc1 = centered @ components[0]
    projection_pc2 = centered @ components[1]

    projected_pc1 = np.outer(projection_pc1, components[0]) + model.mean_
    projected_pc2 = np.outer(projection_pc2, components[1]) + model.mean_

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(
        data[:, 0], data[:, 1], label="Original data",
        edgecolor="black", alpha=0.55, s=35,
    )
    ax.scatter(
        projected_pc1[:, 0], projected_pc1[:, 1],
        label="Projection onto PC1", marker="x", alpha=0.65,
    )
    ax.scatter(
        projected_pc2[:, 0], projected_pc2[:, 1],
        label="Projection onto PC2", marker="+", alpha=0.65,
    )
    ax.set(
        title="Bivariate normal data projected onto principal axes",
        xlabel="Feature 1",
        ylabel="Feature 2",
    )
    ax.axis("equal")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    print("\nPART I — Bivariate normal PCA")
    print("Covariance matrix:\n", np.array([[3.0, 2.0], [2.0, 2.0]]))
    print("Principal component directions:\n", components)
    print("Explained variance ratio:", model.explained_variance_ratio_)
    print(
        f"PC1 explains {model.explained_variance_ratio_[0] * 100:.2f}% "
        "of the variance."
    )
    return model


def load_and_standardize_iris() -> tuple[FloatArray, NDArray[np.int64], list[str]]:
    """Load Iris data and standardize its four numeric features."""
    iris = datasets.load_iris()
    features = iris.data.astype(np.float64)
    labels = iris.target.astype(np.int64)
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)
    return scaled_features, labels, list(iris.target_names)


def plot_iris_pca(
    scaled_features: FloatArray,
    labels: NDArray[np.int64],
    target_names: list[str],
) -> tuple[PCA, PCA]:
    """Plot a 4-D-to-2-D Iris PCA embedding and full explained variance."""
    pca_2d = PCA(n_components=2)
    iris_2d = pca_2d.fit_transform(scaled_features)

    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["navy", "turquoise", "darkorange"]
    for class_index, (color, target_name) in enumerate(zip(colors, target_names)):
        mask = labels == class_index
        ax.scatter(
            iris_2d[mask, 0],
            iris_2d[mask, 1],
            color=color,
            edgecolor="black",
            alpha=0.75,
            s=45,
            label=target_name,
        )
    ax.set(
        title="PCA: Iris dataset reduced from 4 dimensions to 2",
        xlabel="Principal component 1",
        ylabel="Principal component 2",
    )
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()

    full_pca = PCA()
    full_pca.fit(scaled_features)
    ratios = full_pca.explained_variance_ratio_
    cumulative = np.cumsum(ratios)

    fig, ax = plt.subplots(figsize=(8, 5))
    component_numbers = np.arange(1, len(ratios) + 1)
    ax.bar(component_numbers, ratios, alpha=0.8, label="Individual explained variance")
    ax.plot(
        component_numbers,
        cumulative,
        marker="o",
        linestyle="--",
        label="Cumulative explained variance",
    )
    ax.set(
        title="Explained variance of Iris principal components",
        xlabel="Principal component",
        ylabel="Explained variance ratio",
        xticks=component_numbers,
        ylim=(0, 1.05),
    )
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()

    print("\nPART II — Iris PCA")
    print("Original feature count:", scaled_features.shape[1])
    print("Reduced feature count:", iris_2d.shape[1])
    print("Iris species:", ", ".join(target_names))
    print(
        "Variance explained by first two components: "
        f"{pca_2d.explained_variance_ratio_.sum() * 100:.2f}%"
    )
    print("Individual explained variance ratios:", ratios)
    print("Cumulative explained variance:", cumulative)
    return pca_2d, full_pca


def main() -> None:
    """Run both PCA lab applications and display their plots."""
    bivariate_data = make_bivariate_data()
    plot_bivariate_pca(bivariate_data)

    iris_features, iris_labels, iris_names = load_and_standardize_iris()
    plot_iris_pca(iris_features, iris_labels, iris_names)

    plt.show()


if __name__ == "__main__":
    main()
