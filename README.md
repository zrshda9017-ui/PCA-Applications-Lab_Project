# Applications of Principal Component Analysis (PCA)

A reproducible Python lab demonstrating two applications of Principal Component Analysis (PCA): projecting correlated 2-D data onto its principal axes, and reducing the standardized Iris dataset from four features to two principal components.

## Lab overview

### Part I — 2-D bivariate normal data

- Generate 200 observations from a bivariate normal distribution with mean `[0, 0]`.
- Use the covariance matrix `[[3, 2], [2, 2]]`, which gives positive covariance between the two features.
- Fit a two-component PCA model.
- Visualize the original observations and their projections onto PC1 and PC2.
- Inspect the principal directions and explained-variance ratios. PC1 should explain most of the variance because the features are correlated.

### Part II — Iris: 4-D to 2-D

- Load the classic Iris dataset (150 samples, four numeric features and three species).
- Standardize the four features with `StandardScaler` before applying PCA.
- Transform the standardized data into two principal components and plot the species in 2-D.
- Fit PCA without limiting the component count to show the individual and cumulative explained-variance ratios across all four components.

## Repository structure

```text
pca_applications_lab/
├── README.md
├── requirements.txt
├── pca_applications_lab.py
└── notebooks/
    └── PCA_Applications_Lab.ipynb
```

## Setup

Python 3.9 or newer is recommended.

```bash
# 1. Clone your repository (replace the URL with your GitHub repository URL)
git clone https://github.com/<your-username>/pca-applications-lab.git
cd pca-applications-lab

# 2. Create and activate a virtual environment (optional but recommended)
python -m venv .venv

# Windows PowerShell:
.venv\Scripts\Activate.ps1

# macOS / Linux:
source .venv/bin/activate

# 3. Install pinned dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Usage

Run the standalone script from the repository root:

```bash
python pca_applications_lab.py
```

The script prints PCA component directions and explained-variance information, then opens three plots:

1. Bivariate normal data and its PC1/PC2 projections.
2. The Iris dataset projected from four standardized features to two components.
3. Per-component and cumulative explained variance for the four Iris principal components.

To work interactively, open `notebooks/PCA_Applications_Lab.ipynb` in Jupyter Notebook, JupyterLab, or Google Colab. If using Jupyter locally:

```bash
python -m pip install notebook
jupyter notebook
```

## Key takeaways

- PCA finds orthogonal directions (principal components) ordered by the amount of variance they explain.
- In the correlated 2-D example, the first principal component captures the dominant direction of variation.
- Standardization is important when features have different scales; the Iris workflow scales the four features before PCA.
- Reducing Iris from four features to two makes the data easier to visualize, but some variance is discarded.
- Explained-variance ratios help quantify information retained by each component and by a selected group of components.
- PCA is unsupervised: the Iris species labels are used to color the plot, not to fit PCA.

## Reproducibility

The standalone script uses a fixed random seed (`42`) for the synthetic bivariate normal sample. The Iris dataset is bundled with scikit-learn and does not require a download.

## GitHub notebook hygiene

Before committing notebook changes, clear cell outputs and execution counts (for example, in Jupyter: **Kernel → Restart Kernel and Clear All Outputs**, then save). This keeps the notebook smaller, avoids committing generated images or large output blobs, and makes diffs easier to review.
