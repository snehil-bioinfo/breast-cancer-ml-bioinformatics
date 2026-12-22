# Machine Learning-Based Breast Cancer Classification

A reproducible biomedical machine-learning project using the Wisconsin Diagnostic Breast Cancer (WDBC) dataset.

## Research question
How well can classical machine-learning models distinguish benign from malignant samples using numeric cell-nucleus morphology features?

> **Scope:** This is an educational computational analysis, not a clinical diagnostic system. The dataset contains image-derived nucleus measurements, not gene-expression data.

## Dataset
- 569 samples; 30 numeric features; two classes.
- Features are computed from digitized fine-needle-aspirate images.
- Dataset source: [UCI Machine Learning Repository](https://doi.org/10.24432/C5DW2B).
- The Python script obtains the same public dataset through `sklearn.datasets.load_breast_cancer()` and writes a CSV copy to `data/wdbc.csv`.

## Methods
1. Load and inspect the dataset.
2. Stratified 80:20 train/test split.
3. Fit Logistic Regression, Random Forest, and RBF Support Vector Machine.
4. Scale features inside a scikit-learn Pipeline for models sensitive to scale.
5. Evaluate with accuracy, precision, recall, F1, ROC-AUC, confusion matrices and ROC curves.
6. Rank Random Forest feature importances as an exploratory analysis.
7. Export reproducible tables and figures.
8. Run a parallel logistic-regression analysis in R.

## Repository structure
```text
.
├── data/                 # generated dataset CSV and train/test split indices
├── results/
│   ├── figures/          # plots
│   ├── model_metrics.csv
│   └── feature_importance.csv
├── src/
│   └── analysis.py
├── R/
│   └── logistic_analysis.R
├── .gitignore
├── requirements.txt
└── README.md
```

## Run with Python
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/analysis.py
```

## Run the R analysis
After running Python once (to create `data/wdbc.csv`):
```r
install.packages("ggplot2") # optional, only for plotting
source("R/logistic_analysis.R")
```
The R script uses base R for model fitting and metrics (no extra package is required) and reuses the same train/test split as the Python analysis.

## Outputs
The Python script creates:
- `data/wdbc.csv`
- `data/split_indices.csv` (train/test labels per row, reused by the R script)
- `results/model_metrics.csv`
- `results/feature_importance.csv`
- `results/figures/class_distribution.png`
- `results/figures/correlation_heatmap.png`
- `results/figures/confusion_matrix_*.png`
- `results/figures/roc_curves.png`

The R script creates `results/r_logistic_metrics.txt`.

## Results (random_state = 42; 455 train / 114 test; 42 malignant in the test set)
| Model | Accuracy | Precision (malignant) | Recall (malignant) | F1 (malignant) | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.965 | 0.975 | 0.929 | 0.951 | 0.996 |
| RBF SVM | 0.974 | 1.000 | 0.929 | 0.963 | 0.995 |
| Random Forest | 0.974 | 1.000 | 0.929 | 0.963 | 0.994 |

Top Random Forest feature importances: worst perimeter (0.138), worst area (0.129), worst concave points (0.116), mean concave points (0.095), worst radius (0.092).

All models performed similarly on this single hold-out split, with test accuracy of 96.5-97.4%. With only 114 test samples, differences of one or two samples change these numbers noticeably, so the models should not be ranked from this split alone. See the limitations below.

![ROC curves](results/figures/roc_curves.png)

## Interpretation and limitations
- Report the test-set metrics produced by your own run; do not copy performance numbers from another run.
- A single random split is not enough to establish generalizability. A next step is repeated stratified cross-validation and external validation.
- Feature importance indicates model reliance, not biological causation.
- This dataset is relatively small and widely used for teaching; results should not be interpreted as clinical performance.

## Dataset citation
Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). *Breast Cancer Wisconsin (Diagnostic)* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B.

## Software
Python, pandas, NumPy, Matplotlib, seaborn, scikit-learn; R (base).
