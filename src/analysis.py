"""Breast cancer (WDBC) classification: Logistic Regression, Random Forest, RBF SVM.

Run from the repository root:  python src/analysis.py
Educational computational analysis; not a clinical diagnostic system.
"""
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve, ConfusionMatrixDisplay)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=FutureWarning)  # SVC(probability=True) deprecation notice in newest scikit-learn

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"
FIG_DIR = RES_DIR / "figures"
for d in (DATA_DIR, RES_DIR, FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ---- 1. Load and inspect ---------------------------------------------------
bunch = load_breast_cancer(as_frame=True)
X = bunch.data.copy()
# In scikit-learn's copy of WDBC, target 0 = malignant and 1 = benign.
diagnosis = bunch.target.map({0: "Malignant", 1: "Benign"})
df = X.copy()
df.insert(0, "diagnosis", diagnosis)
df.to_csv(DATA_DIR / "wdbc.csv", index=False)

y = (diagnosis == "Malignant").astype(int)  # 1 = malignant (positive class)
print(f"Samples: {X.shape[0]} | Features: {X.shape[1]}")
print("\nClass counts:\n", diagnosis.value_counts().rename_axis("diagnosis").sort_index().rename("count"))

# ---- 2. Stratified 80:20 split --------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=SEED)
split = pd.Series("train", index=X.index, name="split")
split.loc[X_test.index] = "test"
split.rename_axis("row").reset_index().to_csv(DATA_DIR / "split_indices.csv", index=False)

# ---- 3-4. Models (scaling inside pipelines) --------------------------------
models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, random_state=SEED)),
    "Random Forest": RandomForestClassifier(n_estimators=500, random_state=SEED),
    "RBF SVM": make_pipeline(StandardScaler(), SVC(kernel="rbf", probability=True, random_state=SEED)),
}

# ---- 5. Evaluation ---------------------------------------------------------
rows, rocs = [], {}
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    rows.append({
        "model": name,
        "accuracy": accuracy_score(y_test, pred),
        "precision_malignant": precision_score(y_test, pred),
        "recall_malignant": recall_score(y_test, pred),
        "f1_malignant": f1_score(y_test, pred),
        "roc_auc_malignant": roc_auc_score(y_test, prob),
    })
    rocs[name] = roc_curve(y_test, prob)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay(confusion_matrix(y_test, pred),
                           display_labels=["Benign", "Malignant"]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion matrix: {name}\n(test set, n={len(y_test)})", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"confusion_matrix_{name.lower().replace(' ', '_')}.png", dpi=300)
    plt.close(fig)

metrics = pd.DataFrame(rows).sort_values("model").reset_index(drop=True)
metrics.to_csv(RES_DIR / "model_metrics.csv", index=False)
print("\nHold-out test metrics:")
print(metrics.to_string(index=False))

fig, ax = plt.subplots(figsize=(5.5, 4.5))
for name, (fpr, tpr, _) in rocs.items():
    auc = metrics.loc[metrics.model == name, "roc_auc_malignant"].iloc[0]
    ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=1)
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
ax.set_title("ROC curves (malignant = positive class)"); ax.legend(loc="lower right", fontsize=8)
fig.tight_layout(); fig.savefig(FIG_DIR / "roc_curves.png", dpi=300); plt.close(fig)

# ---- 6. Exploratory plots and feature importance ---------------------------
fig, ax = plt.subplots(figsize=(4.5, 4))
counts = diagnosis.value_counts()
sns.barplot(x=counts.index, y=counts.values, hue=counts.index,
            palette={"Benign": "#7f8c8d", "Malignant": "#c0392b"}, legend=False, ax=ax)
for i, v in enumerate(counts.values):
    ax.text(i, v, str(v), ha="center", va="bottom")
ax.set_ylabel("Samples"); ax.set_xlabel(""); ax.set_title("Class distribution (WDBC)")
fig.tight_layout(); fig.savefig(FIG_DIR / "class_distribution.png", dpi=300); plt.close(fig)

fig, ax = plt.subplots(figsize=(11, 9))
sns.heatmap(X.corr(), cmap="coolwarm", center=0, ax=ax, cbar_kws={"label": "Pearson r"})
ax.set_title("Feature correlation heatmap")
fig.tight_layout(); fig.savefig(FIG_DIR / "correlation_heatmap.png", dpi=200); plt.close(fig)

rf = models["Random Forest"]
importance = (pd.DataFrame({"feature": X.columns, "importance": rf.feature_importances_})
              .sort_values("importance", ascending=False).reset_index(drop=True))
importance.to_csv(RES_DIR / "feature_importance.csv", index=False)
print("\nTop features:")
print(importance.head(10).to_string(index=False))
print(f"\nOutputs saved under: {RES_DIR}")
