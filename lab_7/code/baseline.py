from pathlib import Path
import os

os.chdir(Path(__file__).resolve().parents[1])
import pandas as pd, numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

a = pd.read_parquet("data/train.parquet")
b = pd.read_csv("results/predictions.csv")
p = (
    DummyClassifier(strategy="uniform", random_state=42)
    .fit(a[["text"]], a.label)
    .predict(b[["text"]])
)
rows = []
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, key, y in zip(
    axes, ["TF-IDF", "E5", "Випадковий вибір"], [b["TF-IDF"], b.E5, p]
):
    rows.append(
        [
            key,
            accuracy_score(b.label, y),
            f1_score(b.label, y, average="macro"),
        ]
    )
    ConfusionMatrixDisplay.from_predictions(
        b.label,
        y,
        ax=ax,
        colorbar=False,
        cmap="Blues",
        display_labels=["Без іронії", "Іронія"],
    )
    ax.set_title(key)
    ax.set_xlabel("Прогноз")
    ax.set_ylabel("Справжній клас")
fig.tight_layout()
fig.savefig("plots/Порівняння матриць помилок.png", dpi=300)
df = pd.DataFrame(rows, columns=["method", "accuracy", "macroF1"])
df.to_csv("results/baseline.csv", index=False)
print(df)
s = pd.read_csv("results/search.csv")
s["language"] = np.where(
    s["query"].str.contains("[А-Яа-яІі]"), "uk", "en"
)
print(s.groupby(["language", "method"]).P5.mean())
