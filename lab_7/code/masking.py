from pathlib import Path
import os, re

os.chdir(Path(__file__).resolve().parents[1])
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

a = (
    pd.read_parquet("data/train.parquet")
    .sample(frac=1, random_state=42)
    .reset_index(drop=True)
)
b = pd.read_csv("results/predictions.csv")


def clean(s):
    return s.str.replace(
        r"#(?:not|irony|sarcasm)\b", "", regex=True, case=False
    )


rows = []
for name, x, y in [
    ("base", a.text, b.text),
    ("test_only", a.text, clean(b.text)),
    ("both", clean(a.text), clean(b.text)),
]:
    tf = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2,
        max_features=50000,
    )
    pred = (
        LogisticRegression(C=10, max_iter=2000)
        .fit(tf.fit_transform(x), a.label)
        .predict(tf.transform(y))
    )
    if name == "base":
        assert np.array_equal(pred, b["TF-IDF"])
    rows.append(
        [
            name,
            accuracy_score(b.label, pred),
            f1_score(b.label, pred, average="macro"),
            sum(pred != b["TF-IDF"]),
        ]
    )
d = pd.DataFrame(
    rows, columns=["mode", "accuracy", "macroF1", "changes"]
)
print(d)
d.to_csv("results/masking.csv", index=False)
d.plot.bar(x="mode", y=["accuracy", "macroF1"], rot=0, ylim=(0, 1))
plt.xticks(
    range(3), ["Оригінал", "Без тегів у тесті", "Без тегів в обох"]
)
plt.ylabel("Оцінка")
plt.xlabel("Підготовка тексту")
plt.tight_layout()
plt.savefig("plots/Чутливість TF-IDF до маркерів іронії.png", dpi=300)
