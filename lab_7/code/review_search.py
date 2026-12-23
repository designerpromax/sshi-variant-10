from pathlib import Path
import os

os.chdir(Path(__file__).resolve().parents[1])
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

a = (
    pd.read_parquet("data/train.parquet")
    .sample(frac=1, random_state=42)
    .reset_index(drop=True)
)
b = pd.read_csv("results/predictions.csv", keep_default_na=False)
s = (
    pd.read_csv("results/search.csv")
    .query("method=='TF-IDF'")
    .reset_index(drop=True)
)
tf = TfidfVectorizer(
    ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=50000
)
X = tf.fit_transform(a.text)
clf = LogisticRegression(C=10, max_iter=2000).fit(X, a.label)
assert np.array_equal(clf.predict(tf.transform(b.text)), b["TF-IDF"])
v = tf.get_feature_names_out()
for sign in [-1, 1]:
    print(v[np.argsort(clf.coef_[0] * sign)[::-1][:10]])
print(X.shape)
rows = []
for q, c in zip(s["query"], s.label):
    scores = (
        (tf.transform(b.text) @ tf.transform([q]).T).toarray().ravel()
    )
    top = np.argsort(scores)[::-1][:5]
    rows.append(
        [q, c, scores.max(), (b.label.values[top] == c).mean(), *top]
    )
r = pd.DataFrame(
    rows,
    columns=[
        "query",
        "label",
        "max",
        "P5",
        "i1",
        "i2",
        "i3",
        "i4",
        "i5",
    ],
)
print(r[["max", "P5"]], r.P5.mean(), r.P5[:5].mean(), r.P5[5:].mean())
r.to_csv("results/manual_search.csv", index=False)
idx = a.groupby("label").head(1000).index
tf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
for x, y in [
    (tf.fit_transform(a.text[idx]), tf.transform(b.text)),
    (np.load("results/train.npy")[idx], np.load("results/test.npy")),
]:
    pred = (
        LogisticRegression(C=10, max_iter=2000)
        .fit(x, a.label[idx])
        .predict(y)
    )
    print(
        "1000",
        accuracy_score(b.label, pred),
        f1_score(b.label, pred, average="macro"),
    )
print(b[b.label != b.E5].head(10).index.tolist())
