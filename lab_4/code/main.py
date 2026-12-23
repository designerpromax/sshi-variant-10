from pathlib import Path
import os

os.chdir(Path(__file__).resolve().parents[1])
os.environ["OMP_NUM_THREADS"] = "2"
import numpy as np, pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save(title):
    plt.tight_layout()
    plt.savefig("plots/" + title + ".png", dpi=300, bbox_inches="tight")
    plt.close()


from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

d = pd.read_csv("data/diamonds.csv")
print("Zero dimensions", d[["x", "y", "z"]].eq(0).any(axis=1).sum())
a = (
    d["carat depth table price x y z".split()]
    .sample(10000, random_state=42)
    .dropna()
)
b = a.copy()
b[["price", "carat"]] = np.log1p(b[["price", "carat"]])
X = StandardScaler().fit_transform(b)
scores = {}
for k in range(2, 7):
    z = KMeans(k, n_init=10, random_state=42).fit_predict(X)
    scores[k] = silhouette_score(X, z)
    if k == max(scores, key=scores.get):
        best = z
print(scores)
pd.Series(scores, name="silhouette").to_csv("results/scores.csv")
a["group"] = best
g = a.groupby("group").agg({"price": ["mean", "size"], "carat": "mean"})
print(g)
g.to_csv("results/groups.csv")
a["score"] = IsolationForest(random_state=42).fit(X).score_samples(X)
top = a.nsmallest(10, "score")
print(top.to_string())
top.to_csv("results/top.csv")
p = PCA(2).fit_transform(X)
for g_id in np.unique(best):
    plt.scatter(*p[best == g_id].T, s=3, label=f"Кластер {g_id}")
plt.scatter(
    *p[a.index.get_indexer(top.index)].T,
    facecolors="none",
    edgecolors="red",
    label="10 аномалій",
)
plt.legend()
plt.xlabel("Перша компонента")
plt.ylabel("Друга компонента")
save("Кластери діамантів у просторі PCA")
