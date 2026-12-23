from pathlib import Path
import os

os.chdir(Path(__file__).resolve().parents[1])
os.environ["OMP_NUM_THREADS"] = "2"
import numpy as np, pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "figure.figsize": (8, 4.6),
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def save(title):
    plt.tight_layout()
    plt.savefig("plots/" + title + ".png", dpi=300, bbox_inches="tight")
    plt.close()


def export(name, frame):
    frame.to_csv("results/" + name + ".csv", index=False)
    print(name, frame.round(4).head(10).to_string(index=False), sep="\n")


# Інерція, альтернативні початкові центри і стійкість
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_samples
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

d = pd.read_csv("data/diamonds.csv")
a = (
    d["carat depth table price x y z".split()]
    .sample(10000, random_state=42)
    .dropna()
)
b = a.copy()
b[["carat", "price"]] = np.log1p(b[["carat", "price"]])
X = StandardScaler().fit_transform(b)
rows = []
for k in range(2, 7):
    fitted = KMeans(k, random_state=42, n_init=10).fit(X)
    repeats = [
        adjusted_rand_score(
            fitted.labels_,
            KMeans(k, random_state=s, n_init=10).fit_predict(X),
        )
        for s in range(5)
    ]
    rows.append([k, fitted.inertia_, min(repeats), np.mean(repeats)])
    if k == 2:
        y = fitted.labels_
df = pd.DataFrame(rows, columns=["k", "inertia", "min_ARI", "mean_ARI"])
df["silhouette"] = pd.read_csv("results/scores.csv").silhouette
export("stability", df)
for key, yl in [
    ("inertia", "Сума квадратів відстаней"),
    ("mean_ARI", "Середній ARI"),
    ("silhouette", "Силует"),
]:
    plt.plot(df.k, df[key], marker="o")
    plt.xticks(df.k)
    plt.xlabel("Кількість груп")
    plt.ylabel(yl)
    save("Порівняння розбиттів — " + yl)
# Перекриття та розподіл силуетів
s = silhouette_samples(X, y)
a["cluster"] = y
a["s"] = s
export(
    "profiles",
    a.groupby("cluster")
    .agg(
        N=("price", "size"),
        median_USD=("price", "median"),
        median_ct=("carat", "median"),
        mean_s=("s", "mean"),
        negative=("s", lambda x: (x < 0).sum()),
    )
    .reset_index(),
)
for k in [0, 1]:
    plt.hist(s[y == k], bins=35, label=f"Група {k}", alpha=0.6)
plt.legend()
plt.xlabel("Силует точки")
plt.ylabel("Кількість каменів")
save("Невпевнено віднесені спостереження")
pca = PCA().fit(X)
plt.plot(
    np.arange(1, 8), pca.explained_variance_ratio_.cumsum(), marker="o"
)
plt.xlabel("Кількість компонент")
plt.ylabel("Накопичена частка дисперсії")
save("Інформативність проєкції PCA")
print("PCA2", sum(pca.explained_variance_ratio_[:2]))
# Порівняння статистичного та фізичного критеріїв
score = IsolationForest(random_state=42).fit(X).score_samples(X)
bad = a[["x", "y", "z"]].eq(0).any(axis=1).values
a["rank"] = pd.Series(score).rank(method="first").values
export(
    "zero_rows",
    a.loc[bad, ["price", "carat", "x", "y", "z", "rank"]].reset_index(),
)
for k in [0, 1]:
    plt.scatter(
        a.carat[y == k],
        a.price[y == k],
        s=5,
        alpha=0.4,
        label=f"Група {k}",
    )
idx = np.argsort(score)[:10]
plt.scatter(
    a.carat.iloc[idx],
    a.price.iloc[idx],
    s=55,
    facecolors="none",
    edgecolors="red",
    label="Перша десятка",
)
plt.xlabel("Маса, карати")
plt.ylabel("Ціна, дол. США")
plt.legend()
save("Ціна й маса нетипових діамантів")
plt.hist(score, bins=60)
plt.axvline(score[idx[-1]], color="red", label="Межа першої десятки")
plt.legend()
plt.xlabel("Оцінка Isolation Forest")
plt.ylabel("Кількість")
save("Розподіл оцінок ізоляції")
