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


# Повна перевірка 53 940 діамантів
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

d = pd.read_csv("data/diamonds.csv")
a = d["carat depth table price x y z".split()].copy()
invalid = a[["x", "y", "z"]].eq(0).any(axis=1)
a[["carat", "price"]] = np.log1p(a[["carat", "price"]])
x = StandardScaler().fit_transform(a)
rows = []
for seed in [0, 1, 2, 3, 42]:
    score = (
        IsolationForest(random_state=seed, n_estimators=100)
        .fit(x)
        .score_samples(x)
    )
    rank = np.argsort(score)
    rows.append(
        [
            seed,
            *[
                int(invalid.iloc[rank[:m]].sum())
                for m in [10, 50, 100, 500, 1000]
            ],
        ]
    )
r = pd.DataFrame(
    rows, columns=["seed", "K10", "K50", "K100", "K500", "K1000"]
)
export("budgets", r)
for values in rows:
    plt.plot(
        [10, 50, 100, 500, 1000],
        values[1:],
        marker="o",
        label=str(values[0]),
    )
plt.xscale("log")
plt.ylim(-0.5, 21)
plt.legend(title="Seed")
plt.xlabel("Перевірені записи")
plt.ylabel("Виявлено нульових розмірів із 20")
save("Бюджет перевірки та виявлені нульові розміри")
# Розподіл рангів відомих порушень
d["position"] = pd.Series(score).rank(method="first")
r = d.loc[
    invalid, ["carat", "price", "x", "y", "z", "position"]
].sort_values("position")
export("invalid", r.reset_index())
plt.scatter(r.carat, r.position)
plt.xlabel("Маса, карати")
plt.ylabel("Місце у рейтингу, seed 42")
save("Ранги фізично неможливих записів")
