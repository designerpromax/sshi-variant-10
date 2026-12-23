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


# Повнота вибірки і квантили
d = pd.read_csv("data/mpg.csv")
cols = ["mpg", "weight", "horsepower", "displacement", "acceleration"]
a = d[cols]
summary = a.quantile([0.25, 0.5, 0.75]).T
summary.columns = ["Q1", "median", "Q3"]
summary["missing"] = a.isna().sum()
summary["IQR"] = summary.Q3 - summary.Q1
summary["outside"] = (
    (a < summary.Q1 - 1.5 * summary.IQR)
    | (a > summary.Q3 + 1.5 * summary.IQR)
).sum()
export("quartiles", summary.reset_index())
for col, ylabel in [
    ("mpg", "Миль на галон"),
    ("weight", "Маса, фунти"),
    ("horsepower", "Потужність, к. с."),
]:
    groups = list(d.groupby("origin"))
    plt.boxplot(
        [g[col].dropna() for name, g in groups],
        tick_labels=[name for name, g in groups],
        patch_artist=True,
    )
    plt.ylabel(ylabel)
    plt.xlabel("Походження")
    save("Розподіл за походженням — " + col)
# Порівняння ранніх і пізніх моделей
d["period"] = pd.cut(
    d.model_year,
    [69, 74, 78, 82],
    labels=["1970–1974", "1975–1978", "1979–1982"],
)
export(
    "periods",
    d.groupby(["period", "origin"], observed=True)
    .agg(
        N=("mpg", "size"),
        mpg=("mpg", "mean"),
        weight=("weight", "mean"),
        hp=("horsepower", "mean"),
    )
    .reset_index(),
)
for col, xlabel in [
    ("weight", "Маса, фунти"),
    ("horsepower", "Потужність, к. с."),
    ("displacement", "Робочий об’єм, куб. дюйми"),
]:
    for name, g in d.groupby("period", observed=True):
        plt.scatter(g[col], g.mpg, s=16, alpha=0.65, label=name)
    plt.legend()
    plt.xlabel(xlabel)
    plt.ylabel("Миль на галон")
    save("Залежність економічності від " + col)
# Перевірка гіпотез методом залишків
from sklearn.linear_model import LinearRegression

r = d[cols + ["model_year"]].dropna()
pairs = []
for feature, controls in [
    ("model_year", ["weight", "horsepower"]),
    ("horsepower", ["weight"]),
    ("weight", ["horsepower", "model_year"]),
]:

    def residual(col):
        return r[col] - LinearRegression().fit(
            r[controls], r[col]
        ).predict(r[controls])

    pairs.append(
        [
            feature,
            len(r),
            r[feature].corr(r.mpg),
            residual(feature).corr(residual("mpg")),
        ]
    )
export(
    "partial",
    pd.DataFrame(pairs, columns=["factor", "N", "raw", "adjusted"]),
)
counts = pd.crosstab(d.model_year + 1900, d.origin)
counts.plot.bar(stacked=True, rot=45)
plt.legend(title="Походження")
plt.ylabel("Автомобілі")
plt.xlabel("Рік")
save("Склад вибірки за модельним роком")
