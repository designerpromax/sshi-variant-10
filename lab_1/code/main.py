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


d = pd.read_csv("data/mpg.csv")
x = d.drop(columns=["name", "mpg"])
y = d[["mpg"]]
for name, t in [
    ("X", x),
    ("y", y),
    ("stats", d.describe()),
    ("corr", d.corr(numeric_only=True)),
]:
    t.to_csv("results/" + name + ".csv")
years = x.model_year.unique()
print(years, x.isna().sum(), d.corr(numeric_only=True).mpg)
y.mpg.plot.hist(
    bins=18, title="Розподіл економічності", edgecolor="white"
)
plt.xlabel("Миль на галон")
plt.ylabel("Кількість автомобілів")
save("Розподіл mpg")
g = d.groupby(["model_year", "origin"]).mean(numeric_only=True)
g.to_csv("results/means.csv")
labels = [
    "Миль на галон",
    "Циліндри",
    "Об’єм, куб. дюйми",
    "Потужність, к. с.",
    "Маса, фунти",
    "Розгін, с",
]
for mode in range(2):
    fig, axes = plt.subplots(3, 2, figsize=(10, 9))
    for ax, col, l in zip(axes.flat, g.columns, labels):
        if mode:
            g[col].unstack().plot(ax=ax, marker=".", legend=False)
            ax.set_xlabel("Рік (19xx)")
        else:
            ax.hist(
                d.loc[d.model_year == years[0], col].dropna(), bins=8
            )
            ax.set_ylabel("Кількість")
        ax.set_title(l)
    if mode:
        axes[0, 0].legend()
    save(
        [
            "Характеристики автомобілів 1970 року",
            "Середні показники за роками та походженням",
        ][mode]
    )
