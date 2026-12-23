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


# Структура категорій і пропуски
from main import d, x, a, b, y, t, p, v
from sklearn.base import clone
from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    r2_score,
)

export(
    "structure",
    pd.DataFrame(
        {
            "feature": x.columns,
            "distinct": x.nunique().values,
            "NA": x.isna().sum().values,
        }
    ),
)
for col in ["VClass", "trany"]:
    x[col].value_counts().head(10).sort_values().plot.barh()
    plt.xlabel("Кількість автомобілів")
    plt.ylabel("Категорія")
    save("Десять найчастіших категорій " + col)
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for axis, col in zip(ax, ["barrels08", "highway08"]):
    axis.hist(a[col], bins=35)
    axis.set_xlabel(col)
    axis.set_ylabel("Кількість")
save("Розподіли до перетворень")
c = p[0].named_transformers_
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for axis, val, name in zip(
    ax,
    [np.log1p(a.barrels08), c.scale.transform(a[["highway08"]]).ravel()],
    ["ln(1 + barrels08)", "Стандартизована highway08"],
):
    axis.hist(val, bins=35)
    axis.set_xlabel(name)
    axis.set_ylabel("Кількість")
save("Розподіли після перетворень")
# Прив’язка бінів до цільової змінної
bins = c.bins.transform(a[["city08"]]).toarray().argmax(1)
tab = (
    pd.DataFrame({"bin": bins, "city": a.city08, "target": y})
    .groupby("bin")
    .agg(
        N=("city", "size"),
        low=("city", "min"),
        high=("city", "max"),
        mean=("target", "mean"),
    )
)
export("bins", tab.reset_index())
tab["mean"].plot.bar(rot=0)
plt.xlabel("Індекс інтервалу city08")
plt.ylabel("Середня comb08")
save("Середній пробіг у групах city08")
# Внесок груп ознак без повторного поділу
rows = []
for name, remove in [
    ("full", []),
    ("no_log", ["log"]),
    ("no_city", ["bins"]),
    ("no_highway", ["scale"]),
    ("only_specs", ["log", "bins", "scale"]),
]:
    q = clone(p)
    q[0].set_params(**{key: "drop" for key in remove})
    z = q.fit(a, y).predict(b)
    rows.append(
        [
            name,
            mean_absolute_error(t, z),
            root_mean_squared_error(t, z),
            r2_score(t, z),
        ]
    )
export(
    "ablation", pd.DataFrame(rows, columns="mode MAE RMSE R2".split())
)
plt.scatter(t, v - t, s=6, alpha=0.3)
plt.axhline(0, color="black")
plt.xlabel("Фактичне comb08")
plt.ylabel("Прогноз мінус факт")
save("Похибки за рівнем економічності")
# Перевірка перенесення на новіші моделі
mask = d.year <= 2015
pred = clone(p).fit(x[mask], d.comb08[mask]).predict(x[~mask])
err = pd.DataFrame(
    {"year": d.year[~mask], "error": abs(pred - d.comb08[~mask])}
)
export(
    "future",
    err.groupby("year")
    .error.agg(["size", "mean", "median", "max"])
    .reset_index(),
)
err.groupby("year").error.mean().plot(
    marker="o", xticks=range(2016, 2021)
)
plt.ylabel("MAE, миль на галон")
plt.xlabel("Рік випуску")
save("Прогноз після навчання за 1984–2015 роки")
