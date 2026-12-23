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


# Вплив невідомих категорій
from main import a, b, t, v

unknown = pd.Series(False, index=b.index)
for col in ["trany", "VClass"]:
    unknown |= ~b[col].isin(a[col]) & b[col].notna()
r = b.copy()
r["residual"] = v - t
r["absolute"] = abs(v - t)
r["truth"] = t
r["prediction"] = v
r["unknown"] = unknown
export(
    "categories",
    r.groupby("unknown")
    .absolute.agg(["size", "mean", "max"])
    .reset_index(),
)
# Пошук систематичного зміщення
r["range"] = pd.cut(
    t,
    [-np.inf, 15, 25, 35, 50, np.inf],
    labels=["≤15", "16–25", "26–35", "36–50", ">50"],
)
m = (
    r.groupby("range", observed=True)
    .agg(
        N=("truth", "size"),
        bias=("residual", "mean"),
        MAE=("absolute", "mean"),
        maximum=("absolute", "max"),
    )
    .reset_index()
)
export("ranges", m)
m.plot.bar(x="range", y=["bias", "MAE"], rot=0)
plt.legend(["Зміщення", "MAE"])
plt.xlabel("Фактичний пробіг на галон")
plt.ylabel("Милі на галон")
save("Зміщення прогнозу за інтервалами")
q = r.nlargest(5, "absolute")
export(
    "misses",
    q[
        ["city08", "highway08", "truth", "prediction", "absolute"]
    ].reset_index(),
)
plt.hist(r.residual, bins=65)
plt.xlabel("Прогноз мінус факт")
plt.ylabel("Кількість")
save("Гістограма залишків регресії")
