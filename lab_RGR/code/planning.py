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


# Порівняння результатів двох версій обробника
a = pd.read_csv("results/initial_probes.csv")
b = pd.read_csv("results/probes.csv")
r = a.merge(
    b,
    on=["model", "id", "query"],
    suffixes=("_old", "_new"),
    validate="one_to_one",
)
assert len(r) == 24
export(
    "fixed",
    r.loc[
        r.correct_old != r.correct_new,
        ["model", "id", "actual_old", "response_old", "response_new"],
    ],
)
d = r.groupby("model")[["correct_old", "correct_new"]].sum()
d.plot.bar(rot=0)
plt.legend(["До зміни", "Після зміни"])
plt.ylabel("Збіги з 12")
plt.xlabel("Qwen2.5")
save("Вплив нормалізації ваги на додаткові перевірки")
# Оцінка кількості незалежних спостережень
from math import ceil

rows = []
for p in [0.5, 0.8, 0.9, 0.95]:
    for eps in [0.1, 0.05, 0.025]:
        rows.append([p, eps, ceil(1.96**2 * p * (1 - p) / eps**2)])
r = pd.DataFrame(rows, columns=["p", "error", "N"])
export("plan", r)
r.pivot(index="p", columns="error", values="N").plot.bar(rot=0)
plt.ylabel("Потрібні звернення")
plt.xlabel("Планова точність")
plt.legend(title="Похибка")
save("Залежність обсягу перевірки від точності оцінки")
