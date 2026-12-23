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


# Невизначеність оцінок за матрицею невідповідностей
from scipy.stats import binomtest

metrics = pd.read_csv("results/metrics.csv")
rows = []
for row in metrics.itertuples():
    for kind, ok, total in [
        ("recall", row.TP, row.TP + row.FN),
        ("specificity", row.TN, row.TN + row.FP),
        ("precision", row.TP, row.TP + row.FP),
    ]:
        lo, hi = binomtest(ok, total).proportion_ci(method="wilson")
        rows.append([row.method, kind, ok, total, ok / total, lo, hi])
d = pd.DataFrame(
    rows, columns="model metric hits total value low high".split()
)
export("intervals", d)
for i, (name, g) in enumerate(d.groupby("model")):
    plt.errorbar(
        np.arange(3) + 0.08 * (i - 1),
        g.value,
        yerr=[g.value - g.low, g.high - g.value],
        fmt="o",
        capsize=4,
        label=name,
    )
plt.xticks(range(3), ["Чутливість", "Специфічність", "Точність"])
plt.legend(loc="center left")
plt.ylabel("Частка")
plt.ylim(0.15, 1.05)
save("Інтервали Вілсона для трьох мереж")
# Порівняння помилок за співвідношеннями штрафів
for row in metrics.itertuples():
    x = np.arange(1, 41)
    plt.plot(x, row.FP + row.FN * x, label=row.method)
plt.xlabel("Ціна одного пропуску в одиницях FP")
plt.ylabel("Сумарний штраф")
plt.legend()
save("Вплив ціни пропуску на вибір моделі")
