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


# Зіставлення прогнозів на тих самих текстах
from sklearn.metrics import f1_score
from scipy.stats import binomtest

b = pd.read_csv("results/predictions.csv")
y = b.label.to_numpy()
p = b["TF-IDF"].to_numpy()
q = b.E5.to_numpy()
g = pd.crosstab(p == y, q == y)
print("TF-IDF x E5", g)
print(
    "Exact paired p",
    binomtest(g.iloc[0, 1], g.iloc[0, 1] + g.iloc[1, 0]).pvalue,
)
b["length"] = b.text.str.split().str.len()
b["size"] = pd.cut(
    b.length, [0, 8, 15, 1000], labels=["1–8", "9–15", "16+"]
)
rows = []
for name, part in b.groupby("size", observed=True):
    rows.append(
        [
            name,
            len(part),
            *[
                f1_score(part.label, part[m], average="macro")
                for m in ["TF-IDF", "E5", "zero"]
            ],
        ]
    )
r = pd.DataFrame(rows, columns=["length", "N", "TF-IDF", "E5", "zero"])
export("lengths", r)
r.plot.bar(x="length", y=["TF-IDF", "E5", "zero"], rot=0)
plt.xlabel("Кількість слів")
plt.ylabel("Макро-F1")
save("Залежність класифікації від довжини твіту")
# Парна повторна вибірка для різниці макро-F1
rng = np.random.default_rng(42)


def macro(t, v):
    return np.mean(
        [
            2
            * ((t == i) & (v == i)).sum()
            / ((t == i).sum() + (v == i).sum())
            for i in [0, 1]
        ]
    )


diff = []
for repeat in range(2000):
    idx = rng.integers(0, len(y), len(y))
    diff.append(macro(y[idx], q[idx]) - macro(y[idx], p[idx]))
print("Bootstrap quantiles", np.quantile(diff, [0.025, 0.5, 0.975]))
plt.hist(diff, bins=35)
plt.axvline(0, color="red")
plt.xlabel("Різниця макро-F1 між E5 та TF-IDF")
plt.ylabel("Повтори")
save("Парна бутстреп-оцінка виграшу E5")
# Перевірка залежності від маркерів
flag = b.text.str.contains(r"#(?:not|irony|sarcasm)\b", case=False)
export(
    "tags",
    pd.DataFrame(
        {"marker": flag, "irony": y, "tf_ok": p == y, "e5_ok": q == y}
    )
    .groupby("marker")
    .agg(
        N=("irony", "size"),
        share=("irony", "mean"),
        tf=("tf_ok", "mean"),
        e5=("e5_ok", "mean"),
    )
    .reset_index(),
)
a = pd.read_csv("results/metrics.csv").tail(4)
a.plot.bar(x="method", y=["FP", "FN"], rot=0)
plt.xlabel("Метод")
plt.ylabel("Твіти")
plt.legend(["Хибна іронія", "Пропущена іронія"])
save("Помилки чотирьох способів класифікації")
s = pd.read_csv("results/search.csv")
s["number"] = s.groupby("method").cumcount() + 1
s.pivot(index="number", columns="method", values="P5").plot.bar(rot=0)
plt.xlabel("Запити 1–5 українською, 6–10 англійською")
plt.ylabel("P@5")
save("Результативність десяти пошукових запитів")
