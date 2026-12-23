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


# Покласова діагностика PathMNIST
d = np.load("D:/Temp/Zadumin_AI10/pathmnist_64.npz")
labels = d["test_labels"].ravel()
x = d["test_images"]
ix = np.load("results/train_indices.npy")
assert len(np.unique(ix)) == 20000
y = d["train_labels"].ravel()[ix]
fig, axes = plt.subplots(3, 3, figsize=(7, 7))
for i, ax in enumerate(axes.flat):
    ax.imshow(x[np.where(labels == i)[0][0]])
    ax.set_title(f"Клас {i} • n={sum(labels==i)}")
    ax.axis("off")
save("Фрагменти дев’яти класів PathMNIST")
tab = pd.DataFrame(
    {
        "class": np.arange(9),
        "train": np.bincount(y),
        "test": np.bincount(labels),
    }
)
for m in ["frozen", "full"]:
    cm = np.loadtxt("results/" + m + ".csv", delimiter=",")
    assert np.array_equal(cm.sum(1), tab.test)
    tab[m] = np.diag(cm) / cm.sum(1)
tab["delta"] = tab.full - tab.frozen
export("tissues", tab)
tab.plot.bar(x="class", y=["frozen", "full"], rot=0)
plt.xlabel("Клас тканини")
plt.ylabel("Повнота")
save("Покласова повнота ResNet-18")
a = pd.read_csv("results/classification.csv")
for col in ["accuracy", "macroF1"]:
    a.pivot(index="epoch", columns="mode", values=col).plot(
        marker="o", xticks=[1, 2, 3]
    )
    plt.xlabel("Епоха")
    plt.ylabel(col)
    plt.legend(title="Режим")
    save("Зміна " + col + " у ResNet-18")
# Деталі автомобілів за класами
scores = pd.concat(
    [
        pd.read_csv("results/" + m + "_class.csv")
        .set_index("class")
        .AP.rename(m)
        for m in ["plain", "prompt", "tuned"]
    ],
    axis=1,
)
scores["gain"] = scores.tuned - scores[["plain", "prompt"]].max(axis=1)
export(
    "det_gain", scores.sort_values("gain", ascending=False).reset_index()
)
scores.sort_values("tuned")[["plain", "prompt", "tuned"]].plot.barh(
    figsize=(9, 9)
)
plt.xlabel("AP за IoU від 0,50 до 0,95")
plt.ylabel("Деталь")
save("Порівняння детекторів за класами")
# Порогове рішення та вибір ціни помилки
t = pd.read_csv("results/thresholds.csv")
a = t[t.model == "tuned"].copy()
for ratio in [1, 2, 5]:
    a["cost" + str(ratio)] = ratio * a.FP + a.FN
export(
    "tradeoff", a[["threshold", "FP", "FN", "cost1", "cost2", "cost5"]]
)
a.plot(x="threshold", y=["cost1", "cost2", "cost5"], marker="o")
plt.xlabel("Поріг впевненості")
plt.ylabel("Зважена сума помилок")
plt.legend(["FP + FN", "2FP + FN", "5FP + FN"])
save("Вибір порога за різної вартості помилки")
w = pd.read_csv("results/wheel_tuned.csv")
for value, g in w.groupby("truth"):
    plt.hist(
        g.score,
        bins=np.linspace(0, 1, 21),
        alpha=0.6,
        label=["Без колеса", "З колесом"][value],
    )
plt.xlabel("Максимальна впевненість")
plt.ylabel("Фото")
plt.legend()
save("Розподіл балів наявності колеса")
