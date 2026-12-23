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


# Розподіл даних за пацієнтами
import re, torch
from torch import nn
from sklearn.metrics import (
    precision_recall_curve,
    roc_curve,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

data = np.load("data/gray96.npz")
d = pd.read_csv("results/split.csv")
assert (d.file == data["names"]).all()
d["patient"] = [
    (
        Path(f).stem.split("_")[0]
        if "person" in f
        else re.match(r".*?IM-\d+", Path(f).stem)[0]
    )
    for f in d.file
]
assert not set(d.patient[d.split == "train"]) & set(
    d.patient[d.split == "val"]
)
export(
    "patients",
    d.groupby(["split", "label"])
    .patient.agg(["size", "nunique"])
    .reset_index(),
)
pd.crosstab(d.split, d.label).rename(
    columns={0: "NORMAL", 1: "PNEUMONIA"}
).plot.bar(rot=0)
plt.xlabel("Частина вибірки")
plt.ylabel("Знімки")
save("Баланс класів після поділу")
# Відновлення трьох збережених моделей
device = "cuda" if torch.cuda.is_available() else "cpu"
net = nn.Sequential(
    nn.Conv2d(1, 16, 5, 2, 2),
    nn.BatchNorm2d(16),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(16, 32, 3, padding=1),
    nn.BatchNorm2d(32),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(32, 64, 3, padding=1),
    nn.ReLU(),
    nn.AdaptiveAvgPool2d(4),
    nn.Flatten(),
    nn.Dropout(0.3),
    nn.Linear(1024, 2),
).to(device)
net.eval()
ids = d.index[d.split == "test"].to_numpy()
images = data["x"][ids]
y = d.label.values[ids]
x = torch.tensor(images, device=device).unsqueeze(1).float() / 127.5 - 1
r = []
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for model in ["CNN", "Weighted CE", "Sampler"]:
    net.load_state_dict(
        torch.load(
            "results/" + model + ".pt",
            weights_only=True,
            map_location=device,
        )
    )
    with torch.no_grad():
        score = (
            torch.cat(
                [net(batch).softmax(1)[:, 1] for batch in x.chunk(16)]
            )
            .cpu()
            .numpy()
        )
    tn, fp, fn, tp = confusion_matrix(y, score >= 0.5).ravel()
    roc = roc_auc_score(y, score)
    ap = average_precision_score(y, score)
    r.append([model, roc, ap, tn / (tn + fp), tp / (tp + fn)])
    fpr, tpr, _ = roc_curve(y, score)
    p, rec, _ = precision_recall_curve(y, score)
    axes[0].plot(fpr, tpr, label=model)
    axes[1].plot(rec, p, label=model)
for ax, xl, yl in zip(
    axes,
    ["Частка хибних спрацювань", "Повнота"],
    ["Чутливість", "Точність"],
):
    ax.set(xlabel=xl, ylabel=yl)
    ax.legend()
save("Криві ROC та точності й повноти")
export(
    "curves",
    pd.DataFrame(
        r, columns=["model", "ROC_AUC", "AP", "specificity", "recall"]
    ),
)
# Аналіз порогів для семплера
rows = []
for t in [0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99]:
    tn, fp, fn, tp = confusion_matrix(y, score >= t).ravel()
    rows.append([t, tn, fp, fn, tp, 2 * tp / (2 * tp + fp + fn)])
export(
    "cutoffs",
    pd.DataFrame(rows, columns="threshold TN FP FN TP F1".split()),
)
plt.plot(*np.array(rows)[:, [0, 2]].T, "o-", label="Хибні спрацювання")
plt.plot(*np.array(rows)[:, [0, 3]].T, "o-", label="Пропуски")
plt.xlabel("Поріг")
plt.ylabel("Знімки")
plt.legend()
save("Зміна кількості помилок за порогом")
# Приклади невідповідностей
fig, axes = plt.subplots(2, 3, figsize=(9, 6))
for ax, mask, title in zip(
    axes.flat,
    [(y == 0) & (score > 0.5)] * 3
    + [(y == 1) & (score < 0.5)] * 2
    + [(y == 1) & (score >= 0.5)],
    ["FP"] * 3 + ["FN"] * 2 + ["TP"],
):
    j = np.flatnonzero(mask)[0]
    ax.imshow(images[j], cmap="gray")
    ax.axis("off")
    ax.set_title(f"{title} • №{j}, p={score[j]:.3f}")
    score[j] = np.nan
save("Тестові знімки та прогноз семплера")
