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


import cv2, zipfile, re, torch, time
from torch import nn
from torch.utils.data import WeightedRandomSampler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    precision_recall_fscore_support,
    ConfusionMatrixDisplay,
    confusion_matrix,
)

cv2.setNumThreads(1)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(device)
cache = Path("data/gray96.npz")
if not cache.exists():
    with zipfile.ZipFile("D:/Temp/Zadumin_AI10/chest.zip") as z:
        names = sorted(
            s
            for s in z.namelist()
            if re.match("chest_xray/(train|val|test)/.+/.+jpeg$", s)
        )

        def read(s):
            im = cv2.imdecode(
                np.frombuffer(z.read(s), np.uint8),
                cv2.IMREAD_REDUCED_GRAYSCALE_4,
            )
            return cv2.resize(im, (96, 96), interpolation=cv2.INTER_AREA)

        np.savez(
            cache, x=np.stack([read(s) for s in names]), names=names
        )
data = np.load(cache)
names = data["names"]
y = np.array([int("PNEUMONIA" in s) for s in names])

# NORMAL2-IM-XXXX and IM-XXXX
groups = [
    (
        Path(s).stem.split("_")[0]
        if "person" in s
        else re.match(r".*?IM-\d+", Path(s).stem)[0]
    )
    for s in names
]
pool = np.where(["/test/" not in s for s in names])[0]
test = np.setdiff1d(np.arange(len(y)), pool)
from sklearn.model_selection import GroupShuffleSplit

tr, val = min(
    GroupShuffleSplit(500, test_size=0.15, random_state=42).split(
        pool, y[pool], np.array(groups)[pool]
    ),
    key=lambda p: abs(len(p[1]) / len(pool) - 0.15)
    + abs(y[pool[p[1]]].mean() - y[pool].mean()),
)
tr, val = pool[tr], pool[val]
print("train/val/test", *[np.bincount(y[i]) for i in (tr, val, test)])
pd.DataFrame(
    {
        "file": names,
        "label": y,
        "split": np.where(
            np.isin(np.arange(len(y)), tr),
            "train",
            np.where(np.isin(np.arange(len(y)), val), "val", "test"),
        ),
    }
).to_csv("results/split.csv", index=False)
X = (
    torch.tensor(data["x"], device=device).unsqueeze(1).float() / 127.5
    - 1
)
Y = torch.tensor(y, device=device)
weights = 1 / np.bincount(y[tr])
rows = []
hist = []
detail = []
for mode in ["CNN", "Weighted CE", "Sampler"]:
    torch.manual_seed(42)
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
    loss = nn.CrossEntropyLoss(
        weight=(
            torch.tensor(weights, device=device, dtype=torch.float)
            if mode == "Weighted CE"
            else None
        )
    )
    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    best = 1e9
    t = time.time()

    @torch.no_grad()
    def predict(ix):
        net.eval()
        return torch.cat([net(X[j]) for j in np.array_split(ix, 16)])

    for epoch in range(10):
        net.train()
        idx = (
            tr[list(WeightedRandomSampler(weights[y[tr]], len(tr)))]
            if mode == "Sampler"
            else tr[torch.randperm(len(tr)).numpy()]
        )
        for i in range(0, len(idx), 64):
            j = idx[i : i + 64]
            opt.zero_grad()
            l = loss(net(X[j]), Y[j])
            l.backward()
            opt.step()
        validation = predict(val)
        vl = nn.functional.cross_entropy(validation, Y[val]).item()
        train_pred = predict(tr)
        detail.append(
            [
                mode,
                epoch + 1,
                nn.functional.cross_entropy(train_pred, Y[tr]).item(),
                vl,
                (train_pred.argmax(1) == Y[tr]).float().mean().item(),
                (validation.argmax(1) == Y[val]).float().mean().item(),
            ]
        )
        hist.append([mode, epoch + 1, vl])
        if vl < best:
            best = vl
            torch.save(net.state_dict(), "results/" + mode + ".pt")
    net.load_state_dict(
        torch.load("results/" + mode + ".pt", weights_only=True)
    )
    pred = predict(test).argmax(1).cpu().numpy()
    rows.append(
        [
            mode,
            *precision_recall_fscore_support(
                y[test], pred, average="binary"
            )[:3],
            *confusion_matrix(y[test], pred).ravel(),
            time.time() - t,
        ]
    )
    ConfusionMatrixDisplay.from_predictions(
        y[test],
        pred,
        display_labels=["NORMAL", "PNEUMONIA"],
        colorbar=False,
    )
    plt.xlabel("Прогноз")
    plt.ylabel("Справжній клас")
    save("Матриця помилок " + mode)
r = pd.DataFrame(
    rows,
    columns="method precision recall F1 TN FP FN TP seconds".split(),
)
print(r.round(4).to_string(index=False))
r.to_csv("results/metrics.csv", index=False)
h = pd.DataFrame(hist, columns=["method", "epoch", "loss"])
pd.DataFrame(
    detail,
    columns="model epoch train_loss val_loss train_accuracy val_accuracy".split(),
).to_csv("results/detail.csv", index=False)
h.to_csv("results/history.csv", index=False)
h.pivot(index="epoch", columns="method", values="loss").plot()
plt.xlabel("Епоха")
plt.ylabel("Втрати на валідації")
save("Перевірка збіжності CNN")
