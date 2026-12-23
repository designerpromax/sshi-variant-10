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


import torch, hashlib, time
from torchvision.models import resnet18
from torch import nn
from torch.utils.data import Subset, DataLoader, TensorDataset
from sklearn.metrics import confusion_matrix, f1_score

path = Path("D:/Temp/Zadumin_AI10/pathmnist_64.npz")
with path.open("rb") as f:
    assert (
        hashlib.file_digest(f, "md5").hexdigest()
        == "55aa9c1e0525abe5a6b9d8343a507616"
    )
d = np.load(path)
idx = np.random.default_rng(42).choice(
    len(d["train_labels"]), 20000, replace=False
)
# Keep only selected images in RAM after streaming the archive.
import zipfile

with zipfile.ZipFile(path) as z, z.open("train_images.npy") as f:
    version = np.lib.format.read_magic(f)
    shape, _, dtype = np.lib.format.read_array_header_1_0(f)
    x = np.empty((20000, *shape[1:]), dtype)
    for start in range(0, shape[0], 1000):
        chunk = np.frombuffer(
            f.read(1000 * np.prod(shape[1:]).item()), dtype
        ).reshape(-1, *shape[1:])
        mask = (idx >= start) & (idx < start + len(chunk))
        x[mask] = chunk[idx[mask] - start]
labels = d["train_labels"].flatten()[idx]
train = Subset(
    TensorDataset(torch.from_numpy(x), torch.LongTensor(labels)),
    range(len(idx)),
)
np.save("results/train_indices.npy", idx)
test = TensorDataset(
    torch.from_numpy(d["test_images"]),
    torch.LongTensor(d["test_labels"].flatten()),
)
print(len(train), len(test))
torch.backends.cudnn.deterministic = True
mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")[:, None, None]
sd = torch.tensor([0.229, 0.224, 0.225], device="cuda")[:, None, None]


def prep(x):
    return (x.cuda().permute(0, 3, 1, 2) / 255 - mean) / sd


rows = []
for mode in ["frozen", "full"]:
    torch.manual_seed(42)
    net = resnet18()
    net.load_state_dict(
        torch.load(
            "data/resnet18.pth", map_location="cpu", weights_only=True
        )
    )
    net.requires_grad_(mode == "full")
    net.fc = nn.Linear(512, 9)
    net.cuda()
    opt = (
        torch.optim.Adam(net.fc.parameters(), lr=0.001)
        if mode == "frozen"
        else torch.optim.AdamW(
            [
                dict(params=list(net.parameters())[:-2], lr=0.0001),
                dict(params=net.fc.parameters(), lr=0.001),
            ]
        )
    )
    start = time.time()
    for ep in range(3):
        net.train(mode == "full")
        net.fc.train()
        for a, b in DataLoader(train, 32, shuffle=True):
            opt.zero_grad()
            loss = nn.functional.cross_entropy(net(prep(a)), b.cuda())
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pred = torch.cat(
                [
                    net(prep(a)).argmax(1).cpu()
                    for a, b in DataLoader(test, 64)
                ]
            ).numpy()
        t = test.tensors[1].numpy()
        rows.append(
            [
                mode,
                ep + 1,
                np.mean(pred == t),
                f1_score(t, pred, average="macro"),
                time.time() - start,
            ]
        )
        print(*rows[-1], flush=True)
        pd.DataFrame(
            rows, columns="mode epoch accuracy macroF1 seconds".split()
        ).to_csv("results/classification.csv", index=False)
    cm = confusion_matrix(t, pred)
    np.savetxt("results/" + mode + ".csv", cm, fmt="%d", delimiter=",")
    import seaborn as sns

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.xlabel("Прогнозований клас")
    plt.ylabel("Справжній клас")
    save("Матриця класифікації " + mode)
    np.fill_diagonal(cm, 0)
    errors = sorted(
        [(cm[i, j], i, j) for i, j in zip(*np.nonzero(cm))], reverse=True
    )[:10]
    pd.DataFrame(
        errors, columns=["count", "actual", "predicted"]
    ).to_csv("results/errors_" + mode + ".csv", index=False)
