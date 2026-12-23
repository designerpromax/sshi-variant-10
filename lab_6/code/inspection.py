from pathlib import Path
import os, sys, yaml

root = Path(__file__).resolve().parents[1]
disk = Path("D:/Temp/Zadumin_AI10")
os.environ.update(
    YOLO_CONFIG_DIR=str(disk / "settings"),
    YOLO_AUTOINSTALL="false",
    YOLO_OFFLINE="true",
)
os.chdir(root / "data")
import numpy as np, pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ultralytics import YOLO, YOLOE
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
)
from PIL import Image
from matplotlib.patches import Rectangle


def save(s):
    plt.tight_layout()
    plt.savefig(
        root / "plots" / (s + ".png"), dpi=300, bbox_inches="tight"
    )
    plt.close()


def label(f):
    return disk / "labels" / f.parent.name / (f.stem + ".txt")


def objects(f):
    if not label(f).exists():
        return []
    data = []
    for row in label(f).read_text().splitlines():
        v = np.fromstring(row, sep=" ")
        pts = v[1:].reshape(-1, 2)
        data.append((int(v[0]), pts.min(0), pts.max(0)))
    return data


names = yaml.safe_load((disk / "plain.yaml").read_text())["names"]
files = sorted(
    f
    for f in (disk / "images/test").iterdir()
    if f.suffix.lower() in [".jpg", ".png", ".jpeg"]
)
assert len(files) == 276
if "plain" in sys.argv:
    train = sorted(
        f
        for f in (disk / "images/train").iterdir()
        if f.suffix.lower() in [".jpg", ".png", ".jpeg"]
    )
    f = train[0]
    r = YOLO("yolo26n.pt").predict(
        f, conf=0.25, device=0, verbose=False
    )[0]
    print("COCO", f.name, r.verbose())
    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    ax[0].imshow(Image.open(f))
    for c, lo, hi in objects(f):
        ax[0].add_patch(
            Rectangle(
                lo * r.orig_shape[::-1],
                *((hi - lo) * r.orig_shape[::-1]),
                fill=False,
                color="#FFBA28",
                lw=1.2,
            )
        )
    ax[0].set_title("Розмітка деталей")
    ax[1].imshow(r.plot()[:, :, ::-1])
    ax[1].set_title("Виявлення готової YOLO26n")
    for a in ax:
        a.axis("off")
    save("Розмітка carparts та прогноз COCO")
    model = YOLOE("yoloe-26s.yaml").load("yoloe-26s-seg.pt")
    model.set_classes(names)
    key = "plain"
else:
    model = YOLO(str(disk / "runs/parts_fast/weights/best.pt"))
    key = "tuned"
results = model.predict(
    [str(f) for f in files],
    conf=0.001,
    imgsz=320,
    batch=4,
    device=0,
    verbose=False,
    stream=True,
)
rows = []
for r in results:
    f = Path(r.path)
    wheel = r.boxes.conf[r.boxes.cls == 22].cpu().numpy()
    rows.append(
        [
            f.name,
            int(any(c == 22 for c, *_ in objects(f))),
            float(wheel.max(initial=0)),
        ]
    )
df = pd.DataFrame(rows, columns=["file", "truth", "score"])
df.to_csv(root / "results" / ("wheel_" + key + ".csv"), index=False)
print(
    "Images",
    df.truth.value_counts(),
    "AP",
    average_precision_score(df.truth, df.score),
)
if key == "tuned":
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for i, chunk in enumerate(
        [
            df[df.truth == 1].nsmallest(1, "score"),
            df[df.truth == 0].nlargest(1, "score"),
        ]
    ):
        row = chunk.iloc[0]
        f = disk / "images/test" / row.file
        img = Image.open(f)
        axes[i, 0].imshow(img)
        for c, lo, hi in objects(f):
            if c == 22:
                axes[i, 0].add_patch(
                    Rectangle(
                        lo * img.size,
                        *((hi - lo) * img.size),
                        fill=False,
                        color="orange",
                        lw=2,
                    )
                )
        axes[i, 0].set_title(
            "Еталон • "
            + ("колесо присутнє" if not i else "колеса немає")
        )
        r = model.predict(
            f, imgsz=320, classes=[22], conf=0.25, verbose=False
        )[0]
        axes[i, 1].imshow(r.plot()[:, :, ::-1])
        axes[i, 1].set_title("Прогноз • оцінка %.3f" % row.score)
    for a in axes.flat:
        a.axis("off")
    save("Граничні випадки виявлення колеса")
    a = pd.read_csv(disk / "runs/parts_fast/results.csv")
    a.to_csv(root / "results/training.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, cols, yl in zip(
        axes,
        [
            ["train/box_loss", "val/box_loss"],
            ["metrics/mAP50(B)", "metrics/mAP50-95(B)"],
        ],
        ["Втрати локалізації", "Середня точність"],
    ):
        for c, leg in zip(
            cols,
            (
                ["Навчання", "Валідація"]
                if "loss" in cols[0]
                else ["mAP50", "mAP50–95"]
            ),
        ):
            ax.plot(a.epoch, a[c], label=leg)
        ax.set_xlabel("Епоха")
        ax.set_ylabel(yl)
        ax.legend()
    save("Навчання YOLO26n")
    metrics = []
    for tag in ["plain", "tuned"]:
        tb = pd.read_csv(root / "results" / ("wheel_" + tag + ".csv"))
        y = tb.truth.to_numpy().astype(bool)
        scores = tb.score.to_numpy()
        pr, rc, _ = precision_recall_curve(y, scores)
        ap = average_precision_score(y, scores)
        plt.step(rc, pr, label=f"{tag} AP={ap:.3f}")
        for t in [0.1, 0.25, 0.4, 0.6, 0.8]:
            sel = scores >= t
            metrics.append(
                [tag, t, ap, sum(sel & y), sum(sel & ~y), sum(~sel & y)]
            )
    plt.xlabel("Повнота")
    plt.ylabel("Точність")
    plt.legend()
    save("Виявлення фото з колесом за максимальним балом")
    pd.DataFrame(
        metrics, columns="model threshold AP TP FP FN".split()
    ).to_csv(root / "results/thresholds.csv", index=False)
