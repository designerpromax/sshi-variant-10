from pathlib import Path
import os, yaml

root = Path(__file__).resolve().parents[1]
disk = Path("D:/Temp/Zadumin_AI10")
os.environ.update(
    YOLO_CONFIG_DIR=str(disk / "settings"),
    YOLO_AUTOINSTALL="false",
    YOLO_OFFLINE="true",
)
os.chdir(root / "data")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ultralytics import YOLO, YOLOE
import pandas as pd

# Спільні зображення і спільний поріг
names = yaml.safe_load((disk / "plain.yaml").read_text())["names"]
files = sorted(
    f
    for f in (disk / "images/test").iterdir()
    if f.suffix.lower() in [".jpg", ".png", ".jpeg"]
)
index = [0, 100, 200]
rows = []
fig, axes = plt.subplots(3, 2, figsize=(10, 12))
for col, key in enumerate(["plain", "tuned"]):
    if col == 0:
        model = YOLOE("yoloe-26s.yaml").load("yoloe-26s-seg.pt")
        model.set_classes(names)
    else:
        model = YOLO(str(root / "results/best.pt"))
    for i, j in enumerate(index):
        f = files[j]
        label = disk / "labels/test" / (f.stem + ".txt")
        count = len(label.read_text().splitlines())
        r = model.predict(
            f, conf=0.25, imgsz=320, device=0, verbose=False
        )[0]
        axes[i, col].imshow(r.plot(labels=False)[:, :, ::-1])
        axes[i, col].set_title(f"№{j} • {key} • рамок {len(r.boxes)}")
        axes[i, col].axis("off")
        rows.append([j, key, count, len(r.boxes), r.verbose()])
d = pd.DataFrame(
    rows, columns=["index", "model", "reference", "boxes", "classes"]
)
d.to_csv(root / "results/examples.csv", index=False)
print(d.to_string(index=False))
plt.tight_layout()
plt.savefig(
    root / "plots/Прогнози двох детекторів на тих самих фото.png",
    dpi=300,
)
