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


import yaml, torch, sys

root = Path.cwd()
disk = Path("D:/Temp/Zadumin_AI10")
os.environ.update(
    YOLO_CONFIG_DIR=str(disk / "settings"),
    YOLO_AUTOINSTALL="false",
    YOLO_OFFLINE="true",
)
os.chdir("data")
from ultralytics import YOLO, YOLOE

cfg = yaml.safe_load(
    (disk / "carparts-seg.yaml").read_text(encoding="utf8")
)
cfg.pop("download", None)
cfg["path"] = disk.as_posix()
names = list(cfg["names"].values())
for key, ns in [
    ("plain", names),
    (
        "prompt",
        [
            ("vehicle " + n.replace("_", " "))
            .replace("back glass", "rear windshield")
            .replace("front glass", "front windshield")
            .replace("light", "lamp")
            .replace("wheel", "wheel with tire")
            for n in names
        ],
    ),
]:
    (disk / (key + ".yaml")).write_text(
        yaml.safe_dump(dict(cfg, names=ns))
    )
args = dict(
    device=0,
    workers=0,
    batch=32,
    imgsz=320,
    project=str(disk / "runs"),
    exist_ok=True,
    verbose=False,
)
if "train" in sys.argv:
    model = YOLO("yolo26n.pt")
    model.train(
        data=str(disk / "plain.yaml"),
        epochs=50,
        patience=15,
        seed=42,
        name="parts_fast",
        cache="ram",
        mosaic=0.0,
        close_mosaic=0,
        amp=True,
        plots=False,
        **args
    )
else:
    args["batch"] = 4
    for key in sys.argv[1:]:
        model = (
            YOLO(str(disk / "runs/parts_fast/weights/best.pt"))
            if key == "tuned"
            else YOLOE("yoloe-26s.yaml").load("yoloe-26s-seg.pt")
        )
        data = "prompt" if key == "prompt" else "plain"
        r = model.val(
            data=str(disk / (data + ".yaml")),
            split="test",
            plots=True,
            name=key,
            **args
        )
        df = pd.DataFrame(
            [
                dict(
                    model=key,
                    P=r.box.mp,
                    R=r.box.mr,
                    mAP50=r.box.map50,
                    mAP=r.box.map,
                )
            ]
        )
        print(df)
        df.to_csv(root / "results" / (key + ".csv"), index=False)
        pd.DataFrame(
            {
                "class": [names[i] for i in r.box.ap_class_index],
                "P": r.box.p,
                "R": r.box.r,
                "AP50": r.box.ap50,
                "AP": r.box.ap,
            }
        ).to_csv(root / "results" / (key + "_class.csv"), index=False)
        np.savetxt(
            root / "results" / (key + "_cm.csv"),
            r.confusion_matrix.matrix,
            delimiter=",",
        )
