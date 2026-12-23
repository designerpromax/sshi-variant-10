from pathlib import Path
import os, yaml
import numpy as np, pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

os.chdir(Path(__file__).resolve().parents[1])
names = yaml.safe_load(
    Path("D:/Temp/Zadumin_AI10/plain.yaml").read_text()
)["names"]
pd.DataFrame({"name": names}).to_csv("results/labels.csv", index=False)
cm = np.loadtxt("results/tuned_cm.csv", delimiter=",")
plt.figure(figsize=(11, 9))
labels = names + ["фон"]
sns.heatmap(
    cm / np.maximum(1, cm.sum(0)),
    xticklabels=labels,
    yticklabels=labels,
    cmap="Blues",
    vmin=0,
    vmax=1,
)
plt.xlabel("Еталонний клас")
plt.ylabel("Прогнозований клас")
plt.xticks(rotation=75, ha="right")
plt.tight_layout()
plt.savefig("plots/Матриця YOLO26n за еталонними класами.png", dpi=300)
d = pd.concat(
    [
        pd.read_csv("results/" + tag + ".csv")
        for tag in ["plain", "prompt", "tuned"]
    ]
)
print(d.round(5).to_string(index=False))
print(
    pd.read_csv("results/thresholds.csv").round(4).to_string(index=False)
)
print("Epochs:", len(pd.read_csv("results/training.csv")))
