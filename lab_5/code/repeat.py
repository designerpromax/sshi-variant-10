from pathlib import Path
import subprocess, sys, tempfile, shutil
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
# Ізоляція повторного навчання
with tempfile.TemporaryDirectory() as tmp:
    temp = Path(tmp)
    for name in ["code", "data", "plots", "results"]:
        (temp / name).mkdir()
    shutil.copy(root / "data/gray96.npz", temp / "data")
    shutil.copy(root / "code/main.py", temp / "code")
    subprocess.run(
        [sys.executable, str(temp / "code/main.py")], check=True
    )
    assert (root / "results/split.csv").read_bytes() == (
        temp / "results/split.csv"
    ).read_bytes()
    for name in ["detail", "metrics"]:
        shutil.copy(
            temp / "results" / (name + ".csv"),
            root / "results" / ("repeat_" + name + ".csv"),
        )
# Перевірка відтворення та графіки
a = pd.read_csv(root / "results/repeat_detail.csv")
for col, caption in [
    ("loss", "Перехресна ентропія"),
    ("accuracy", "Частка правильних рішень"),
]:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (mode, g) in zip(axes, a.groupby("model")):
        ax.plot(g.epoch, g["train_" + col], label="Навчання")
        ax.plot(g.epoch, g["val_" + col], label="Валідація")
        ax.set(xlabel="Епоха", ylabel=caption, title=mode)
        ax.legend()
    plt.tight_layout()
    plt.savefig(
        root / "plots" / (caption + " за десять епох.png"), dpi=300
    )
b = pd.read_csv(root / "results/metrics.csv")
c = pd.read_csv(root / "results/repeat_metrics.csv")
print("F1 difference", c.F1 - b.F1)
print(a.loc[a.groupby("model").val_loss.idxmin()].to_string(index=False))
