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


# Розподіл класів та стандартизація
from sklearn.datasets import load_wine
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    learning_curve,
    cross_val_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.inspection import permutation_importance
from sklearn.metrics import classification_report

a = load_wine(as_frame=True).frame
x, t, y, v = train_test_split(
    a.drop(columns="target"),
    a.target,
    test_size=0.2,
    random_state=42,
    stratify=a.target,
)
export(
    "balance",
    pd.DataFrame(
        {"train": y.value_counts(), "test": v.value_counts()}
    ).reset_index(),
)
cv = StratifiedKFold(5, shuffle=True, random_state=42)
rows = []
for scale in [False, True]:
    model = make_pipeline(
        StandardScaler() if scale else "passthrough", SVC(C=10)
    )
    acc = cross_val_score(model, x, y, cv=cv)
    rows.append([scale, *acc, acc.mean(), acc.std()])
export(
    "scale",
    pd.DataFrame(rows, columns="scaled V1 V2 V3 V4 V5 mean sd".split()),
)
# Крива навчання найкращої за CV моделі
n, tr, va = learning_curve(
    model,
    x,
    y,
    cv=cv,
    train_sizes=np.linspace(0.2, 1, 5),
    shuffle=True,
    random_state=42,
)
export(
    "learning",
    pd.DataFrame(
        {
            "n": n,
            "training": tr.mean(1),
            "validation": va.mean(1),
            "sd": va.std(1),
        }
    ),
)
for mat, name in [(tr, "Навчання"), (va, "Валідація")]:
    plt.errorbar(
        n,
        mat.mean(1),
        yerr=mat.std(1),
        marker="o",
        capsize=4,
        label=name,
    )
plt.legend()
plt.xlabel("Навчальні приклади")
plt.ylabel("Точність")
save("Крива навчання SVC")
# Локалізація помилок і перестановочна важливість
model.fit(x, y)
pred = model.predict(t)
errors = t.loc[
    pred != v, ["alcohol", "flavanoids", "color_intensity"]
].copy()
errors["truth"] = v[pred != v]
errors["prediction"] = pred[pred != v]
export("errors", errors.reset_index())
imp = permutation_importance(model, t, v, n_repeats=40, random_state=42)
b = pd.Series(imp.importances_mean, index=x.columns).sort_values()
b.plot.barh()
plt.xlabel("Зниження accuracy після перестановки")
save("Чутливість прогнозу SVC до ознак")
export(
    "importance",
    b.sort_values(ascending=False).rename("drop").reset_index(),
)
for col in ["alcohol", "flavanoids"]:
    plt.boxplot(
        [x.loc[y == i, col] for i in range(3)],
        tick_labels=["0", "1", "2"],
    )
    plt.xlabel("Сорт")
    plt.ylabel(col)
    save("Розподіл за сортами — " + col)
