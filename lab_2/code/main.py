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


from sklearn.datasets import load_wine
from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import seaborn as sns

d = load_wine(as_frame=True).frame
d.to_csv("data/wine.csv", index=False)
print(d.shape, d.isna().sum().sum(), d.target.value_counts())
sns.scatterplot(
    data=d, x="alcohol", y="flavanoids", hue="target", palette="deep"
)
plt.xlabel("Вміст спирту")
plt.ylabel("Флавоноїди")
plt.legend(title="Клас")
save("Розподіл вин за двома ознаками")
X, T, y, v = train_test_split(
    d.drop(columns="target"),
    d.target,
    stratify=d.target,
    test_size=0.2,
    random_state=42,
)
rows = []
for name, m, grid in [
    ("LR", LogisticRegression(), dict(C=[0.1, 1, 10])),
    ("SVC", SVC(), dict(C=[0.1, 1, 10], kernel=["linear", "rbf"])),
    ("KNN", KNeighborsClassifier(), dict(n_neighbors=[3, 5, 7])),
    (
        "RF",
        RandomForestClassifier(random_state=42),
        dict(n_estimators=[50, 100]),
    ),
    (
        "XGB",
        XGBClassifier(n_jobs=2, random_state=42),
        dict(
            learning_rate=[0.05, 0.2],
            max_depth=[2, 4],
            n_estimators=[40, 80],
            subsample=[0.8, 1],
        ),
    ),
]:
    pipe = make_pipeline(StandardScaler(), m)
    cv = GridSearchCV(
        pipe,
        {
            list(pipe.named_steps)[-1] + "__" + k: a
            for k, a in grid.items()
        },
        cv=StratifiedKFold(5, shuffle=True, random_state=42),
    )
    cv.fit(X, y)
    res = pd.DataFrame(cv.cv_results_)
    res.to_csv("results/" + name + ".csv")
    pred = cv.predict(T)
    report = classification_report(v, pred, output_dict=True)
    rows.append(
        [
            name,
            cv.best_score_,
            report["accuracy"],
            *[
                report["macro avg"][i]
                for i in ("precision", "recall", "f1-score")
            ],
        ]
    )
    print(name, cv.best_params_)
    ConfusionMatrixDisplay.from_predictions(v, pred, colorbar=False)
    plt.xlabel("Прогноз")
    plt.ylabel("Справжній клас")
    save("Матриця помилок " + name)
df = pd.DataFrame(
    rows,
    columns=["model", "CV", "accuracy", "precision", "recall", "F1"],
)
print(df.to_string(index=False))
df.to_csv("results/metrics.csv", index=False)
sns.heatmap(
    res.pivot_table(
        index="param_xgbclassifier__learning_rate",
        columns="param_xgbclassifier__max_depth",
        values="mean_test_score",
    ),
    annot=True,
    fmt=".4f",
)
plt.xlabel("Глибина дерева")
plt.ylabel("Темп навчання")
save("Середня точність XGBoost на валідації")
