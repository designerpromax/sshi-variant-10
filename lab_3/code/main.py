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


from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    KBinsDiscretizer,
    OneHotEncoder,
    StandardScaler,
    FunctionTransformer,
)
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    r2_score,
)

d = pd.read_csv("data/vehicles.csv", low_memory=False)
print(d.shape, d.year.min(), d.year.max())
x = d["cylinders city08 barrels08 highway08 VClass trany".split()]
print(x.isna().sum())
a, b, y, t = train_test_split(
    x, d.comb08, test_size=0.2, random_state=42
)
p = make_pipeline(
    ColumnTransformer(
        [
            ("fill", SimpleImputer(strategy="median"), ["cylinders"]),
            (
                "bins",
                KBinsDiscretizer(n_bins=5, strategy="quantile"),
                ["city08"],
            ),
            ("log", FunctionTransformer(np.log1p), ["barrels08"]),
            ("scale", StandardScaler(), ["highway08"]),
            (
                "ohe",
                make_pipeline(
                    SimpleImputer(strategy="most_frequent"),
                    OneHotEncoder(handle_unknown="ignore"),
                ),
                ["VClass", "trany"],
            ),
        ]
    ),
    LinearRegression(),
)
p.fit(a, y)
v = p.predict(b)
Path("results/pipeline.html").write_text(
    p._repr_html_(), encoding="utf8"
)
r = pd.DataFrame(
    [
        dict(
            MAE=mean_absolute_error(t, v),
            RMSE=root_mean_squared_error(t, v),
            R2=r2_score(t, v),
        )
    ]
)
print(r)
r.to_csv("results/metrics.csv", index=False)
plt.scatter(t, v, s=5, alpha=0.35)
plt.plot([0, t.max()], [0, t.max()], "r--", label="Ідеальний прогноз")
plt.legend()
plt.xlabel("Фактично, миль на галон")
plt.ylabel("Прогноз, миль на галон")
save("Перевірка лінійної регресії")
plt.figure(figsize=(9, 5))
for i, (name, method) in enumerate(
    zip(
        x.columns[:4].tolist() + ["VClass, trany"],
        [
            "Медіана",
            "5 квантильних груп",
            "log(1+x)",
            "Стандартизація",
            "Мода та OHE",
        ],
    )
):
    plt.text(0.01, i, name, va="center")
    plt.text(0.24, i, method, va="center", bbox=dict(fc="aliceblue"))
    plt.annotate(
        "", (0.7, 2), (0.54, i), arrowprops=dict(arrowstyle="->")
    )
plt.text(0.71, 2, "Лінійна регресія → comb08", va="center")
plt.ylim(-0.5, 4.5)
plt.axis("off")
save("Схема конвеєра")
