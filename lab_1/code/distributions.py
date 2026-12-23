from main import d, plt, save
import seaborn as sns

cols = [
    "mpg",
    "cylinders",
    "displacement",
    "horsepower",
    "weight",
    "acceleration",
    "model_year",
]
labels = [
    "Миль/гал",
    "Циліндри",
    "Об’єм",
    "Потужність",
    "Маса",
    "Розгін",
    "Рік",
]
a = d[cols]
print(a.skew(), a.corr().weight)
print(d.groupby("cylinders").mpg.agg(["size", "median"]))
a.skew().to_csv("results/skew.csv")
plt.figure(figsize=(8, 6))
sns.heatmap(
    a.corr(),
    cmap="RdBu_r",
    vmin=-1,
    vmax=1,
    annot=True,
    fmt=".2f",
    xticklabels=labels,
    yticklabels=labels,
)
plt.xticks(rotation=30, ha="right")
plt.yticks(rotation=0)
save("Кореляції технічних показників і пробігу на галон")
