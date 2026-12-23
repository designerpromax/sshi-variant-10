from main import (
    d,
    x,
    p,
    pd,
    train_test_split,
    mean_absolute_error,
    root_mean_squared_error,
    r2_score,
)
from sklearn.base import clone

for year, mask in [("all", d.year.notna()), ("2019", d.year == 2019)]:
    a, b, y, t = train_test_split(
        x[mask], d.comb08[mask], test_size=0.2, random_state=42
    )
    model = clone(p).fit(a, y)
    c = model[0].named_transformers_
    pred = model.predict(b)
    stats = dict(
        rows=mask.sum(),
        train=len(a),
        test=len(t),
        median=c.fill.statistics_[0],
        mode=c.ohe[0].statistics_[1],
        bins=str(c.bins.bin_edges_[0]),
        mean=c.scale.mean_[0],
        sd=c.scale.scale_[0],
        features=model[0].transform(b).shape[1],
        MAE=mean_absolute_error(t, pred),
        RMSE=root_mean_squared_error(t, pred),
        R2=r2_score(t, pred),
    )
    print(year, stats)
    pd.DataFrame([stats]).to_csv(
        "results/detail_" + year + ".csv", index=False
    )
