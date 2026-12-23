import csv, sqlite3
from pathlib import Path

root = Path(__file__).resolve().parents[1] / "results"
db = sqlite3.connect(
    f'file:{(root/"parcels.sqlite").as_posix()}?mode=ro', uri=True
)
with open(root / "tests.csv", encoding="utf8") as f:
    tests = list(csv.DictReader(f))
for row in tests[:4]:
    print("Запит:", row["question"])
    print(row["action"], "→", row["answer"])
    if row["action"] == "create":
        hit = db.execute(
            "SELECT from_city,to_city,weight,status FROM parcels WHERE tracking_number=?",
            (row["answer"],),
        ).fetchone()
        assert hit
        print("SQLite:", hit)
    print()
print(
    "Успішні тести:",
    sum(r["ok"] == "True" for r in tests),
    "/",
    len(tests),
)
