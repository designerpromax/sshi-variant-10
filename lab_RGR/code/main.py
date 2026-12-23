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


import re, sqlite3, time, sys, math, uuid, psutil
import requests

db = sqlite3.connect("results/parcels.sqlite")
db.executescript("""
CREATE TABLE IF NOT EXISTS clients(id INTEGER PRIMARY KEY,phone TEXT UNIQUE,name TEXT);
CREATE TABLE IF NOT EXISTS tariffs(id INTEGER PRIMARY KEY,name TEXT UNIQUE,price_per_kg REAL,delivery_days INTEGER);
CREATE TABLE IF NOT EXISTS parcels(id INTEGER PRIMARY KEY,tracking_number TEXT UNIQUE,client_id INTEGER REFERENCES clients,tariff_id INTEGER REFERENCES tariffs,from_city TEXT,to_city TEXT,weight REAL,status TEXT,created_at TEXT DEFAULT CURRENT_TIMESTAMP,delivered_at TEXT);
INSERT OR IGNORE INTO clients VALUES(1,'0000000001','Олена'),(2,'0000000002','Іван');
INSERT OR IGNORE INTO tariffs VALUES(1,'Експрес',45,1),(2,'Стандарт',25,3);
INSERT OR IGNORE INTO parcels VALUES(1,'UA101',1,1,'Київ','Львів',2,'В дорозі',CURRENT_TIMESTAMP,NULL),(2,'UA102',2,2,'Суми','Київ',3,'Вручено',CURRENT_TIMESTAMP,CURRENT_TIMESTAMP);
""")
url = "http://127.0.0.1:18891/v1/chat/completions"
g = 'root ::= "status" | "price" | "create" | "list"'


def agent(q):
    prompt = """Select a single delivery API function. Return the function name only.
status: tracking code UA followed by digits. Де посилка UA456? => status
price: shipping cost for kg. Ціна 3 кг Стандарт? => price
create: send a parcel with client phone and two cities. Оформити 0000000003 Київ Суми 5 кг Експрес => create
list: all available tariffs. Які тарифи? => list"""
    action = (
        requests.post(
            url,
            json=dict(
                messages=[
                    dict(role="system", content=prompt),
                    dict(role="user", content=q),
                ],
                grammar=g,
                temperature=0,
                max_tokens=6,
                seed=42,
            ),
            timeout=60,
        )
        .json()["choices"][0]["message"]["content"]
        .strip()
    )
    sql = db.execute
    if action == "list":
        return (
            action,
            sql(
                "SELECT name,price_per_kg,delivery_days FROM tariffs ORDER BY id"
            ).fetchall(),
        )
    if action == "status":
        key = re.search(r"UA\d+", q.upper())
        return (
            action,
            key
            and sql(
                "SELECT status,name,phone FROM parcels JOIN clients ON clients.id=client_id WHERE tracking_number=?",
                (key[0],),
            ).fetchone(),
        )
    tariff = next(
        (
            r
            for r in sql("SELECT id,name,price_per_kg FROM tariffs")
            if r[1].lower() in q.lower()
        ),
        None,
    )
    m = re.search(
        r"(?<![-\d.,])(\d+(?:[.,]\d+)?)\s*(кг|кілограм(?:и|ів|а)?|г|грам(?:и|ів|а)?)\b",
        q.lower(),
    )
    if not tariff or not m:
        return action, None
    weight = float(m[1].replace(",", "."))
    if m[2].startswith("г"):
        weight /= 1000
    if weight <= 0:
        return action, None
    if action == "price":
        return action, round(weight * tariff[2], 2)
    phone = re.search(r"\b\d{10}\b", q)
    cities = re.findall(r"Київ|Львів|Чернігів|Суми|Одеса", q)
    user = (
        phone
        and sql(
            "SELECT id FROM clients WHERE phone=?", (phone[0],)
        ).fetchone()
    )
    if not user or len(cities) != 2:
        return action, None
    key = "UA" + str(uuid.uuid4().int)[:12]
    with db:
        sql(
            "INSERT INTO parcels(tracking_number,client_id,tariff_id,from_city,to_city,weight,status) VALUES(?,?,?,?,?,?,'Прийнято')",
            (key, user[0], tariff[0], *cities, weight),
        )
    return action, key


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(agent(" ".join(sys.argv[1:])))
        sys.exit()
    tests = []
    for i, s in enumerate(
        ["Перевір", "Відстеж", "Знайди", "Де зараз", "Покажи стан"]
    ):
        j = i % 2
        tests.append(
            (
                f"{s} відправлення UA10{j+1}?",
                "status",
                [
                    ("В дорозі", "Олена", "0000000001"),
                    ("Вручено", "Іван", "0000000002"),
                ][j],
            )
        )
        tests.append(
            (
                [
                    "Які є тарифи?",
                    "Покажи всі тарифи",
                    "Перелік тарифів доставки",
                    "Доступні плани і терміни доставки",
                    "Які тарифи пропонуєте?",
                ][i],
                "list",
                [("Експрес", 45, 1), ("Стандарт", 25, 3)],
            )
        )
        name = ["Стандарт", "Експрес"][j]
        tests.append(
            (
                f'{["Ціна","Вартість","Скільки коштує","Розрахуй ціну","Яка ціна"][i]} доставки {i+2} кг {name}?',
                "price",
                (i + 2) * [25, 45][j],
            )
        )
        city = ["Львів", "Чернігів", "Суми", "Одеса", "Львів"][i]
        tests.append(
            (
                f'{["Створи","Оформи","Зареєструй","Додай","Відправ"][i]} посилку 000000000{1+j} Київ → {city} {i+1} кг {name}',
                "create",
                (1 + j, 2 - j, "Київ", city, i + 1),
            )
        )
    rows = []
    for q, expected, answer in tests:
        t = time.perf_counter()
        action, res = agent(q)
        actual = (
            db.execute(
                "SELECT client_id,tariff_id,from_city,to_city,weight FROM parcels WHERE tracking_number=?",
                (res,),
            ).fetchone()
            if action == "create"
            else res
        )
        rows.append(
            [
                q,
                expected,
                action,
                str(res),
                action == expected and actual == answer,
                time.perf_counter() - t,
            ]
        )
        print(expected, action, rows[-1][-2])
    r = pd.DataFrame(
        rows,
        columns=[
            "question",
            "expected",
            "action",
            "answer",
            "ok",
            "seconds",
        ],
    )
    r.to_csv("results/tests.csv", index=False)
    p = r.ok.mean()
    z = 1.96

    def wilson(n):
        return (
            p
            + z * z / (2 * n)
            + np.array([-1, 1])
            * z
            * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
        ) / (1 + z * z / n)

    p_plan = p if 0 < p < 1 else 0.5
    n = math.ceil(z * z * p_plan * (1 - p_plan) / 0.05**2)
    print(
        "Accuracy",
        p,
        "Wilson",
        wilson(20),
        "N",
        n,
        "RSS MiB",
        round(
            sum(
                p.memory_info().rss
                for p in psutil.process_iter()
                if p.name() == "llama-server.exe"
            )
            / 2**20
        ),
    )
    r.groupby("expected").ok.sum().plot.bar(rot=0)
    plt.xlabel("Функція агента")
    plt.ylabel("Правильні відповіді з п’яти")
    save("Успішність запитів за функціями")
