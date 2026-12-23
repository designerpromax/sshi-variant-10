from pathlib import Path
import runpy, subprocess, tempfile, os, sys, shutil, time, requests, ast
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.chdir(Path(__file__).resolve().parents[1])
server = Path(
    os.getenv(
        "LLAMA_SERVER", "D:/Temp/Zadumin_AI10/llama/llama-server.exe"
    )
)
# Додаткові формулювання без зміни основного еталона
cases = [
    ("Скільки коштує 2,5 кг тарифом Експрес?", "price", 112.5),
    ("Порахуй Стандарт для 0 кг", "price", None),
    ("Ціна доставки -3 кг Експрес", "price", None),
    ("Тариф Нічний на 2 кг, яка вартість?", "price", None),
    (
        "Перевір відправлення ua101",
        "status",
        ("В дорозі", "Олена", "0000000001"),
    ),
    ("Що з посилкою UA777?", "status", None),
    (
        "Де зараз відправлення UA102?",
        "status",
        ("Вручено", "Іван", "0000000002"),
    ),
    (
        "Тарифи та строки доставки",
        "list",
        [("Експрес", 45.0, 1), ("Стандарт", 25.0, 3)],
    ),
    (
        "Створи посилку 0000000009 Київ → Суми 1 кг Стандарт",
        "create",
        None,
    ),
    ("Оформи посилку Київ → Суми 1 кг Експрес", "create", None),
    (
        "Доставка за тарифом Стандарт, вага 750 грамів. Скільки заплачу?",
        "price",
        18.75,
    ),
    ("Вартість 2 кілограмів тарифом Експрес", "price", 90.0),
]
rows = []
for key, file in [("0.5B", "qwen.gguf"), ("1.5B", "qwen15.gguf")]:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in ["code", "results", "plots"]:
            (root / name).mkdir()
        shutil.copy("code/main.py", root / "code/main.py")
        proc = subprocess.Popen(
            [
                str(server),
                "-m",
                "data/" + file,
                "--host",
                "127.0.0.1",
                "--port",
                "18891",
                "-t",
                "4",
                "-c",
                "2048",
                "-np",
                "1",
            ],
            creationflags=subprocess.CREATE_NO_WINDOW,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            for _ in range(120):
                if proc.poll() != None:
                    raise RuntimeError("server stopped")
                try:
                    if requests.get(
                        "http://127.0.0.1:18891/health", timeout=1
                    ).ok:
                        break
                except requests.ConnectionError:
                    pass
                time.sleep(0.25)
            else:
                raise TimeoutError(file)
            old = Path.cwd()
            try:
                namespace = runpy.run_path(str(root / "code/main.py"))
                for i, (q, action, ref) in enumerate(cases, 1):
                    task, result = namespace["agent"](q)
                    rows.append(
                        [
                            key,
                            i,
                            q,
                            action,
                            task,
                            str(ref),
                            str(result),
                            task == action and result == ref,
                        ]
                    )
                namespace["db"].close()
            finally:
                os.chdir(old)
        finally:
            if proc.poll() == None:
                proc.terminate()
            proc.wait()
d = pd.DataFrame(
    rows,
    columns="model id query expected actual reference response correct".split(),
)
d.to_csv("results/probes.csv", index=False)
print(d.groupby("model").correct.agg(["sum", "count"]))
print(
    d[~d.correct][
        ["model", "id", "expected", "actual", "response"]
    ].to_string(index=False)
)
d.groupby(["expected", "model"]).correct.mean().unstack().plot.bar(rot=0)
plt.xlabel("Операція")
plt.ylabel("Частка збігів з еталоном")
plt.legend(title="Модель")
plt.tight_layout()
plt.savefig("plots/Стійкість до додаткових формулювань.png", dpi=300)
