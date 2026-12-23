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


# Старт ізольованого процесу для кожної моделі
import subprocess, time, sys, requests, psutil, tempfile, shutil

server = Path(
    os.getenv(
        "LLAMA_SERVER", "D:/Temp/Zadumin_AI10/llama/llama-server.exe"
    )
)
rows = []
tests = []
for key, file in [("0.5B", "qwen.gguf"), ("1.5B", "qwen15.gguf")]:
    path = Path("data") / file
    if not path.exists():
        continue
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in ["results", "plots", "code"]:
            (root / name).mkdir()
        shutil.copy("code/main.py", root / "code/main.py")
        start = time.perf_counter()
        proc = subprocess.Popen(
            [
                str(server),
                "-m",
                str(path),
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
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        try:
            for _ in range(240):
                if proc.poll() is not None:
                    raise RuntimeError("Server failed " + file)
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
            load = time.perf_counter() - start
            # Повторення 20 запитів на окремій копії бази
            subprocess.run(
                [sys.executable, str(root / "code/main.py")],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            df = pd.read_csv(root / "results/tests.csv")
            assert len(df) == 20
            df["model"] = key
            tests.append(df)
            rss = psutil.Process(proc.pid).memory_info().rss / 2**20
            rows.append(
                [
                    key,
                    path.stat().st_size / 2**20,
                    rss,
                    load,
                    df.ok.sum(),
                    df.seconds.mean(),
                    df.seconds.median(),
                    df.seconds.quantile(0.95),
                ]
            )
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait()
# Порівняння часу, пам’яті та успішності
a = pd.DataFrame(
    rows, columns="model MiB RSS load correct mean median p95".split()
)
export("benchmark", a)
d = pd.concat(tests, ignore_index=True)
d.to_csv("results/requests.csv", index=False)
g = (
    d.groupby(["model", "expected"])
    .agg(
        correct=("ok", "sum"),
        mean=("seconds", "mean"),
        maximum=("seconds", "max"),
    )
    .reset_index()
)
export("operations", g)
for col, title, axis in [
    ("mean", "Середня затримка за операціями", "Час, с"),
    ("correct", "Виконані запити за операціями", "Кількість"),
]:
    g.pivot(index="expected", columns="model", values=col).plot.bar(
        rot=0
    )
    plt.ylabel(axis)
    plt.xlabel("Операція")
    plt.legend(title="Qwen2.5")
    save(title)
a.set_index("model")[["MiB", "RSS"]].rename(
    columns={"MiB": "Файл GGUF", "RSS": "Робочий набір"}
).plot.bar(rot=0)
plt.ylabel("МіБ")
plt.xlabel("Розмір моделі Qwen2.5")
save("Розмір ваг і пам’ять процесу")
for m, q in d.groupby("model"):
    plt.plot(range(1, 21), q.seconds, "o-", label=m)
plt.xlabel("Номер запиту")
plt.ylabel("Час, с")
plt.legend()
save("Затримка послідовних запитів")
# Оцінка невизначеності для серій різного розміру
z = 1.96
n = np.arange(1, 401)
plt.plot(n, n / (n + z * z), label="Нижня межа Вілсона")
plt.plot(n, 0.025 ** (1 / n), label="Нижня точна межа")
plt.xlabel("Кількість успішних запитів без помилок")
plt.ylabel("Нижня межа 95 % інтервалу")
plt.legend()
save("Невизначеність за відсутності помилок")
