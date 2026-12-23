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


from tokenizers import Tokenizer
import onnxruntime as rt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.preprocessing import normalize

tok = Tokenizer.from_file("data/tokenizer.json")
tok.enable_padding(pad_id=1, pad_token="<pad>")
tok.enable_truncation(max_length=512)
opt = rt.SessionOptions()
opt.intra_op_num_threads = 4
model = rt.InferenceSession(
    "data/model.onnx", opt, providers=["CPUExecutionProvider"]
)


def encode(text, prefix="query: "):
    out = []
    for i in range(0, len(text), 32):
        tokens = tok.encode_batch([prefix + t for t in text[i : i + 32]])
        ids = np.array([t.ids for t in tokens], dtype="int64")
        mask = np.array(
            [t.attention_mask for t in tokens], dtype="int64"
        )
        data = dict(
            input_ids=ids,
            attention_mask=mask,
            token_type_ids=np.zeros_like(ids),
        )
        z = model.run(
            None, {v.name: data[v.name] for v in model.get_inputs()}
        )[0]
        out.append(
            (z * mask[:, :, None]).sum(1) / mask.sum(1, keepdims=True)
        )
    return normalize(np.vstack(out))


a, b = [
    pd.read_parquet("data/" + s + ".parquet")
    .sample(frac=1, random_state=42)
    .reset_index(drop=True)
    for s in ["train", "test"]
]
a = a.groupby("label").head(1500).reset_index(drop=True)
b = b.head(1000)
print(a.label.value_counts(), b.label.value_counts())


def cache(name, data, p="query: "):
    path = Path("results/" + name + ".npy")
    if not path.exists():
        np.save(path, encode(data, p))
    return np.load(path)


X = cache("train", a.text.tolist())
Y = cache("test", b.text.tolist())
rows = []


def record(n, name, p):
    rows.append(
        [
            n,
            name,
            accuracy_score(b.label, p),
            f1_score(b.label, p, average="macro"),
            *confusion_matrix(b.label, p).ravel(),
        ]
    )
    if n in (1500, 0):
        b[name] = p


for n in [5, 10, 20, 50, 100, 1000, 1500]:
    idx = a.groupby("label").head(n).index
    tf = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2 if n == 1500 else 1,
        max_features=50000,
    )
    for name, x, y in [
        ("TF-IDF", tf.fit_transform(a.text[idx]), tf.transform(b.text)),
        ("E5", X[idx], Y),
    ]:
        record(
            n,
            name,
            LogisticRegression(C=10, max_iter=2000)
            .fit(x, a.label[idx])
            .predict(y),
        )
for name, desc in [
    (
        "zero",
        [
            "A straightforward sincere tweet reporting an event or expressing a genuine feeling.",
            "An ironic sarcastic tweet saying the opposite of what is meant, with mock praise for a bad situation.",
        ],
    ),
    ("short", ["literal", "sarcastic"]),
]:
    record(0, name, (Y @ encode(desc).T).argmax(1))
b.to_csv("results/predictions.csv", index=False)
r = pd.DataFrame(
    rows, columns="limit method accuracy macroF1 TN FP FN TP".split()
)
print(r.to_string(index=False))
r.to_csv("results/metrics.csv", index=False)
r[r.limit > 0].pivot(
    index="limit", columns="method", values="macroF1"
).plot(marker="o", logx=True)
plt.xlabel("Ліміт прикладів на клас")
plt.ylabel("Макро-F1")
save("Залежність якості від обсягу вибірки")
queries = [
    "Яка радість знову стояти в заторі",
    "Сьогодні зустрілися з друзями",
    "Обожнюю коли телефон розряджається на морозі",
    "Вечірній потяг прибув до Києва",
    "Чудово, ще один зламаний ліфт",
    "I love waiting two hours in traffic",
    "I went running in the park today",
    "Perfect weather for a picnic in a hurricane",
    "The meeting starts at noon",
    "Nothing beats a Monday morning exam",
]
labels = [1, 0, 1, 0, 1] * 2
corpus = cache("passages", b.text.tolist(), "passage: ")
res = []
for name, sim in [
    ("E5", encode(queries) @ corpus.T),
    (
        "TF-IDF",
        (tf.transform(queries) @ tf.transform(b.text).T).toarray(),
    ),
]:
    for q, c, row in zip(queries, labels, sim):
        ix = np.argsort(row)[::-1][:5]
        res.append(
            [
                name,
                q,
                c,
                (b.label.iloc[ix] == c).mean(),
                *b.text.iloc[ix],
            ]
        )
s = pd.DataFrame(
    res, columns=["method", "query", "label", "P5", *range(5)]
)
s.to_csv("results/search.csv", index=False)
print(s.groupby("method").P5.mean())
