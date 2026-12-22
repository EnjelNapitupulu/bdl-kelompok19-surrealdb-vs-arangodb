"""Menyiapkan dataset AG News + embedding (jalankan SEKALI, lalu bagikan hasilnya).

    pip install -r requirements-data.txt
    python data/prepare_dataset.py

Keluaran di folder data/ (tidak di-commit):
    ag_news_meta.csv, ag_news_embeddings.npy, queries.npy, ground_truth.npy,
    read_ids.npy, update_ids.npy, dataset_info.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from benchmarks.common import TOP_K, exact_topk  # noqa: E402

SEED = 42
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
LABEL_NAMES = ["World", "Sports", "Business", "Sci/Tech"]
N_QUERIES, N_READ, N_UPDATE = 1000, 10000, 10000


def load_ag_news():
    from datasets import load_dataset
    last = None
    for name in ("fancyzhx/ag_news", "ag_news"):
        try:
            return load_dataset(name)
        except Exception as e:  # noqa: BLE001
            last = e
    raise RuntimeError("Gagal mengunduh AG News dari Hugging Face") from last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--limit", type=int, default=None, help="hanya untuk uji cepat")
    ap.add_argument("--batch-size", type=int, default=128)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    from sentence_transformers import SentenceTransformer

    ds = load_ag_news()
    train, test = ds["train"], ds["test"]
    if a.limit:
        train = train.select(range(min(a.limit, len(train))))
    n = len(train)

    meta = pd.DataFrame({
        "id": np.arange(n),
        "label": train["label"],
        "category": [LABEL_NAMES[x] for x in train["label"]],
        "text": train["text"],
    })
    meta["text_length"] = meta["text"].str.len()

    model = SentenceTransformer(MODEL_NAME)
    t0 = time.perf_counter()
    emb = model.encode(meta["text"].tolist(), batch_size=a.batch_size,
                       normalize_embeddings=True, show_progress_bar=True,
                       convert_to_numpy=True).astype(np.float32)
    embed_s = time.perf_counter() - t0

    rng = np.random.default_rng(SEED)
    q_idx = rng.choice(len(test), size=min(N_QUERIES, len(test)), replace=False)
    q_texts = [test[int(i)]["text"] for i in q_idx]
    queries = model.encode(q_texts, batch_size=a.batch_size, normalize_embeddings=True,
                           convert_to_numpy=True).astype(np.float32)
    ground_truth = exact_topk(queries, emb, TOP_K)

    read_ids = rng.choice(n, size=min(N_READ, n), replace=False)
    update_ids = rng.choice(n, size=min(N_UPDATE, n), replace=False)

    meta.to_csv(out / "ag_news_meta.csv", index=False)
    np.save(out / "ag_news_embeddings.npy", emb)
    np.save(out / "queries.npy", queries)
    np.save(out / "ground_truth.npy", ground_truth)
    np.save(out / "read_ids.npy", read_ids)
    np.save(out / "update_ids.npy", update_ids)

    info = {
        "source": "AG News (Hugging Face), split train",
        "n_records": int(n), "n_queries": int(len(queries)),
        "embedding_model": MODEL_NAME, "embedding_dim": int(emb.shape[1]),
        "seed": SEED, "top_k": TOP_K, "embedding_time_s": round(embed_s, 1),
        "label_counts": meta["category"].value_counts().to_dict(),
        "text_length_mean": float(meta["text_length"].mean()),
        "text_length_median": float(meta["text_length"].median()),
        "file_sizes_mb": {f: round((out / f).stat().st_size / 1048576, 1) for f in
                          ["ag_news_meta.csv", "ag_news_embeddings.npy"]},
    }
    (out / "dataset_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
    print(json.dumps(info, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
