"""Alur benchmark yang SAMA untuk semua database. Satu klien, operasi berurutan."""
from __future__ import annotations

import time

from benchmarks.common import (RAW_CSV, TOP_K, DBAdapter, Dataset, append_results,
                               docker_memory_mb, latency_stats, make_row, make_rows,
                               recall_at_k, volume_size_mb)

BATCH_SIZE = 1000
WARMUP = 200
N_FILTER = 200      # jumlah query filter
N_AGG = 20          # jumlah query agregasi
FILTER_MIN_LEN = 200
FILTER_LIMIT = 100
VECTOR_WARMUP = 20


def _time_each(fn, items, warmup=0):
    items = list(items)
    for it in items[:warmup]:
        fn(it)
    lat = []
    t0 = time.perf_counter()
    for it in items:
        s = time.perf_counter()
        fn(it)
        lat.append((time.perf_counter() - s) * 1000)
    return lat, time.perf_counter() - t0


def run_once(adapter: DBAdapter, ds: Dataset, run: int, batch_size: int = BATCH_SIZE) -> list[dict]:
    db = adapter.name
    rows: list[dict] = []

    def add(op, metric, value):
        rows.append(make_row(db, run, op, metric, value))

    def add_ops(op, lat, total_s):
        add(op, "throughput_ops_s", len(lat) / total_s)
        for k, v in latency_stats(lat).items():
            add(op, k, v)

    adapter.reset()

    # 1. Bulk insert (pembuatan batch tidak ikut diukur)
    n = len(ds.meta)
    batch_lat = []
    for start in range(0, n, batch_size):
        batch = make_rows(ds, start, min(start + batch_size, n))
        s = time.perf_counter()
        adapter.bulk_insert_batch(batch)
        batch_lat.append((time.perf_counter() - s) * 1000)
    total_s = sum(batch_lat) / 1000
    add("bulk_insert", "total_time_s", total_s)
    add("bulk_insert", "throughput_ops_s", n / total_s)   # dokumen per detik
    for k, v in latency_stats(batch_lat).items():          # latensi per batch
        add("bulk_insert", k, v)

    # Pembuatan indeks (dilaporkan terpisah dari insert)
    s = time.perf_counter(); adapter.create_indexes()
    add("index", "label_index_time_s", time.perf_counter() - s)
    s = time.perf_counter(); adapter.create_vector_index()
    add("index", "vector_index_time_s", time.perf_counter() - s)

    # 2. Read by key
    lat, tot = _time_each(adapter.read_by_key, ds.read_ids.tolist(), WARMUP)
    add_ops("read_by_key", lat, tot)

    # 3a. Query filter
    labels = [i % 4 for i in range(N_FILTER)]
    lat, tot = _time_each(lambda l: adapter.query_filter(l, FILTER_MIN_LEN, FILTER_LIMIT), labels, 5)
    add_ops("query_filter", lat, tot)

    # 3b. Agregasi
    lat, tot = _time_each(lambda _: adapter.query_aggregate(), range(N_AGG), 2)
    add_ops("query_aggregate", lat, tot)

    # 4. Update
    lat, tot = _time_each(adapter.update_one, ds.update_ids.tolist(), 0)
    add_ops("update", lat, tot)

    # 5. Vector search top-k + recall
    for q in ds.queries[:VECTOR_WARMUP]:
        adapter.vector_search(q.tolist(), TOP_K)
    lat, recalls = [], []
    t0 = time.perf_counter()
    for q, truth in zip(ds.queries, ds.ground_truth):
        s = time.perf_counter()
        ids = adapter.vector_search(q.tolist(), TOP_K)
        lat.append((time.perf_counter() - s) * 1000)
        recalls.append(recall_at_k(ids, truth, TOP_K))
    add_ops("vector_search", lat, time.perf_counter() - t0)
    add("vector_search", f"recall_at_{TOP_K}", sum(recalls) / len(recalls))

    # Sumber daya setelah seluruh beban selesai
    add("resources", "memory_mb", docker_memory_mb(adapter.container_name))
    add("resources", "storage_mb", volume_size_mb(adapter.volume_name))
    return rows


def run_benchmark(adapter: DBAdapter, ds: Dataset, repeats: int = 3, out_csv=RAW_CSV,
                  batch_size: int = BATCH_SIZE) -> None:
    adapter.connect()
    try:
        for r in range(1, repeats + 1):
            print(f"[{adapter.name}] ulangan {r}/{repeats} ...", flush=True)
            append_results(run_once(adapter, ds, r, batch_size), out_csv)
    finally:
        adapter.close()
    print(f"[{adapter.name}] selesai. Hasil mentah: {out_csv}")
