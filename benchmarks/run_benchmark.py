"""Jalankan dari root repo:
    python -m benchmarks.run_benchmark --db example --repeats 3
    python -m benchmarks.run_benchmark --db surrealdb --repeats 3
    python -m benchmarks.run_benchmark --db arangodb --repeats 3
Gunakan --limit 5000 untuk uji cepat (hasil uji jangan dipakai di laporan).
"""
import argparse
from pathlib import Path

from benchmarks.common import DATA_DIR, RAW_CSV, aggregate, load_dataset
from benchmarks.runner import BATCH_SIZE, run_benchmark


def get_adapter(name: str):
    if name == "example":
        from benchmarks.example_adapter import ExampleAdapter
        return ExampleAdapter()
    if name == "surrealdb":
        from benchmarks.surrealdb.adapter import SurrealAdapter   # dibuat Silvia
        return SurrealAdapter()
    if name == "arangodb":
        from benchmarks.arangodb.adapter import ArangoAdapter     # dibuat Laura
        return ArangoAdapter()
    raise SystemExit(f"DB tidak dikenal: {name}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--db", required=True, choices=["example", "surrealdb", "arangodb"])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--data-dir", default=str(DATA_DIR))
    p.add_argument("--out", default=str(RAW_CSV))
    a = p.parse_args()

    ds = load_dataset(a.data_dir, a.limit)
    run_benchmark(get_adapter(a.db), ds, a.repeats, Path(a.out), a.batch_size)
    print(aggregate(Path(a.out)).to_string(index=False))


if __name__ == "__main__":
    main()
