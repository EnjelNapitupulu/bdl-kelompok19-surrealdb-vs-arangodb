
import time
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks.common import load_dataset, recall_at_k
from benchmarks.arangodb.adapter import ArangoAdapter


def main():
    ds = load_dataset()
    adapter = ArangoAdapter()
    adapter.connect()

    results = []

    try:
        collection = adapter.db.collection("artikel")

        count = collection.count()
        print("Jumlah dokumen:", count)

        if count != len(ds.meta):
            raise RuntimeError("Jumlah dataset tidak sesuai")

        index = next(
            i for i in collection.indexes()
            if i["type"] == "vector"
        )

        n_lists = index["params"]["nLists"]

        print("Vector index:", index["params"])

        for nprobe in [5, 10, 20, 40, 80]:

            if nprobe > n_lists:
                continue

            adapter.n_probe = nprobe

            latencies = []
            recalls = []

            # Warm-up
            for q in ds.queries[:20]:
                adapter.vector_search(q.tolist(), 10)

            # Pengukuran
            start = time.perf_counter()

            for q, truth in zip(
                ds.queries, ds.ground_truth
            ):
                t0 = time.perf_counter()

                ids = adapter.vector_search(
                    q.tolist(), 10
                )

                elapsed = (
                    time.perf_counter() - t0
                ) * 1000

                latencies.append(elapsed)

                recalls.append(
                    recall_at_k(ids, truth, 10)
                )

            total = time.perf_counter() - start

            result = {
                "records": count,
                "nLists": n_lists,
                "nProbe": nprobe,
                "queries": len(ds.queries),
                "recall_at_10": np.mean(recalls),
                "latency_mean_ms": np.mean(latencies),
                "latency_p95_ms": np.percentile(
                    latencies, 95
                ),
                "latency_p99_ms": np.percentile(
                    latencies, 99
                ),
                "throughput_ops_s": len(latencies) / total
            }

            results.append(result)

            print(
                f"nProbe={nprobe:3d} | "
                f"Recall={result['recall_at_10']:.4f} | "
                f"Latency={result['latency_mean_ms']:.3f} ms",
                flush=True
            )

        output = Path(
            "results/raw/calibration_arangodb.csv"
        )

        output.parent.mkdir(
            parents=True, exist_ok=True
        )

        pd.DataFrame(results).to_csv(
            output, index=False
        )

        print("\nHASIL KALIBRASI")
        print(pd.DataFrame(results).to_string(index=False))

    finally:
        adapter.close()


if __name__ == "__main__":
    main()
