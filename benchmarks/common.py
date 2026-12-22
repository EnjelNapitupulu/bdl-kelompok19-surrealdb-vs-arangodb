"""Utilitas bersama benchmark SurrealDB vs ArangoDB (Kelompok 19).

Dipakai oleh kedua adapter supaya pengukuran identik dan perbandingan adil.
"""
from __future__ import annotations

import re
import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_CSV = ROOT / "results" / "raw" / "results_raw.csv"
SUMMARY_CSV = ROOT / "results" / "processed" / "results_summary.csv"
TOP_K = 10


# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------
@dataclass
class Dataset:
    meta: pd.DataFrame        # kolom: id, label, category, text, text_length
    emb: np.ndarray           # (n, dim) float32, ternormalisasi
    read_ids: np.ndarray      # id acak untuk uji read by key
    update_ids: np.ndarray    # id acak untuk uji update
    queries: np.ndarray       # (q, dim) vektor query (dari split test)
    ground_truth: np.ndarray  # (q, k) id tetangga terdekat yang tepat


def exact_topk(queries: np.ndarray, emb: np.ndarray, k: int = TOP_K, chunk: int = 100) -> np.ndarray:
    """Top-k tepat (brute force). Vektor ternormalisasi, jadi cosine = dot product."""
    out = np.empty((len(queries), k), dtype=np.int64)
    for s in range(0, len(queries), chunk):
        sims = queries[s:s + chunk] @ emb.T
        part = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        rows = np.arange(part.shape[0])[:, None]
        order = np.argsort(-sims[rows, part], axis=1)
        out[s:s + chunk] = part[rows, order]
    return out


def load_dataset(data_dir: Path | str = DATA_DIR, limit: int | None = None) -> Dataset:
    d = Path(data_dir)
    meta = pd.read_csv(d / "ag_news_meta.csv")
    emb = np.load(d / "ag_news_embeddings.npy")
    read_ids = np.load(d / "read_ids.npy")
    update_ids = np.load(d / "update_ids.npy")
    queries = np.load(d / "queries.npy")
    gt = np.load(d / "ground_truth.npy")
    if limit is not None and limit < len(meta):  # untuk uji cepat (smoke test)
        meta = meta.iloc[:limit].reset_index(drop=True)
        emb = emb[:limit]
        read_ids = read_ids[read_ids < limit]
        update_ids = update_ids[update_ids < limit]
        gt = exact_topk(queries, emb, gt.shape[1])
    return Dataset(meta, emb, read_ids, update_ids, queries, gt)


def make_rows(ds: Dataset, start: int, end: int) -> list[dict]:
    """Bentuk dokumen untuk satu batch. Dipanggil DI LUAR bagian yang diukur."""
    m = ds.meta.iloc[start:end]
    e = ds.emb[start:end]
    return [
        {"id": int(r.id), "label": int(r.label), "category": r.category,
         "text": r.text, "text_length": int(r.text_length),
         "embedding": e[i].tolist()}
        for i, r in enumerate(m.itertuples(index=False))
    ]


# --------------------------------------------------------------------------
# Statistik
# --------------------------------------------------------------------------
def latency_stats(lat_ms: list[float]) -> dict[str, float]:
    a = np.asarray(lat_ms, dtype=float)
    return {
        "latency_mean_ms": float(a.mean()),
        "latency_p95_ms": float(np.percentile(a, 95)),
        "latency_p99_ms": float(np.percentile(a, 99)),
    }


def recall_at_k(retrieved: list[int], truth: np.ndarray, k: int = TOP_K) -> float:
    return len(set(retrieved[:k]) & set(int(x) for x in truth[:k])) / k


# --------------------------------------------------------------------------
# Pengukuran sumber daya (Docker)
# --------------------------------------------------------------------------
_MEM_UNITS = {"b": 1 / 1048576, "kib": 1 / 1024, "kb": 1000 / 1048576,
              "mib": 1.0, "mb": 1e6 / 1048576, "gib": 1024.0, "gb": 1e9 / 1048576}


def parse_mem_to_mb(text: str) -> float | None:
    m = re.match(r"\s*([\d.]+)\s*([A-Za-z]+)", text)
    if not m or m.group(2).lower() not in _MEM_UNITS:
        return None
    return float(m.group(1)) * _MEM_UNITS[m.group(2).lower()]


def docker_memory_mb(container: str | None) -> float | None:
    """Memori container saat ini (MiB) dari `docker stats`."""
    if not container:
        return None
    try:
        out = subprocess.run(
            ["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", container],
            capture_output=True, text=True, timeout=60, check=True).stdout
        return parse_mem_to_mb(out.split("/")[0])
    except Exception:
        return None


def volume_size_mb(volume: str | None) -> float | None:
    """Ukuran volume Docker (MB). Memakai image alpine agar tidak bergantung pada image database."""
    if not volume:
        return None
    try:
        out = subprocess.run(
            ["docker", "run", "--rm", "-v", f"{volume}:/v:ro", "alpine", "du", "-sk", "/v"],
            capture_output=True, text=True, timeout=300, check=True).stdout
        return int(out.split()[0]) / 1024
    except Exception:
        return None


# --------------------------------------------------------------------------
# Penyimpanan hasil
# --------------------------------------------------------------------------
def append_results(rows: list[dict], path: Path = RAW_CSV) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


def make_row(db: str, run: int, operation: str, metric: str, value: float | None) -> dict:
    return {"timestamp": datetime.now().isoformat(timespec="seconds"), "db": db,
            "run": run, "operation": operation, "metric": metric, "value": value}


def aggregate(raw_csv: Path = RAW_CSV, out_csv: Path = SUMMARY_CSV) -> pd.DataFrame:
    """Rata-rata dan simpangan baku sampel (ddof=1) per db, operasi, metrik."""
    df = pd.read_csv(raw_csv).dropna(subset=["value"])
    summ = (df.groupby(["db", "operation", "metric"])["value"]
              .agg(mean="mean", std="std", runs="count").reset_index())
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    summ.to_csv(out_csv, index=False)
    return summ


# --------------------------------------------------------------------------
# Antarmuka adapter: SurrealDB dan ArangoDB wajib mengimplementasikan ini
# --------------------------------------------------------------------------
class DBAdapter(ABC):
    name: str = "base"
    container_name: str | None = None  # untuk docker stats
    volume_name: str | None = None     # untuk ukuran penyimpanan

    @abstractmethod
    def connect(self) -> None: ...

    @abstractmethod
    def reset(self) -> None:
        """Hapus semua data dan indeks agar tiap ulangan mulai dari kondisi bersih."""

    @abstractmethod
    def bulk_insert_batch(self, rows: list[dict]) -> None:
        """Masukkan satu batch dokumen (format make_rows)."""

    @abstractmethod
    def create_indexes(self) -> None:
        """Indeks sekunder pada label (dan text_length bila perlu). Harus setara di kedua DB."""

    @abstractmethod
    def create_vector_index(self) -> None:
        """Indeks vektor (dimensi, metrik cosine). Catat parameter yang dipakai."""

    @abstractmethod
    def read_by_key(self, doc_id: int) -> object: ...

    @abstractmethod
    def query_filter(self, label: int, min_len: int, limit: int) -> list:
        """Dokumen dengan label = label DAN text_length > min_len, maksimal limit (hanya id)."""

    @abstractmethod
    def query_aggregate(self) -> list:
        """Jumlah dokumen dan rata-rata text_length per label."""

    @abstractmethod
    def update_one(self, doc_id: int) -> None:
        """Set field reviewed = true pada dokumen doc_id."""

    @abstractmethod
    def vector_search(self, vector: list[float], k: int) -> list[int]:
        """Kembalikan id k tetangga terdekat (cosine), urut dari yang paling mirip."""

    def close(self) -> None:
        pass
