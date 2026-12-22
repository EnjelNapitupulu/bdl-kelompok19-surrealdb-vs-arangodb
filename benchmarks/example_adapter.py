"""Adapter contoh (in-memory) untuk uji alur tanpa database.

Jadikan acuan bentuk kelas saat menulis SurrealAdapter dan ArangoAdapter.
"""
import numpy as np

from benchmarks.common import DBAdapter


class ExampleAdapter(DBAdapter):
    name = "example"

    def connect(self):
        self.docs = {}

    def reset(self):
        self.docs = {}
        self._mat = None
        self._ids = None

    def bulk_insert_batch(self, rows):
        for r in rows:
            self.docs[r["id"]] = dict(r)

    def create_indexes(self):
        self._by_label = {}
        for d in self.docs.values():
            self._by_label.setdefault(d["label"], []).append(d["id"])

    def create_vector_index(self):
        self._ids = np.array(sorted(self.docs))
        self._mat = np.array([self.docs[i]["embedding"] for i in self._ids], dtype=np.float32)

    def read_by_key(self, doc_id):
        return self.docs[doc_id]

    def query_filter(self, label, min_len, limit):
        out = [i for i in self._by_label.get(label, []) if self.docs[i]["text_length"] > min_len]
        return out[:limit]

    def query_aggregate(self):
        agg = {}
        for d in self.docs.values():
            c, s = agg.get(d["label"], (0, 0))
            agg[d["label"]] = (c + 1, s + d["text_length"])
        return [(k, c, s / c) for k, (c, s) in agg.items()]

    def update_one(self, doc_id):
        self.docs[doc_id]["reviewed"] = True

    def vector_search(self, vector, k):
        sims = self._mat @ np.asarray(vector, dtype=np.float32)
        top = np.argsort(-sims)[:k]
        return [int(self._ids[i]) for i in top]
