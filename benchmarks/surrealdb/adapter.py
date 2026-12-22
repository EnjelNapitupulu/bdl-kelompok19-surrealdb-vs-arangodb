import os
from pathlib import Path

from dotenv import load_dotenv
from surrealdb import Surreal, RecordID

from benchmarks.common import DBAdapter

load_dotenv(Path(__file__).resolve().parents[2] / ".env")


class SurrealAdapter(DBAdapter):
    name = "surrealdb"
    container_name = "bdl-surrealdb"
    volume_name = "bdl-surreal-data"

    def connect(self):
        self.db = Surreal("ws://localhost:8000", timeout=None)
        self.db.signin({"username": "root", "password": os.environ["SURREAL_PASS"]})
        self.db.use("bench", "bench")

    def reset(self):
        self.db.query("REMOVE TABLE IF EXISTS artikel; DEFINE TABLE artikel;").execute()

    def bulk_insert_batch(self, rows):
        self.db.query("INSERT INTO artikel $rows RETURN NONE;", {"rows": rows}).execute()

    def create_indexes(self):
        self.db.query("DEFINE INDEX idx_label ON artikel FIELDS label;").execute()

    def create_vector_index(self):
        # Parameter dicatat untuk laporan. Cek nilai bawaan EFC/M di dokumentasi v4.1.0.
        self.db.query(
            "DEFINE INDEX idx_vektor ON artikel FIELDS embedding "
            "HNSW DIMENSION 384 DIST COSINE TYPE F32 EFC 150 M 12;").execute()

    def read_by_key(self, doc_id):
        return self.db.query("SELECT * FROM ONLY $id;", {"id": RecordID("artikel", doc_id)}).execute()[0]

    def query_filter(self, label, min_len, limit):
        return self.db.query(
            "SELECT VALUE id FROM artikel WHERE label = $label AND text_length > $min_len LIMIT $limit;",
            {"label": label, "min_len": min_len, "limit": limit}).execute()[0]

    def query_aggregate(self):
        return self.db.query(
            "SELECT label, count() AS jumlah, math::mean(text_length) AS rata FROM artikel GROUP BY label;").execute()[0]

    def update_one(self, doc_id):
        self.db.query("UPDATE $id SET reviewed = true RETURN NONE;",
                      {"id": RecordID("artikel", doc_id)}).execute()

    def vector_search(self, vector, k):
        rows = self.db.query(
            f"SELECT id, vector::distance::knn() AS jarak FROM artikel WHERE embedding <|{k},100|> $q ORDER BY jarak;",
            {"q": vector}).execute()[0]
        return [int(r["id"].id) for r in rows]

    def close(self):
        self.db.close()
