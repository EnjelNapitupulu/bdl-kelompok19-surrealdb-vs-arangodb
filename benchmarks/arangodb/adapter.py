import os
from arango import ArangoClient
from benchmarks.common import DBAdapter


class ArangoAdapter(DBAdapter):

    name = "arangodb"

    container_name = "benchmark-arangodb-arangodb-1"
    volume_name = "benchmark-arangodb_arango-data"

    # 1. Koneksi ke ArangoDB
    def connect(self):
        self.client = ArangoClient(
            hosts="http://127.0.0.1:8529",
            request_timeout=1800
        )

        password = os.environ["ARANGO_ROOT_PASSWORD"]

        system_db = self.client.db(
            "_system",
            username="root",
            password=password,
            verify=True
        )

        if not system_db.has_database("bdl19_benchmark"):
            system_db.create_database("bdl19_benchmark")

        self.db = self.client.db(
            "bdl19_benchmark",
            username="root",
            password=password,
            verify=True
        )

    # 2. Reset collection sebelum setiap pengulangan
    def reset(self):
        if self.db.has_collection("artikel"):
            self.db.delete_collection("artikel")

        self.collection = self.db.create_collection(
            "artikel",
            sync=True
        )

    # 3. Bulk insert
    def bulk_insert_batch(self, rows):
        docs = [
            dict(row, _key=str(row["id"]))
            for row in rows
        ]

        self.db.aql.execute(
            """
            FOR doc IN @docs
                INSERT doc INTO artikel
                OPTIONS { waitForSync: true }
            """,
            bind_vars={"docs": docs}
        )

    # 4. Membuat indeks label
    def create_indexes(self):
        self.collection.add_index({
            "type": "persistent",
            "name": "idx_label",
            "fields": ["label"]
        })

    # 5. Membuat indeks vektor
    def create_vector_index(self):
        count = self.collection.count()

        n_lists = min(512, max(1, count // 100))
        self.n_probe = min(
            int(os.getenv("ARANGO_NPROBE", "10")),
            n_lists
        )

        index = self.collection.add_index({
            "type": "vector",
            "name": "idx_embedding",
            "fields": ["embedding"],
            "inBackground": False,
            "parallelism": 2,
            "params": {
                "dimension": 384,
                "metric": "cosine",
                "nLists": n_lists,
                "defaultNProbe": self.n_probe,
                "factory": f"IVF{n_lists},Flat"
            }
        })

        print("Vector index:", index, flush=True)

        if index.get("trainingState") not in (None, "ready"):
            raise RuntimeError(
                f"Vector index belum siap: {index}"
            )

    # 6. Read by key
    def read_by_key(self, doc_id):
        result = self.collection.get(str(doc_id))

        if result is None:
            raise RuntimeError(
                f"Dokumen {doc_id} tidak ditemukan"
            )

        return result

    # 7. Filter
    def query_filter(self, label, min_len, limit):
        return list(self.db.aql.execute(
            """
            FOR doc IN artikel
                FILTER doc.label == @label
                AND doc.text_length > @min_len
                LIMIT @limit
                RETURN doc.id
            """,
            bind_vars={
                "label": label,
                "min_len": min_len,
                "limit": limit
            }
        ))

    # 8. Agregasi
    def query_aggregate(self):
        return list(self.db.aql.execute(
            """
            FOR doc IN artikel
                COLLECT label = doc.label
                AGGREGATE
                    jumlah = COUNT(1),
                    rata = AVERAGE(doc.text_length)
                RETURN {
                    label: label,
                    jumlah: jumlah,
                    rata: rata
                }
            """
        ))

    # 9. Update
    def update_one(self, doc_id):
        self.db.aql.execute(
            """
            UPDATE @key
            WITH { reviewed: true }
            IN artikel
            OPTIONS { waitForSync: true }
            """,
            bind_vars={"key": str(doc_id)}
        )

    # 10. Vector similarity search
    def vector_search(self, vector, k):
        result = self.db.aql.execute(
            """
            FOR doc IN artikel
                SORT APPROX_NEAR_COSINE(
                    doc.embedding,
                    @vector,
                    { nProbe: @nprobe }
                ) DESC
                LIMIT @k
                RETURN doc.id
            """,
            bind_vars={
                "vector": vector,
                "nprobe": self.n_probe,
                "k": k
            }
        )

        return [int(doc_id) for doc_id in result]

    # 11. Menutup koneksi
    def close(self):
        self.client.close()
