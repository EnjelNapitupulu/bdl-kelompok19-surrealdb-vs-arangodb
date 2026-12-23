from arango import ArangoClient
from getpass import getpass

# Koneksi ke container latihan
client = ArangoClient(hosts="http://localhost:8530")

db = client.db(
    "_system",
    username="root",
    password=getpass("Password ArangoDB: ")
)

print("=" * 55)
print("PENGUJIAN TRANSAKSI ARANGODB")
print("=" * 55)
print("Versi ArangoDB:", db.version())

# Collection khusus pengujian transaksi
nama_collection = "uji_transaksi"

if not db.has_collection(nama_collection):
    db.create_collection(nama_collection)

col = db.collection(nama_collection)

# Reset data awal khusus collection pengujian
col.insert(
    {"_key": "akun_a", "saldo": 1000},
    overwrite=True
)

col.insert(
    {"_key": "akun_b", "saldo": 500},
    overwrite=True
)


def tampilkan_saldo(judul):
    a = col.get("akun_a")["saldo"]
    b = col.get("akun_b")["saldo"]

    print("\n" + judul)
    print("Saldo akun A :", a)
    print("Saldo akun B :", b)
    print("Total saldo  :", a + b)

    return a, b


tampilkan_saldo("KONDISI AWAL")

# ========================================
# PENGUJIAN COMMIT
# ========================================

trx = db.begin_transaction(
    write=nama_collection,
    sync=True
)

trx_col = trx.collection(nama_collection)

try:
    trx_col.update(
        {"_key": "akun_a", "saldo": 800}
    )

    trx_col.update(
        {"_key": "akun_b", "saldo": 700}
    )

    trx.commit_transaction()

except Exception:
    trx.abort_transaction()
    raise

hasil = tampilkan_saldo("SETELAH COMMIT")

print(
    "STATUS COMMIT:",
    "PASS" if hasil == (800, 700) else "FAIL"
)

# ========================================
# PENGUJIAN ROLLBACK
# ========================================

trx = db.begin_transaction(
    write=nama_collection
)

trx_col = trx.collection(nama_collection)

try:
    trx_col.update(
        {"_key": "akun_a", "saldo": 500}
    )

    trx_col.update(
        {"_key": "akun_b", "saldo": 1000}
    )

finally:
    trx.abort_transaction()

hasil = tampilkan_saldo("SETELAH ROLLBACK")

print(
    "STATUS ROLLBACK:",
    "PASS" if hasil == (800, 700) else "FAIL"
)

print("\n" + "=" * 55)
print("PENGUJIAN SELESAI")
print("=" * 55)
