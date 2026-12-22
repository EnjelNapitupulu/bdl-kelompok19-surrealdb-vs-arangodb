from getpass import getpass
from surrealdb import Surreal

with Surreal("ws://localhost:8000") as db:
    db.signin({"username": "root", "password": getpass("Password: ")})
    db.use("main", "main")
    print(db.query("RETURN 'koneksi berhasil'").execute())