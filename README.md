# Benchmark SurrealDB vs ArangoDB untuk Kebutuhan AI

Tugas Benchmark NoSQL - 12S3102 Basis Data Lanjut, Institut Teknologi Del.
Kelompok 19

## Anggota dan Peran
| Nama | Peran |
|---|---|
| Silvia | PJ SurrealDB |
| Laura | PJ ArangoDB |
| Enjel | PJ Eksperimen dan Analisis AI |

## Spesifikasi Lingkungan
(isi setelah eksperimen: CPU, RAM, OS, versi Docker, versi database)

## Cara Menjalankan
### SurrealDB (PowerShell, dari root repo)
Buat file `surrealdb/.env` berisi `SURREAL_PASS=...` (jangan di-commit).
Dataset harus sudah ada di folder `data/`.

```
py -m pip install -r requirements.txt
cd surrealdb
docker compose -p benchmark-surrealdb up -d
cd ..
$env:SURREAL_PASS = "isi-password-di-.env"
py -m benchmarks.run_benchmark --db surrealdb --repeats 3
```

## Struktur Folder
- `data/` dataset dan skrip persiapan
- `benchmarks/` skrip benchmark per database
- `results/` hasil mentah, olahan, dan grafik
- `docs/` laporan dan paper
- `analysis/` skrip pengolahan hasil
