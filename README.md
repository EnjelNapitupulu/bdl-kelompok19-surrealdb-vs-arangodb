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
- CPU: Intel Core i7-13650HX (14 core, 20 thread)
- RAM: 16 GB, SSD 1 TB
- OS: Windows 11 Home Single Language
- Docker 29.10.2, Python 3.14.6
- SurrealDB 4.1.0, ArangoDB 3.12.15
- Batas container: 2 CPU, 4 GB RAM

## Dataset
AG News: https://huggingface.co/datasets/fancyzhx/ag_news

File yang harus ada di folder `data/`: `ag_news_meta.csv`, `ag_news_embeddings.npy`, `queries.npy`, `ground_truth.npy`, `read_ids.npy`, `update_ids.npy`.

## Cara Menjalankan
Semua perintah dijalankan di PowerShell dari root repo. Buat file `.env` berisi `SURREAL_PASS=...` dan `ARANGO_ROOT_PASSWORD=...` (jangan di-commit).

```
py -m pip install -r requirements.txt
```

### SurrealDB
```
$env:SURREAL_PASS = "isi-password-di-.env"
docker compose --env-file .env -f surrealdb\docker-compose.yml up -d
py -m benchmarks.run_benchmark --db surrealdb --repeats 3
docker compose --env-file .env -f surrealdb\docker-compose.yml stop
```

### ArangoDB
```
$env:ARANGO_ROOT_PASSWORD = "isi-password-di-.env"
$env:ARANGO_NPROBE = "80"
docker compose -p benchmark-arangodb --env-file .env -f arangodb\docker-compose.yml up -d
py -m benchmarks.run_benchmark --db arangodb --repeats 3
docker compose -p benchmark-arangodb --env-file .env -f arangodb\docker-compose.yml stop
```

## Struktur Folder
- `data/` dataset dan skrip persiapan
- `benchmarks/` skrip benchmark per database
- `results/` hasil mentah, olahan, dan grafik
- `docs/` laporan dan paper
- `analysis/` skrip pengolahan hasil
