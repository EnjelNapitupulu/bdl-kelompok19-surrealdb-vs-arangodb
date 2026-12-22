# Dataset

Dataset: **AG News** (split train, 120.000 artikel berita, 4 kategori seimbang), embedding
**all-MiniLM-L6-v2** (384 dimensi, ternormalisasi). Berkas data besar tidak di-commit.

## Membuat dataset (cukup satu orang, sekali saja)
```
pip install -r requirements-data.txt
python data/prepare_dataset.py
```
Keluaran di `data/`: `ag_news_meta.csv`, `ag_news_embeddings.npy`, `queries.npy`,
`ground_truth.npy`, `read_ids.npy`, `update_ids.npy`, `dataset_info.json`.

Seluruh anggota HARUS memakai berkas yang sama. Bagikan hasilnya lewat tautan unduhan
(mis. Google Drive) dan tulis tautannya di sini: `[tautan]`.

`dataset_info.json` berisi angka untuk Tabel 4.2 pada laporan (jumlah record, dimensi,
ukuran berkas, waktu pembuatan embedding).

## Uji cepat tanpa database
```
python -m benchmarks.run_benchmark --db example --limit 5000 --repeats 1 --out results/raw/smoke.csv
```
Hasil uji cepat tidak boleh dipakai di laporan.
