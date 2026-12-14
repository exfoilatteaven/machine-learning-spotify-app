# Pengelompokan Performa Lagu Spotify

Tugas Besar Machine Learning Part 3 - Rachma Assyifa (202343501550)

Aplikasi web untuk mengelompokkan performa lagu (Tinggi / Sedang / Rendah) dengan K-Means (k=3),
sebagai dukungan strategi promosi label musik.

## Teknologi
Python, Flask (backend), VueJS (frontend), PyTorch (format model `.pth`).

## Isi
- `app.py` : backend dan prediksi
- `index.html` : tampilan
- `spotify_kmeans.pth` : parameter model hasil training di Google Colab
- `most_streamed_spotify_2025.csv` : data untuk daftar lagu dan grafik

## Cara menjalankan
```
pip install -r requirements.txt
python app.py
```
Buka http://127.0.0.1:5000

## Sumber data
Kaggle: Most Streamed Spotify Songs 2025 (Kyle Feng).
