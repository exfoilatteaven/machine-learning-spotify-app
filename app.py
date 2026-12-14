"""Aplikasi pengelompokan performa lagu Spotify (K-Means, k=3)."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from flask import Flask, jsonify, request, send_file

BASE = Path(__file__).parent
MODEL_PATH = BASE / "spotify_kmeans.pth"
DATA_PATH = BASE / "most_streamed_spotify_2025.csv"  # opsional: untuk daftar lagu & grafik
MIN_TRAIN_TOTAL = 100_000_000  # data latih hanya berisi lagu >= +-100 juta stream

SARAN = {
    "Performa Tinggi": "Pertahankan: playlist besar, kolaborasi, dan iklan retensi.",
    "Performa Sedang": "Prioritas dorongan promosi: berpotensi naik ke performa tinggi.",
    "Performa Rendah": "Hemat biaya: kelola sebagai katalog, bukan prioritas promosi.",
}

model = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
app = Flask(__name__)


def predict(values):
    """values: array [n, 3] = total streams, daily streams, share harian (%)."""
    x = torch.tensor(np.log1p(np.asarray(values, dtype=np.float64)))
    z = (x - model["scaler_mean"]) / model["scaler_scale"]
    idx = torch.cdist(z, model["centroids"]).argmin(dim=1)
    return [model["cluster_names"][int(i)] for i in idx]


@app.get("/")
def home():
    return send_file(BASE / "index.html")


@app.post("/api/predict")
def api_predict():
    body = request.get_json(silent=True) or {}
    try:
        total = float(body["total"])
        daily = float(body["daily"])
    except (KeyError, TypeError, ValueError):
        return jsonify(error="Total streams dan daily streams harus berupa angka."), 400
    if not (np.isfinite(total) and np.isfinite(daily)) or total <= 0 or daily <= 0:
        return jsonify(error="Angka harus lebih besar dari 0."), 400
    if daily > total:
        return jsonify(error="Daily streams tidak boleh melebihi total streams."), 400

    share = daily / total * 100
    cluster = predict([[total, daily, share]])[0]
    warning = None
    if total < MIN_TRAIN_TOTAL:
        warning = ("Total stream di bawah 100 juta berada di luar data latih, "
                   "jadi hasilnya kurang bisa dipercaya.")
    return jsonify(cluster=cluster, share=round(share, 4),
                   saran=SARAN[cluster], warning=warning)


@app.get("/api/songs")
def api_songs():
    if not DATA_PATH.exists():
        return jsonify(songs=[])
    df = pd.read_csv(DATA_PATH)
    df["cluster"] = predict(df[model["features"]].values)
    cols = ["track", "artist", "spotify_streams_total", "daily_streams", "cluster"]
    return jsonify(songs=df[cols].to_dict(orient="records"))


if __name__ == "__main__":
    app.run(debug=False, port=5000)
