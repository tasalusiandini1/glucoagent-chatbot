"""Pelatihan dan pemuatan model klasifikasi diabetes (dipakai Agen 2)."""
import csv
import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FOLDER = Path(__file__).parent
DATASET = FOLDER / "pima-indians-diabetes.csv"
FILE_MODEL = FOLDER / "model" / "model_diabetes.joblib"
FILE_INFO = FOLDER / "model" / "info_model.json"

# Nama kolom asli dataset -> nama yang lebih jelas
NAMA_KOLOM = {
    "preg": "kehamilan",
    "plas": "glukosa",
    "pres": "tekanan_darah",
    "skin": "ketebalan_kulit",
    "insu": "insulin",
    "mass": "bmi",
    "pedi": "riwayat_keluarga",
    "age": "usia",
}
FITUR = list(NAMA_KOLOM.values())
# Kolom yang nilai 0-nya mustahil secara biologis (dianggap data kosong)
KOLOM_NOL_TIDAK_WAJAR = ["glukosa", "tekanan_darah", "ketebalan_kulit", "insulin", "bmi"]


def baca_dataset():
    """Membaca CSV dan mengembalikan list baris (dict) dengan nama kolom baru."""
    with DATASET.open(encoding="utf-8-sig", newline="") as berkas:
        baris = []
        for data in csv.DictReader(berkas):
            item = {NAMA_KOLOM[k]: float(v) for k, v in data.items() if k in NAMA_KOLOM}
            item["label"] = 1 if data["class"].strip() == "tested_positive" else 0
            baris.append(item)
    return baris


def latih_model(verbose=True):
    """Melatih dua model, memilih yang terbaik (F1-score), lalu menyimpannya."""
    data = baca_dataset()
    X = np.array([[d[f] for f in FITUR] for d in data], dtype=float)
    y = np.array([d["label"] for d in data])

    X_latih, X_uji, y_latih, y_uji = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Median dihitung dari data latih saja (nilai 0 tidak wajar diabaikan)
    median = {}
    for i, kolom in enumerate(FITUR):
        nilai = X_latih[:, i]
        if kolom in KOLOM_NOL_TIDAK_WAJAR:
            nilai = nilai[nilai > 0]
        median[kolom] = float(np.median(nilai))

    def imputasi(matriks):
        hasil = matriks.copy()
        for i, kolom in enumerate(FITUR):
            if kolom in KOLOM_NOL_TIDAK_WAJAR:
                hasil[hasil[:, i] == 0, i] = median[kolom]
        return hasil

    X_latih, X_uji = imputasi(X_latih), imputasi(X_uji)

    kandidat = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=6, min_samples_leaf=3, random_state=42
        ),
    }

    evaluasi = {}
    for nama, model in kandidat.items():
        model.fit(X_latih, y_latih)
        prob = model.predict_proba(X_uji)[:, 1]
        pred = (prob >= 0.5).astype(int)
        evaluasi[nama] = {
            "akurasi": round(accuracy_score(y_uji, pred), 4),
            "presisi": round(precision_score(y_uji, pred), 4),
            "recall": round(recall_score(y_uji, pred), 4),
            "f1": round(f1_score(y_uji, pred), 4),
            "roc_auc": round(roc_auc_score(y_uji, prob), 4),
        }

    terbaik = max(evaluasi, key=lambda n: evaluasi[n]["f1"])
    FILE_MODEL.parent.mkdir(exist_ok=True)
    joblib.dump(kandidat[terbaik], FILE_MODEL)
    info = {
        "model_terpilih": terbaik,
        "fitur": FITUR,
        "median_imputasi": median,
        "jumlah_data_latih": int(len(y_latih)),
        "jumlah_data_uji": int(len(y_uji)),
        "evaluasi_data_uji": evaluasi,
    }
    FILE_INFO.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")

    if verbose:
        print("HASIL PELATIHAN MODEL (data uji 20%)\n")
        print(f"{'Model':<22}{'Akurasi':>9}{'Presisi':>9}{'Recall':>9}{'F1':>8}{'ROC-AUC':>9}")
        for nama, m in evaluasi.items():
            print(f"{nama:<22}{m['akurasi']:>9.3f}{m['presisi']:>9.3f}{m['recall']:>9.3f}"
                  f"{m['f1']:>8.3f}{m['roc_auc']:>9.3f}")
        print(f"\nModel terpilih : {terbaik} (F1-score tertinggi)")
        print(f"Disimpan di    : {FILE_MODEL.relative_to(FOLDER)}")
    return info


@lru_cache(maxsize=1)
def muat_model():
    """Memuat model dan info; melatih otomatis jika file model belum ada."""
    if not FILE_MODEL.exists() or not FILE_INFO.exists():
        latih_model(verbose=False)
    return joblib.load(FILE_MODEL), json.loads(FILE_INFO.read_text(encoding="utf-8"))


if __name__ == "__main__":
    latih_model()
