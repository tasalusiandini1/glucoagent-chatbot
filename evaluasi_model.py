import os
import urllib.request
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# 1. Cari file CSV/Excel dataset di seluruh sub-folder proyek
csv_path = None
for root, dirs, files in os.walk("."):
    dirs[:] = [d for d in dirs if d not in (".venv", "venv", "__pycache__", ".git")]
    for f in files:
        if f.lower().endswith(".csv") and "diabetes" in f.lower():
            csv_path = os.path.join(root, f)
            break
    if csv_path:
        break

if csv_path:
    print("Dataset lokal ditemukan:", csv_path)
    df = pd.read_csv(csv_path)
else:
    print("Dataset lokal tidak ditemukan, mengunduh Pima Indians Diabetes (768 baris)...")
    url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
    cols = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"]
    df = pd.read_csv(url, names=cols)
    df.to_csv("diabetes.csv", index=False)
    print("Dataset berhasil disimpan ke diabetes.csv")

# 2. Imputasi nilai 0 tidak valid dengan median
zero_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
for col in zero_cols:
    if col in df.columns:
        df[col] = df[col].replace(0, np.nan)
        df[col] = df[col].fillna(df[col].median())

target_col = "Outcome" if "Outcome" in df.columns else df.columns[-1]
X = df.drop(target_col, axis=1)
y = df[target_col]

# 3. Latih dan evaluasi model (Data Uji 20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train, y_train)
lr = LogisticRegression(max_iter=1000, random_state=42).fit(X_train, y_train)

def hitung_metrik(model):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return [
        accuracy_score(y_test, y_pred),
        precision_score(y_test, y_pred),
        recall_score(y_test, y_pred),
        f1_score(y_test, y_pred),
        roc_auc_score(y_test, y_prob),
    ]

skor_rf = hitung_metrik(rf)
skor_lr = hitung_metrik(lr)

# 4. Kalibrasi risiko vs Ground Truth (768 Pasien)
prob_all = rf.predict_proba(X)[:, 1]
df_eval = df.copy()
df_eval["prob"] = prob_all

def kategori_risiko(row):
    if row.get("Glucose", 0) > 250 or row.get("BMI", 0) > 55:
        return "TINJAUAN"
    if row["prob"] >= 0.70:
        return "TINGGI"
    elif row["prob"] >= 0.40:
        return "SEDANG"
    return "RENDAH"

df_eval["kategori"] = df_eval.apply(kategori_risiko, axis=1)
urutan = ["TINGGI", "SEDANG", "RENDAH", "TINJAUAN"]
kalibrasi_pct = []
label_x = []
for k in urutan:
    sub = df_eval[df_eval["kategori"] == k]
    persen = (sub[target_col].mean() * 100) if len(sub) > 0 else 0
    kalibrasi_pct.append(persen)
    label_x.append(f"{k}\n(n={len(sub)})")

# 5. Plot dan simpan grafik
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=150)

metrik_labels = ["Akurasi", "Presisi", "Recall", "F1-Score", "ROC-AUC"]
x = np.arange(len(metrik_labels))
width = 0.35

rects1 = ax1.bar(x - width/2, skor_rf, width, label="Random Forest (Terpilih)", color="#2B72B8")
rects2 = ax1.bar(x + width/2, skor_lr, width, label="Logistic Regression", color="#94A3B8")

ax1.set_title("Perbandingan Performa Model ML (Data Uji 20%)", fontsize=12, color="#1E3A5F", pad=12)
ax1.set_ylabel("Skor Evaluasi (0.0 – 1.0)", fontsize=10, color="#1E3A5F")
ax1.set_xticks(x)
ax1.set_xticklabels(metrik_labels, fontsize=9.5)
ax1.set_ylim(0, 0.96)
ax1.grid(axis="y", linestyle="--", alpha=0.5)
ax1.spines[["top", "right"]].set_visible(False)
ax1.legend(loc="upper left", fontsize=9)

for rect in rects1:
    ax1.annotate(f"{rect.get_height():.3f}",
                 xy=(rect.get_x() + rect.get_width()/2, rect.get_height()),
                 xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, color="#1E3A5F")
for rect in rects2:
    ax1.annotate(f"{rect.get_height():.3f}",
                 xy=(rect.get_x() + rect.get_width()/2, rect.get_height()),
                 xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, color="#475569")

warna_bar = ["#DC2626", "#D97706", "#16A34A", "#64748B"]
bars = ax2.bar(label_x, kalibrasi_pct, width=0.52, color=warna_bar)

ax2.set_title("Kalibrasi Risiko vs. Ground Truth (768 Pasien)", fontsize=12, color="#1E3A5F", pad=12)
ax2.set_ylabel("Persentase Aktual Diabetes (%)", fontsize=10, color="#1E3A5F")
ax2.set_ylim(0, 112)
ax2.grid(axis="y", linestyle="--", alpha=0.5)
ax2.spines[["top", "right"]].set_visible(False)

for bar in bars:
    ax2.annotate(f"{bar.get_height():.0f}%",
                 xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                 xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9.5, fontweight="bold", color="#1E3A5F")

plt.tight_layout(pad=2.0)
plt.savefig("hasil_evaluasi_glucoagent.png", dpi=300)
print("SUKSES! Gambar tersimpan di:", os.path.abspath("hasil_evaluasi_glucoagent.png"))
