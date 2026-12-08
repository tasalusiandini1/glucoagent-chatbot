"""Fungsi setiap agen (Node) pada sistem GlucoAgent."""
import numpy as np
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda

from model_ml import FITUR, KOLOM_NOL_TIDAK_WAJAR, NAMA_KOLOM, muat_model
from state import StatusPasien

# Batas nilai yang masih masuk akal secara medis (di luar ini dianggap salah input)
RENTANG_WAJAR = {
    "kehamilan": (0, 20),
    "glukosa": (40, 300),
    "tekanan_darah": (30, 150),
    "ketebalan_kulit": (5, 100),
    "insulin": (10, 900),
    "bmi": (12, 70),
    "riwayat_keluarga": (0, 3),
    "usia": (18, 100),
}
BATAS_TINGGI = 0.70     # probabilitas >= 0.70 -> risiko TINGGI
BATAS_SEDANG = 0.40     # probabilitas >= 0.40 -> risiko SEDANG


# =====================================================================
# AGEN 1 - VALIDATOR DATA
# =====================================================================
def bersihkan(data: dict) -> dict:
    """Merapikan nama kolom, konversi angka, cek validitas, dan imputasi median."""
    _, info = muat_model()
    median = info["median_imputasi"]
    catatan, bersih, kosong = [], {}, []
    valid = True

    # 1) Terima nama kolom asli (preg, plas, ...) maupun nama baru (glukosa, ...)
    seragam = {}
    for kunci, nilai in (data or {}).items():
        kunci = str(kunci).strip().lower()
        seragam[NAMA_KOLOM.get(kunci, kunci)] = nilai

    # 2) Konversi ke angka dan cek kelengkapan
    for kolom in FITUR:
        nilai = seragam.get(kolom)
        try:
            angka = float(str(nilai).strip())
        except (TypeError, ValueError):
            catatan.append(f"{kolom} kosong / bukan angka")
            valid = False
            continue

        # 3) Nilai 0 yang mustahil secara biologis = data kosong -> imputasi median
        if kolom in KOLOM_NOL_TIDAK_WAJAR and angka == 0:
            kosong.append(kolom)
            angka = median[kolom]
        else:
            bawah, atas = RENTANG_WAJAR[kolom]
            if not bawah <= angka <= atas:
                catatan.append(f"{kolom}={angka:g} di luar rentang wajar ({bawah}-{atas})")
                valid = False
        bersih[kolom] = round(angka, 3)

    # 4) Aturan kelayakan: glukosa wajib ada, dan maksimal 2 kolom boleh diimputasi
    if "glukosa" in kosong:
        catatan.append("glukosa bernilai 0 (wajib ada untuk skrining)")
        valid = False
    if len(kosong) > 2:
        catatan.append(f"terlalu banyak data kosong ({len(kosong)} kolom: {', '.join(kosong)})")
        valid = False
    elif kosong:
        catatan.append(f"imputasi median pada: {', '.join(kosong)}")

    return {"data_bersih": bersih, "valid": valid, "catatan_validasi": catatan}


def validasi_node(keadaan: StatusPasien):
    validator = RunnableLambda(bersihkan)          # LangChain Runnable
    return validator.invoke(keadaan.get("data_mentah", {}))


# =====================================================================
# AGEN 2 - KLASIFIKATOR ML (model AI services: klasifikasi)
# =====================================================================
def klasifikasi_node(keadaan: StatusPasien):
    model, _ = muat_model()
    data = keadaan["data_bersih"]
    X = np.array([[data[f] for f in FITUR]], dtype=float)
    prob = float(model.predict_proba(X)[0, 1])
    return {
        "probabilitas": round(prob, 4),
        "prediksi": "Positif" if prob >= 0.5 else "Negatif",
    }


# =====================================================================
# AGEN 3 - ANALIS FAKTOR RISIKO (berjalan paralel dengan Agen 2)
# =====================================================================
def analisis_faktor_node(keadaan: StatusPasien):
    d = keadaan["data_bersih"]
    faktor = []
    if d["glukosa"] >= 140:
        faktor.append(f"Glukosa tinggi ({d['glukosa']:g} mg/dL, batas 140)")
    if d["bmi"] >= 30:
        faktor.append(f"Obesitas (BMI {d['bmi']:g}, batas 30)")
    if d["usia"] >= 45:
        faktor.append(f"Usia {d['usia']:g} tahun (>= 45)")
    if d["riwayat_keluarga"] >= 0.5:
        faktor.append(f"Riwayat keluarga kuat (skor {d['riwayat_keluarga']:g})")
    if d["tekanan_darah"] >= 90:
        faktor.append(f"Tekanan darah diastolik tinggi ({d['tekanan_darah']:g} mmHg)")
    if d["kehamilan"] >= 6:
        faktor.append(f"Riwayat kehamilan banyak ({d['kehamilan']:g} kali)")
    return {"faktor_risiko": faktor}


# =====================================================================
# AGEN 4 - PENILAI RISIKO (menggabungkan hasil Agen 2 dan Agen 3)
# =====================================================================
def penilaian_risiko_node(keadaan: StatusPasien):
    prob = keadaan["probabilitas"]
    jumlah_faktor = len(keadaan.get("faktor_risiko", []))

    if prob >= BATAS_TINGGI:
        tingkat, alasan = "TINGGI", f"probabilitas model {prob:.0%} >= {BATAS_TINGGI:.0%}"
    elif prob >= BATAS_SEDANG:
        tingkat, alasan = "SEDANG", f"probabilitas model {prob:.0%} di antara {BATAS_SEDANG:.0%}-{BATAS_TINGGI:.0%}"
    else:
        tingkat, alasan = "RENDAH", f"probabilitas model {prob:.0%} < {BATAS_SEDANG:.0%}"

    # Eskalasi: model bilang rendah, tapi faktor klinis banyak -> naik ke SEDANG
    if tingkat == "RENDAH" and jumlah_faktor >= 3:
        tingkat = "SEDANG"
        alasan += f", dinaikkan karena terdapat {jumlah_faktor} faktor risiko klinis"
    return {"tingkat_risiko": tingkat, "alasan_risiko": alasan}


# =====================================================================
# AGEN 5 - PEMBERI REKOMENDASI (satu Node per jalur)
# =====================================================================
def rujukan_node(keadaan: StatusPasien):
    return {"rekomendasi": [
        "Segera rujuk ke dokter / fasilitas kesehatan untuk pemeriksaan HbA1c dan gula darah puasa.",
        "Batasi konsumsi gula dan karbohidrat sederhana mulai sekarang.",
        "Lakukan pemantauan gula darah rutin sesuai arahan dokter.",
    ]}


def pemantauan_node(keadaan: StatusPasien):
    return {"rekomendasi": [
        "Lakukan pemeriksaan gula darah ulang dalam 3 bulan.",
        "Terapkan pola makan seimbang dan aktivitas fisik minimal 150 menit per minggu.",
        "Konsultasikan faktor risiko yang ditemukan dengan tenaga kesehatan.",
    ]}


def edukasi_node(keadaan: StatusPasien):
    return {"rekomendasi": [
        "Pertahankan pola hidup sehat dan berat badan ideal.",
        "Lakukan skrining gula darah rutin setiap 1 tahun.",
    ]}


def tinjauan_manual_node(keadaan: StatusPasien):
    return {
        "tingkat_risiko": "TINJAUAN",
        "alasan_risiko": "data tidak valid sehingga tidak diproses model",
        "rekomendasi": [
            "Periksa dan lengkapi ulang data pasien sebelum skrining dilakukan.",
            "Lakukan pengukuran ulang untuk kolom yang bermasalah.",
        ],
    }


# =====================================================================
# AGEN 6 - PELAPOR (menyusun laporan memakai LangChain PromptTemplate)
# =====================================================================
TEMPLATE_LAPORAN = PromptTemplate.from_template(
    "=== LAPORAN SKRINING GLUCOAGENT ===\n"
    "Tingkat risiko : {tingkat}\n"
    "Prediksi model : {prediksi}\n"
    "Alasan         : {alasan}\n"
    "Catatan data   : {catatan}\n"
    "Faktor risiko  : {faktor}\n"
    "Rekomendasi    :\n{rekomendasi}\n\n"
    "Catatan        : hasil ini adalah skrining awal, bukan diagnosis medis."
)


def laporan_node(keadaan: StatusPasien):
    prob = keadaan.get("probabilitas")
    teks = TEMPLATE_LAPORAN.format(
        tingkat=keadaan.get("tingkat_risiko", "-"),
        prediksi=f"{keadaan['prediksi']} (probabilitas {prob:.0%})" if prob is not None else "-",
        alasan=keadaan.get("alasan_risiko", "-"),
        catatan="; ".join(keadaan.get("catatan_validasi", [])) or "data lengkap",
        faktor="; ".join(keadaan.get("faktor_risiko", [])) or "tidak ada",
        rekomendasi="\n".join(f"  - {r}" for r in keadaan.get("rekomendasi", [])),
    )
    return {"laporan": teks}
