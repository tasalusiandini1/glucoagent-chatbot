"""Orkestrasi Multi-Agent System GlucoAgent menggunakan LangGraph."""
import csv
from collections import Counter
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from model_ml import DATASET, muat_model
from nodes import (
    analisis_faktor_node, edukasi_node, klasifikasi_node, laporan_node,
    pemantauan_node, penilaian_risiko_node, rujukan_node, tinjauan_manual_node,
    validasi_node,
)
from state import StatusPasien


# ---------------------------------------------------------------------
# Conditional Routing
# ---------------------------------------------------------------------
def cek_validitas(keadaan: StatusPasien):
    """Percabangan 1: data valid diproses paralel oleh Agen 2 & 3, sisanya ditinjau."""
    if keadaan.get("valid"):
        return ["klasifikasi_node", "analisis_faktor_node"]
    return "tinjauan_manual_node"


def tentukan_jalur_risiko(keadaan: StatusPasien):
    """Percabangan 2: arahkan ke Node rekomendasi sesuai tingkat risiko."""
    return {
        "TINGGI": "rujukan_node",
        "SEDANG": "pemantauan_node",
        "RENDAH": "edukasi_node",
    }[keadaan["tingkat_risiko"]]


# ---------------------------------------------------------------------
# Graph 1: skrining satu pasien
# ---------------------------------------------------------------------
alur = StateGraph(StatusPasien)

alur.add_node("validasi_node", validasi_node)                  # Agen 1
alur.add_node("klasifikasi_node", klasifikasi_node)            # Agen 2
alur.add_node("analisis_faktor_node", analisis_faktor_node)    # Agen 3
alur.add_node("penilaian_risiko_node", penilaian_risiko_node)  # Agen 4
alur.add_node("rujukan_node", rujukan_node)                    # Agen 5
alur.add_node("pemantauan_node", pemantauan_node)              # Agen 5
alur.add_node("edukasi_node", edukasi_node)                    # Agen 5
alur.add_node("tinjauan_manual_node", tinjauan_manual_node)    # Agen 5
alur.add_node("laporan_node", laporan_node)                    # Agen 6

alur.add_edge(START, "validasi_node")
alur.add_conditional_edges("validasi_node", cek_validitas, {
    "klasifikasi_node": "klasifikasi_node",
    "analisis_faktor_node": "analisis_faktor_node",
    "tinjauan_manual_node": "tinjauan_manual_node",
})
# Agen 4 menunggu Agen 2 dan Agen 3 selesai (join)
alur.add_edge(["klasifikasi_node", "analisis_faktor_node"], "penilaian_risiko_node")
alur.add_conditional_edges("penilaian_risiko_node", tentukan_jalur_risiko, {
    "rujukan_node": "rujukan_node",
    "pemantauan_node": "pemantauan_node",
    "edukasi_node": "edukasi_node",
})
for node in ["rujukan_node", "pemantauan_node", "edukasi_node", "tinjauan_manual_node"]:
    alur.add_edge(node, "laporan_node")
alur.add_edge("laporan_node", END)

graf = alur.compile()


# ---------------------------------------------------------------------
# Graph 2: skrining seluruh dataset
# ---------------------------------------------------------------------
class StatusSemua(TypedDict, total=False):
    jalankan_semua: bool
    batas_data: int          # opsional: proses N data pertama saja (0 = semua)
    daftar_pasien: list[dict]
    hasil: list[dict]
    ringkasan: dict


def muat_data_node(keadaan: StatusSemua):
    if not keadaan.get("jalankan_semua", False):
        return {"daftar_pasien": []}
    with DATASET.open(encoding="utf-8-sig", newline="") as berkas:
        daftar = list(csv.DictReader(berkas))
    batas = keadaan.get("batas_data") or 0
    return {"daftar_pasien": daftar[:batas] if batas > 0 else daftar}


def skrining_batch_node(keadaan: StatusSemua):
    hasil = []
    for nomor, baris in enumerate(keadaan.get("daftar_pasien", []), start=1):
        baris = dict(baris)
        label = baris.pop("class", "").strip()
        keluaran = graf.invoke({"data_mentah": baris})
        hasil.append({
            "no": nomor,
            "glukosa": keluaran["data_bersih"].get("glukosa"),
            "bmi": keluaran["data_bersih"].get("bmi"),
            "usia": keluaran["data_bersih"].get("usia"),
            "probabilitas": keluaran.get("probabilitas"),
            "tingkat_risiko": keluaran["tingkat_risiko"],
            "jumlah_faktor": len(keluaran.get("faktor_risiko", [])),
            "label_asli": "Positif" if label == "tested_positive" else "Negatif",
        })
    return {"hasil": hasil}


def ringkasan_node(keadaan: StatusSemua):
    hasil = keadaan.get("hasil", [])
    if not hasil:
        return {"ringkasan": {}}
    jumlah = Counter(h["tingkat_risiko"] for h in hasil)
    positif = Counter(h["tingkat_risiko"] for h in hasil if h["label_asli"] == "Positif")
    _, info = muat_model()
    tingkat_list = ["TINGGI", "SEDANG", "RENDAH", "TINJAUAN"]
    return {"ringkasan": {
        "total_pasien": len(hasil),
        **{t: jumlah.get(t, 0) for t in tingkat_list},
        "persen_positif_asli_per_tingkat": {
            t: f"{positif.get(t, 0) / jumlah[t]:.0%}" for t in tingkat_list if jumlah.get(t)
        },
        "model": info["model_terpilih"],
        "evaluasi_model_data_uji": info["evaluasi_data_uji"][info["model_terpilih"]],
    }}


alur_semua = StateGraph(StatusSemua)
alur_semua.add_node("muat_data_node", muat_data_node)
alur_semua.add_node("skrining_batch_node", skrining_batch_node)
alur_semua.add_node("ringkasan_node", ringkasan_node)
alur_semua.add_edge(START, "muat_data_node")
alur_semua.add_edge("muat_data_node", "skrining_batch_node")
alur_semua.add_edge("skrining_batch_node", "ringkasan_node")
alur_semua.add_edge("ringkasan_node", END)

graf_semua = alur_semua.compile()
