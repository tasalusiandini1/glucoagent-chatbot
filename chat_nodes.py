"""Agen-agen chatbot GlucoAgent (Agen 7 sampai Agen 10) dan pemasok pasien untuk simulasi."""
import csv
import functools
import json
import os
import random
import re

from langchain_core.messages import AIMessage, HumanMessage

from chat_state import StatusChat
from llm import llm_aktif, tanya_llm
from model_ml import DATASET
from pengetahuan import cari

DATA_WAJIB = {
    "glukosa": "kadar gula darah (mg/dL, sebaiknya hasil tes 2 jam setelah minum larutan gula)",
    "usia": "usia (tahun)",
    "bmi": "BMI, atau berat badan (kg) dan tinggi badan (cm)",
    "tekanan_darah": "tekanan darah (contoh: 120/80)",
    "kehamilan": "jumlah kehamilan (isi 0 jika belum pernah hamil atau laki-laki)",
}
KE_KOLOM_DATASET = {
    "kehamilan": "preg", "glukosa": "plas", "tekanan_darah": "pres", "ketebalan_kulit": "skin",
    "insulin": "insu", "bmi": "mass", "riwayat_keluarga": "pedi", "usia": "age",
}
DISCLAIMER = (
    "Catatan: ini adalah skrining awal untuk edukasi, bukan diagnosis medis. "
    "Silakan konsultasikan hasilnya dengan dokter atau puskesmas terdekat."
)
KATA_MULAI_SIMULASI = ("mulai simulasi",)
KATA_SKRINING = (
    "cek risiko", "cek resiko", "skrining", "screening", "periksa risiko", "hitung risiko",
    "risiko saya", "resiko saya", "apakah saya diabetes", "apakah saya terkena",
)
KATA_TANYA = ("kenapa", "mengapa", "apa arti", "apa maksud", "bagaimana", "jelaskan", "maksudnya")
KATA_HASIL = ("risiko saya", "resiko saya", "hasil saya", "hasil skrining", "hasilnya", "kenapa", "mengapa")
KATA_SAPAAN = (
    "halo", "hai", "hallo", "hi", "pagi", "siang", "sore", "malam", "terima kasih",
    "makasih", "thanks", "assalamualaikum", "permisi",
)
KUERI_FAKTOR = {
    "glukosa": "gula darah tinggi diabetes pemeriksaan",
    "obesitas": "obesitas BMI berat badan diabetes",
    "bmi": "obesitas BMI berat badan diabetes",
    "usia": "usia risiko diabetes",
    "kehamilan": "riwayat kehamilan diabetes gestasional",
    "tekanan": "tekanan darah diabetes",
    "insulin": "insulin resistensi diabetes",
    "keluarga": "riwayat keluarga diabetes",
}
PERTANYAAN_ACAK = [
    "Apa saja gejala diabetes?",
    "Bagaimana cara mencegah diabetes?",
    "Apa itu HbA1c?",
    "Apa saja faktor risiko diabetes?",
    "Berapa kadar gula darah yang normal?",
    "Kenapa risiko saya begitu?",
    "Apa bedanya diabetes tipe 1 dan tipe 2?",
    "Makanan apa yang sebaiknya dihindari?",
    "Apakah diabetes bisa disembuhkan?",
    "Olahraga apa yang cocok untuk penderita diabetes?",
    "Apa itu pradiabetes?",
    "Kapan saya harus periksa ke dokter?",
    "Apakah diabetes bisa menurun dari orang tua?",
    "Apa komplikasi diabetes kalau tidak diobati?",
]


def _teks(pesan) -> str:
    isi = pesan.get("content") if isinstance(pesan, dict) else getattr(pesan, "content", "")
    if isinstance(isi, list):
        isi = " ".join(b.get("text", "") for b in isi if isinstance(b, dict))
    return str(isi or "")


def _jenis(pesan) -> str:
    return pesan.get("type", pesan.get("role", "")) if isinstance(pesan, dict) else getattr(pesan, "type", "")


def _pesan_pengguna(keadaan: StatusChat) -> list[str]:
    return [_teks(p) for p in keadaan.get("messages", []) if _jenis(p) in ("human", "user")]


def _pesan_terakhir(keadaan: StatusChat) -> str:
    for pesan in reversed(keadaan.get("messages", [])):
        if _jenis(pesan) in ("human", "user"):
            return _teks(pesan)
    return ""


def _angka(teks):
    try:
        return float(str(teks).replace(",", "."))
    except (TypeError, ValueError):
        return None


def _balas(teks: str, **tambahan) -> dict:
    """Satu tempat untuk menyimpan balasan: key 'balasan' dan pesan AI sekaligus."""
    return {"balasan": teks, "messages": [AIMessage(content=teks)], **tambahan}


def catat(nama: str):
    """Pembungkus node: mencatat OK/ERROR per agent. Saat simulasi, error dilewati dan dicatat.
    Di luar simulasi, error dilempar seperti biasa. Hanya selisih satu langkah yang dikembalikan."""
    def pembungkus(fungsi):
        @functools.wraps(fungsi)
        def jalan(keadaan):
            try:
                hasil = fungsi(keadaan) or {}
                catatan = {"ok": 1, "error": 0, "pesan_error": ""}
            except Exception as e:  # noqa: BLE001
                if not (keadaan.get("simulasi_aktif") or keadaan.get("simulasi_tanpa_batas")):
                    raise
                hasil = {}
                catatan = {"ok": 0, "error": 1, "pesan_error": f"{type(e).__name__}: {e}"[:300]}
            return {**hasil, "statistik": {nama: catatan}}
        return jalan
    return pembungkus


# =====================================================================
# Pengurai data berbasis aturan (dipakai saat LLM tidak tersedia / sebagai pelengkap)
# =====================================================================
def urai_dengan_aturan(teks: str) -> dict:
    t = teks.lower().replace(",", ".")
    d = {}
    if m := re.search(r"(?:gula(?:\s*darah)?|glukosa|gdp|gds|gd)\D{0,25}?(\d{1,3}(?:\.\d+)?)", t):
        d["glukosa"] = _angka(m.group(1))
    if m := re.search(r"(?:usia|umur)\D{0,10}?(\d{1,3})", t) or re.search(r"(\d{1,3})\s*(?:tahun|thn|th)\b", t):
        d["usia"] = _angka(m.group(1))
    if m := re.search(r"(?:bmi|imt)\D{0,10}?(\d{2}(?:\.\d+)?)", t):
        d["bmi"] = _angka(m.group(1))
    else:
        berat = re.search(r"(?:berat(?:\s*badan)?|bb)\D{0,10}?(\d{2,3}(?:\.\d+)?)", t) or re.search(r"(\d{2,3}(?:\.\d+)?)\s*kg", t)
        tinggi = re.search(r"(?:tinggi(?:\s*badan)?|tb)\D{0,10}?(\d{3}|\d\.\d{1,2})", t) or re.search(r"(\d{3})\s*cm", t)
        if berat and tinggi:
            b, tg = _angka(berat.group(1)), _angka(tinggi.group(1))
            tg = tg / 100 if tg > 3 else tg
            if b and tg:
                d["bmi"] = round(b / (tg * tg), 1)
    if m := re.search(r"(?:tensi|tekanan\s*darah|td)\D{0,10}?(\d{2,3})\s*/\s*(\d{2,3})", t) or re.search(r"\b(\d{2,3})\s*/\s*(\d{2,3})\b", t):
        d["tekanan_darah"] = _angka(m.group(2))
    elif m := re.search(r"(?:diastol\w*|tensi|tekanan\s*darah|td)\D{0,10}?(\d{1,3})\b(?!\s*/)", t):
        nilai = _angka(m.group(1))
        if nilai is not None and nilai <= 130:
            d["tekanan_darah"] = nilai
    if re.search(r"(belum|tidak)\s+pernah\s+(hamil|melahirkan)|laki|pria|cowok", t):
        d["kehamilan"] = 0
    elif m := re.search(r"(?:hamil|kehamilan|melahirkan|anak)\D{0,15}?(\d{1,2})\b", t) or re.search(r"(\d{1,2})\s*(?:kali|x)\s*(?:hamil|melahirkan)", t):
        d["kehamilan"] = _angka(m.group(1))
    if m := re.search(r"insulin\D{0,10}?(\d{1,3})", t):
        d["insulin"] = _angka(m.group(1))
    if re.search(r"(tidak|tak|belum)\s+ada\s+(riwayat|keluarga)", t):
        d["riwayat_keluarga"] = 0.25
    elif re.search(r"(ayah|ibu|orang\s*tua|kakak|adik|saudara|keluarga|nenek|kakek)[^.]{0,30}diabetes|riwayat\s+(keluarga\s+)?diabetes", t):
        d["riwayat_keluarga"] = 0.8
    return {k: v for k, v in d.items() if v is not None}


def urai_dengan_llm(teks: str) -> dict:
    sistem = (
        "Kamu mengekstrak data kesehatan dari kalimat pengguna. Balas HANYA dengan satu objek JSON "
        "dengan kunci (isi null bila tidak disebut): glukosa, usia, bmi, berat_kg, tinggi_cm, "
        "tekanan_darah_diastolik, kehamilan, insulin, riwayat_keluarga_diabetes (true/false/null). "
        "Untuk tensi 120/80, diastolik adalah 80. Laki-laki atau belum pernah hamil: kehamilan 0."
    )
    jawab = tanya_llm(sistem, teks, suhu=0.0, maks_token=800)
    if not jawab or "{" not in jawab:
        return {}
    try:
        j = json.loads(jawab[jawab.index("{"): jawab.rindex("}") + 1])
    except (ValueError, json.JSONDecodeError):
        return {}
    d = {k: _angka(j.get(k)) for k in ("glukosa", "usia", "bmi", "kehamilan", "insulin")}
    d["tekanan_darah"] = _angka(j.get("tekanan_darah_diastolik"))
    if d["bmi"] is None and _angka(j.get("berat_kg")) and _angka(j.get("tinggi_cm")):
        tg = _angka(j["tinggi_cm"]) / 100
        d["bmi"] = round(_angka(j["berat_kg"]) / (tg * tg), 1)
    rk = j.get("riwayat_keluarga_diabetes")
    if rk is True:
        d["riwayat_keluarga"] = 0.8
    elif rk is False:
        d["riwayat_keluarga"] = 0.25
    return {k: v for k, v in d.items() if v is not None}


# =====================================================================
# AGEN 7 - PENERIMA PESAN (menentukan maksud pesan)
# =====================================================================
@catat("penerima_node")
def penerima_node(keadaan: StatusChat):
    teks = _pesan_terakhir(keadaan)
    t = teks.lower().strip()
    if t in ("reset", "mulai ulang", "ulang", "hapus data"):
        return {"maksud": "reset"}
    if t in KATA_MULAI_SIMULASI:
        return {"maksud": "simulasi"}
    data_baru = urai_dengan_aturan(teks)
    sedang_menunggu = bool(keadaan.get("data_kurang"))
    bertanya = any(t.startswith(k) or f" {k} " in f" {t} " for k in KATA_TANYA)
    if len(data_baru) >= 2 or (sedang_menunggu and data_baru):
        return {"maksud": "skrining"}
    if any(k in t for k in KATA_SKRINING) and not bertanya:
        return {"maksud": "skrining"}
    if len(t.split()) <= 4 and any(t.startswith(s) or t == s for s in KATA_SAPAAN):
        return {"maksud": "lainnya"}
    return {"maksud": "tanya"}


# =====================================================================
# SIMULASI - PEMASOK PASIEN DARI DATASET
# =====================================================================
_baris_dataset: list[dict] = []


def _muat_dataset() -> list[dict]:
    if not _baris_dataset:
        with DATASET.open(encoding="utf-8-sig", newline="") as berkas:
            _baris_dataset.extend(csv.DictReader(berkas))
    return _baris_dataset


def bentuk_kalimat_pasien(baris: dict) -> str:
    """Mengubah satu baris dataset menjadi kalimat seperti yang diketik pengguna."""
    def angka(kunci):
        try:
            return float(baris.get(kunci) or 0)
        except ValueError:
            return 0.0
    hamil = int(angka("preg"))
    kalimat_hamil = "belum pernah hamil" if hamil == 0 else f"pernah hamil {hamil} kali"
    return (
        f"usia {int(angka('age'))} tahun, gula darah {angka('plas'):g}, bmi {angka('mass'):g}, "
        f"tekanan darah {angka('pres'):g}, {kalimat_hamil}, insulin {angka('insu'):g}"
    )


def ringkasan_simulasi(keadaan: StatusChat) -> str:
    statistik = keadaan.get("statistik") or {}
    baris = [f"Simulasi selesai. Jumlah pesan yang diproses: {keadaan.get('putaran', 0)}."]
    for nama, info in statistik.items():
        akhir = f" (error terakhir: {info['pesan_error']})" if info["error"] else ""
        baris.append(f"- {nama}: OK {info['ok']}, ERROR {info['error']}{akhir}")
    return "\n".join(baris)


def penyedia_pasien_node(keadaan: StatusChat):
    """Mengirim data pasien dan pertanyaan acak secara bergantian."""
    tanpa_batas = bool(keadaan.get("simulasi_tanpa_batas"))
    batas = keadaan.get("batas_putaran", 100)
    putaran = keadaan.get("putaran", 0)
    if not tanpa_batas and batas and putaran >= batas:
        return {
            "simulasi_aktif": False,
            "selesai_simulasi": True,
            **_balas(ringkasan_simulasi(keadaan)),
        }
    hasil = {
        "simulasi_aktif": True,
        "selesai_simulasi": False,
        "simulasi_tanpa_batas": tanpa_batas,
        "putaran": putaran + 1,
        "data_pasien": {},
        "data_kurang": [],
    }
    if putaran % 2 == 0:  # giliran data pasien
        baris = _muat_dataset()
        indeks = keadaan.get("indeks_pasien", 0)
        teks = bentuk_kalimat_pasien(baris[indeks % len(baris)])
        hasil["indeks_pasien"] = indeks + 1
        hasil["hasil_skrining"] = {}
    else:  # giliran pertanyaan acak
        teks = random.choice(PERTANYAAN_ACAK)
    hasil["messages"] = [HumanMessage(content=teks)]
    return hasil


# =====================================================================
# AGEN 8 - PENGURAI DATA (kalimat bebas -> data_pasien)
# =====================================================================
@catat("pengurai_node")
def pengurai_node(keadaan: StatusChat):
    teks = _pesan_terakhir(keadaan)
    data = dict(keadaan.get("data_pasien") or {})
    baru = urai_dengan_aturan(teks)
    data.update(baru)
    sedang_simulasi = bool(keadaan.get("simulasi_aktif") or keadaan.get("simulasi_tanpa_batas"))
    if any(data.get(k) is None for k in DATA_WAJIB) and llm_aktif() and not sedang_simulasi:
        for k, v in urai_dengan_llm(teks).items():
            if k not in baru:
                data[k] = v
    kurang = [k for k in DATA_WAJIB if data.get(k) is None]
    return {"data_pasien": data, "data_kurang": kurang}


@catat("minta_data_node")
def minta_data_node(keadaan: StatusChat):
    data, kurang = keadaan.get("data_pasien") or {}, keadaan.get("data_kurang") or []
    tercatat = ", ".join(
        f"{k.replace('_', ' ')} {v:g}" for k, v in data.items() if isinstance(v, (int, float))
    ) or "belum ada"
    daftar = "\n".join(f"- {DATA_WAJIB[k]}" for k in kurang)
    teks = (
        f"Baik, saya bantu cek risiko diabetes Anda. Data yang sudah tercatat: {tercatat}.\n\n"
        f"Mohon lengkapi data berikut:\n{daftar}\n\n"
        'Contoh: "usia 45 tahun, gula darah 150, berat 70 kg tinggi 160 cm, tensi 120/80, pernah hamil 2 kali".'
    )
    return _balas(teks)


# =====================================================================
# Persiapan data untuk Graph pasien (Agen 1-6, dipasang sebagai subgraph)
# =====================================================================
@catat("siapkan_data_node")
def siapkan_data_node(keadaan: StatusChat):
    data = dict(keadaan.get("data_pasien") or {})
    mentah = {}
    for nama, kolom in KE_KOLOM_DATASET.items():
        nilai = data.get(nama)
        mentah[kolom] = 0 if nilai is None else nilai
    if data.get("riwayat_keluarga") is None:
        mentah["pedi"] = 0.37  # median dataset bila tidak disebutkan
    return {"data_mentah": mentah, "tingkat_risiko": None, "hasil_skrining": {}, "data_kurang": []}


# =====================================================================
# AGEN 10 - PENYUSUN BALASAN SKRINING (hasil subgraph -> teks ramah)
# =====================================================================
@catat("penjelas_node")
def penjelas_node(keadaan: StatusChat):
    tingkat = keadaan.get("tingkat_risiko")
    prob = keadaan.get("probabilitas")
    templat = [
        f"Hasil skrining GlucoAgent: risiko **{tingkat}**"
        + (f" (probabilitas {prob:.0%})." if prob is not None else ".")
    ]
    if tingkat == "TINJAUAN":
        templat.append("Data belum bisa diproses: " + "; ".join(keadaan.get("catatan_validasi") or []) + ".")
    else:
        templat.append("Alasan: " + (keadaan.get("alasan_risiko") or "-") + ".")
        if keadaan.get("faktor_risiko"):
            templat.append("Faktor risiko yang ditemukan: " + "; ".join(keadaan["faktor_risiko"]) + ".")
    templat.append("Saran:\n" + "\n".join(f"- {r}" for r in keadaan.get("rekomendasi", [])))
    teks = "\n\n".join(templat)
    sedang_simulasi = bool(keadaan.get("simulasi_aktif") or keadaan.get("simulasi_tanpa_batas"))
    if llm_aktif() and os.getenv("GLUCO_BALASAN_LLM", "0") == "1" and not sedang_simulasi:
        halus = tanya_llm(
            "Kamu GlucoAgent, asisten skrining diabetes yang ramah dan sopan. Tulis ulang hasil skrining "
            "berikut dalam bahasa Indonesia yang hangat dan mudah dipahami orang awam, maksimal 120 kata. "
            "JANGAN mengubah angka, tingkat risiko, maupun isi saran, dan jangan menambah diagnosis.",
            teks, suhu=0.3, maks_token=400,
        )
        teks = halus or teks
    hasil = {
        "tingkat_risiko": tingkat,
        "probabilitas": prob,
        "faktor_risiko": keadaan.get("faktor_risiko", []),
        "alasan": keadaan.get("alasan_risiko"),
        "catatan_validasi": keadaan.get("catatan_validasi", []),
        "rekomendasi": keadaan.get("rekomendasi", []),
        "laporan": keadaan.get("laporan", ""),
    }
    return {"balasan_hasil": teks, "hasil_skrining": hasil}


# =====================================================================
# AGEN 9 - EDUKASI PER FAKTOR RISIKO (RAG, berjalan paralel dengan Agen 10)
# =====================================================================
def _kueri_untuk(faktor: str) -> str:
    f = faktor.lower()
    for kunci, kueri in KUERI_FAKTOR.items():
        if kunci in f:
            return kueri
    return faktor


@catat("edukasi_faktor_node")
def edukasi_faktor_node(keadaan: StatusChat):
    faktor_list = keadaan.get("faktor_risiko") or []
    bagian, sudah = [], set()
    sedang_simulasi = bool(keadaan.get("simulasi_aktif") or keadaan.get("simulasi_tanpa_batas"))
    for faktor in faktor_list[:3]:
        hasil = cari(_kueri_untuk(faktor), k=1)
        if not hasil or hasil[0]["teks"] in sudah:
            continue
        potongan = hasil[0]["teks"].strip()
        sudah.add(potongan)
        ringkas = potongan[:400]
        if llm_aktif() and not sedang_simulasi:
            ringkas = tanya_llm(
                "Ringkas referensi berikut dalam bahasa Indonesia yang ramah, maksimal 100 kata. "
                "Gunakan HANYA isi referensi, jangan menambah fakta.",
                f"Faktor risiko: {faktor}\n\nReferensi:\n{potongan}", suhu=0.0, maks_token=300,
            ) or ringkas
        bagian.append(f"Tentang {faktor}:\n{ringkas}")
    return {"balasan_edukasi": "\n\n".join(bagian)}


@catat("gabung_balasan_node")
def gabung_balasan_node(keadaan: StatusChat):
    potongan = [keadaan.get("balasan_hasil") or ""]
    if keadaan.get("balasan_edukasi"):
        potongan.append("Edukasi faktor risiko:\n" + keadaan["balasan_edukasi"])
    teks = "\n\n".join(p for p in potongan if p) + "\n\n" + DISCLAIMER
    return _balas(teks)


# =====================================================================
# AGEN 9 - KONSULTAN RAG (tanya jawab dari dokumen diabetes)
# =====================================================================
@catat("konsultan_node")
def konsultan_node(keadaan: StatusChat):
    semua = _pesan_pengguna(keadaan)
    pertanyaan = semua[-1] if semua else ""
    kueri = pertanyaan
    if len(semua) >= 2 and len(pertanyaan.split()) <= 5:
        kueri = f"{semua[-2]} {pertanyaan}"
    potongan = cari(kueri, k=4)
    if kueri != pertanyaan:
        terbaru = cari(pertanyaan)
        potongan = list({p["teks"]: p for p in terbaru + potongan}.values())[:4]

    konteks = "\n\n".join(p.get("teks", "").strip() for p in potongan if p.get("teks"))
    sedang_simulasi = bool(keadaan.get("simulasi_aktif") or keadaan.get("simulasi_tanpa_batas"))
    jawaban = ""
    if llm_aktif() and not sedang_simulasi:
        jawaban = tanya_llm(
            "Jawab pertanyaan diabetes berikut secara ringkas, jelas, dan akurat berdasarkan referensi.",
            f"Pertanyaan: {pertanyaan}\n\nReferensi:\n{konteks}",
            suhu=0.2,
            maks_token=400,
        )
    if not jawaban:
        ringkasan = konteks[:800] if konteks else "Belum ada referensi dokumen yang cocok."
        jawaban = f"Ringkasan dari basis pengetahuan:\n{ringkasan}"
    return _balas(f"{jawaban}\n\n{DISCLAIMER}")


# =====================================================================
# SAPAAN & RESET SESI
# =====================================================================
@catat("sapa_node")
def sapa_node(keadaan: StatusChat):
    teks = _pesan_terakhir(keadaan).lower().strip()
    if any(k in teks for k in ("terima kasih", "makasih", "thanks")):
        balasan = "Sama-sama! Kalau ada pertanyaan soal diabetes atau mau cek risiko lagi, silakan beri tahu ya."
    else:
        balasan = (
            "Halo! Saya GlucoAgent, asisten edukasi dan skrining awal risiko diabetes. "
            "Anda bisa bertanya seputar diabetes atau kirim data (usia, gula darah, BMI/TB-BB, tensi, kehamilan) untuk skrining."
        )
    return _balas(balasan)


@catat("reset_node")
def reset_node(keadaan: StatusChat):
    return {
        "data_pasien": {},
        "data_kurang": [],
        "data_mentah": {},
        "hasil_skrining": {},
        "tingkat_risiko": None,
        "probabilitas": None,
        "faktor_risiko": [],
        "alasan_risiko": None,
        "catatan_validasi": [],
        "rekomendasi": [],
        "balasan_hasil": "",
        "balasan_edukasi": "",
        "simulasi_aktif": False,
        "simulasi_tanpa_batas": False,
        "selesai_simulasi": False,
        "putaran": 0,
        "indeks_pasien": 0,
        **_balas("Riwayat skrining dan data sesi sudah direset. Silakan mulai lagi kapan saja."),
    }