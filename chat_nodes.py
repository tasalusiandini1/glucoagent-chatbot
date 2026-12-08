"""Agen-agen chatbot GlucoAgent (Agen 7 sampai Agen 10)."""
import json
import os
import re

from langchain_core.messages import AIMessage

from chat_state import StatusChat
from graph import graf as graf_pasien
from llm import llm_aktif, tanya_llm
from pengetahuan import cari

DATA_WAJIB = {
    "glukosa": "kadar gula darah (mg/dL, sebaiknya hasil tes 2 jam setelah minum larutan gula)",
    "usia": "usia (tahun)",
    "bmi": "BMI, atau berat badan (kg) dan tinggi badan (cm)",
    "tekanan_darah": "tekanan darah (contoh: 120/80)",
    "kehamilan": "jumlah kehamilan (isi 0 jika belum pernah hamil atau laki-laki)",
}
KE_KOLOM_DATASET = {"kehamilan": "preg", "glukosa": "plas", "tekanan_darah": "pres", "ketebalan_kulit": "skin",
                    "insulin": "insu", "bmi": "mass", "riwayat_keluarga": "pedi", "usia": "age"}
DISCLAIMER = ("Catatan: ini adalah skrining awal untuk edukasi, bukan diagnosis medis. "
              "Silakan konsultasikan hasilnya dengan dokter atau puskesmas terdekat.")


def _teks(pesan) -> str:
    isi = pesan.get("content") if isinstance(pesan, dict) else getattr(pesan, "content", "")
    if isinstance(isi, list):  # format dari LangSmith Studio: [{"type":"text","text":"..."}]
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
        if nilai is not None and nilai <= 130:   # satu angka saja dianggap diastolik (angka bawah)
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
    sistem = ("Kamu mengekstrak data kesehatan dari kalimat pengguna. Balas HANYA dengan satu objek JSON "
              "dengan kunci (isi null bila tidak disebut): glukosa, usia, bmi, berat_kg, tinggi_cm, "
              "tekanan_darah_diastolik, kehamilan, insulin, riwayat_keluarga_diabetes (true/false/null). "
              "Untuk tensi 120/80, diastolik adalah 80. Laki-laki atau belum pernah hamil: kehamilan 0.")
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
KATA_SKRINING = ("cek risiko", "cek resiko", "skrining", "screening", "periksa risiko", "hitung risiko",
                 "risiko saya", "resiko saya", "apakah saya diabetes", "apakah saya terkena")
KATA_TANYA = ("kenapa", "mengapa", "apa arti", "apa maksud", "bagaimana", "jelaskan", "maksudnya")
KATA_HASIL = ("risiko saya", "resiko saya", "hasil saya", "hasil skrining", "hasilnya", "kenapa", "mengapa")
KATA_SAPAAN = ("halo", "hai", "hallo", "hi", "pagi", "siang", "sore", "malam", "terima kasih",
               "makasih", "thanks", "assalamualaikum", "permisi")


def penerima_node(keadaan: StatusChat):
    teks = _pesan_terakhir(keadaan)
    t = teks.lower().strip()
    if t in ("reset", "mulai ulang", "ulang", "hapus data"):
        return {"maksud": "reset"}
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
# AGEN 8 - PENGURAI DATA (kalimat bebas -> data_mentah)
# =====================================================================
def pengurai_node(keadaan: StatusChat):
    teks = _pesan_terakhir(keadaan)
    data = dict(keadaan.get("data_pasien") or {})
    baru = urai_dengan_aturan(teks)
    data.update(baru)
    if any(data.get(k) is None for k in DATA_WAJIB):
        # LLM hanya dipanggil jika aturan belum menemukan semua data wajib (lebih cepat)
        for k, v in urai_dengan_llm(teks).items():
            if k not in baru:
                data[k] = v
    kurang = [k for k in DATA_WAJIB if data.get(k) is None]
    return {"data_pasien": data, "data_kurang": kurang}


def minta_data_node(keadaan: StatusChat):
    data, kurang = keadaan.get("data_pasien") or {}, keadaan.get("data_kurang") or []
    tercatat = ", ".join(f"{k.replace('_', ' ')} {v:g}" for k, v in data.items()) or "belum ada"
    daftar = "\n".join(f"- {DATA_WAJIB[k]}" for k in kurang)
    teks = (f"Baik, saya bantu cek risiko diabetes Anda. Data yang sudah tercatat: {tercatat}.\n\n"
            f"Mohon lengkapi data berikut:\n{daftar}\n\n"
            "Contoh: \"usia 45 tahun, gula darah 150, berat 70 kg tinggi 160 cm, tensi 120/80, pernah hamil 2 kali\".")
    return {"messages": [AIMessage(content=teks)]}


# =====================================================================
# Menjalankan Graph pasien (Agen 1 - 6) sebagai bagian dari chatbot
# =====================================================================
def skrining_node(keadaan: StatusChat):
    data = keadaan["data_pasien"]
    mentah = {kolom: data.get(nama, 0) for nama, kolom in KE_KOLOM_DATASET.items()}
    if data.get("riwayat_keluarga") is None:
        mentah["pedi"] = 0.37               # median dataset bila tidak disebutkan
    keluaran = graf_pasien.invoke({"data_mentah": mentah})
    return {"hasil_skrining": {
        "tingkat_risiko": keluaran.get("tingkat_risiko"),
        "probabilitas": keluaran.get("probabilitas"),
        "faktor_risiko": keluaran.get("faktor_risiko", []),
        "alasan": keluaran.get("alasan_risiko"),
        "catatan_validasi": keluaran.get("catatan_validasi", []),
        "rekomendasi": keluaran.get("rekomendasi", []),
        "laporan": keluaran.get("laporan", ""),
    }, "data_kurang": []}


# =====================================================================
# AGEN 10 - PENYUSUN BALASAN (hasil skrining -> balasan ramah)
# =====================================================================
def penjelas_node(keadaan: StatusChat):
    h = keadaan["hasil_skrining"]
    prob = h.get("probabilitas")
    templat = [f"Hasil skrining GlucoAgent: risiko **{h['tingkat_risiko']}**"
               + (f" (probabilitas {prob:.0%})." if prob is not None else ".")]
    if h["tingkat_risiko"] == "TINJAUAN":
        templat.append("Data belum bisa diproses: " + "; ".join(h.get("catatan_validasi") or []) + ".")
    else:
        templat.append("Alasan: " + (h.get("alasan") or "-") + ".")
        if h.get("faktor_risiko"):
            templat.append("Faktor risiko yang ditemukan: " + "; ".join(h["faktor_risiko"]) + ".")
    templat.append("Saran:\n" + "\n".join(f"- {r}" for r in h.get("rekomendasi", [])))
    teks = "\n\n".join(templat)
    if llm_aktif() and os.getenv("GLUCO_BALASAN_LLM", "0") == "1":
        halus = tanya_llm(
            "Kamu GlucoAgent, asisten skrining diabetes yang ramah dan sopan. Tulis ulang hasil skrining "
            "berikut dalam bahasa Indonesia yang hangat dan mudah dipahami orang awam, maksimal 120 kata. "
            "JANGAN mengubah angka, tingkat risiko, maupun isi saran, dan jangan menambah diagnosis.",
            teks, suhu=0.3, maks_token=400)
        teks = halus or teks
    teks += "\n\n" + DISCLAIMER
    return {"messages": [AIMessage(content=teks)]}


# =====================================================================
# AGEN 9 - KONSULTAN RAG (tanya jawab dari dokumen diabetes)
# =====================================================================
def konsultan_node(keadaan: StatusChat):
    semua = _pesan_pengguna(keadaan)
    pertanyaan = semua[-1] if semua else ""
    kueri = pertanyaan
    # pertanyaan lanjutan yang pendek ("kalau tipe 1?") digabung dengan pertanyaan sebelumnya
    if len(semua) >= 2 and len(pertanyaan.split()) <= 5:
        kueri = f"{semua[-2]} {pertanyaan}"
    potongan = cari(kueri, k=4)
    if kueri != pertanyaan:
        # utamakan potongan yang cocok dengan pertanyaan terbaru, lalu konteks sebelumnya
        terbaru = cari(pertanyaan)
        potongan = list({p["teks"]: p for p in terbaru + potongan}.values())[:4]
    hasil = keadaan.get("hasil_skrining") or {}
    soal_hasil = bool(hasil.get("tingkat_risiko")) and any(k in pertanyaan.lower() for k in KATA_HASIL)
    if not potongan and not soal_hasil:
        return {"sumber": [], "messages": [AIMessage(content=(
            "Mohon maaf, informasi tersebut belum tersedia di basis pengetahuan GlucoAgent. "
            "Saya dapat membantu menjawab pertanyaan seputar diabetes (gejala, pemeriksaan gula darah, "
            "faktor risiko, pencegahan) atau mengecek risiko diabetes Anda."))]}
    sumber = list(dict.fromkeys(p["judul"] for p in potongan))
    konteks = "\n\n".join(f"[{p['judul']} - {p['bagian']}]\n{p['teks']}" for p in potongan)
    if soal_hasil:
        konteks += ("\n\n[Hasil skrining pengguna sebelumnya]\n" + hasil.get("laporan", ""))
    jawab = tanya_llm(
        "Kamu GlucoAgent, asisten edukasi diabetes yang ramah dan sopan. Aturan menjawab: "
        "1) Gunakan HANYA informasi pada referensi, jangan menambah fakta lain. "
        "2) Jawab LENGKAP: jika referensi berisi daftar (misalnya CERDIK, PATUH, gejala, kriteria angka), "
        "sebutkan SEMUA butirnya sampai selesai. "
        "3) Jangan menulis bahwa suatu informasi tidak tersedia jika informasi itu ada di referensi. "
        "Hanya jika referensi benar-benar tidak memuat jawabannya, sampaikan dengan sopan bahwa informasinya belum tersedia. "
        "4) Gunakan bahasa Indonesia yang jelas, maksimal 200 kata, boleh memakai daftar bertanda '-'. "
        "5) Jangan menyebut kata 'referensi' atau 'dokumen' di dalam jawaban.",
        (f"Pertanyaan sebelumnya: {semua[-2]}\n" if len(semua) >= 2 else "")
        + f"Pertanyaan: {pertanyaan}\n\nReferensi:\n{konteks}", suhu=0.0, maks_token=1500)
    if not jawab:  # mode cadangan tanpa LLM
        bagian = []
        if soal_hasil:
            bagian.append(f"Risiko Anda {hasil['tingkat_risiko']} karena {hasil.get('alasan') or '-'}.")
            if hasil.get("faktor_risiko"):
                bagian.append("Faktor yang ditemukan: " + "; ".join(hasil["faktor_risiko"]) + ".")
        elif potongan:
            bagian.append(potongan[0]["teks"])
        else:
            sumber = []
        jawab = "\n\n".join(bagian)
        if soal_hasil:
            sumber = []
    if sumber:
        jawab += "\n\nSumber: " + "; ".join(sumber)
    return {"sumber": sumber, "messages": [AIMessage(content=jawab)]}


def sapa_node(keadaan: StatusChat):
    t = _pesan_terakhir(keadaan).lower()
    if any(k in t for k in ("terima kasih", "makasih", "thanks")):
        teks = "Sama-sama. Semoga sehat selalu! Jika ada pertanyaan lain seputar diabetes, silakan sampaikan."
    else:
        teks = ("Halo, saya GlucoAgent, asisten skrining risiko diabetes. Saya dapat membantu:\n"
                "1. Mengecek risiko diabetes. Sebutkan usia, gula darah, berat dan tinggi badan, tensi, "
                "dan jumlah kehamilan.\n"
                "2. Menjawab pertanyaan seputar diabetes, misalnya \"apa itu HbA1c?\".\n"
                "Ketik \"reset\" untuk menghapus data dan memulai dari awal.")
    return {"messages": [AIMessage(content=teks)]}


def reset_node(keadaan: StatusChat):
    return {"data_pasien": {}, "data_kurang": [], "hasil_skrining": {}, "sumber": [],
            "messages": [AIMessage(content="Data sudah dihapus. Silakan mulai lagi dengan menyebutkan data kesehatan Anda.")]}
