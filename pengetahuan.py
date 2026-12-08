"""Basis pengetahuan diabetes untuk RAG (dipakai Agen 9 - Konsultan RAG).

Dokumen di folder dokumen/ (.md, .txt, atau .pdf) dipotong per paragraf,
lalu dicari dengan TF-IDF + cosine similarity (scikit-learn).
"""
import re
from functools import lru_cache
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

FOLDER_DOKUMEN = Path(__file__).parent / "dokumen"
BATAS_SKOR = 0.12      # potongan dengan skor di bawah ini dianggap tidak relevan
JUMLAH_POTONGAN = 3    # Top-K potongan yang diberikan ke LLM


def _baca_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError:
            print(f"[RAG] pypdf belum terpasang, {path.name} dilewati")
            return ""
        return "\n\n".join((hal.extract_text() or "") for hal in PdfReader(str(path)).pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def _potong(teks: str, judul_dokumen: str, maks_karakter: int = 1400) -> list[dict]:
    """Memotong dokumen per sub-bagian (paragraf-paragraf di bawah satu judul ##)."""
    potongan, subjudul, isi_bagian = [], "", []

    def simpan():
        teks_bagian = " ".join(isi_bagian).strip()
        while teks_bagian:
            if len(teks_bagian) <= maks_karakter:
                bagian, teks_bagian = teks_bagian, ""
            else:
                batas = teks_bagian.rfind(". ", 0, maks_karakter) + 1 or maks_karakter
                bagian, teks_bagian = teks_bagian[:batas].strip(), teks_bagian[batas:].strip()
            if len(bagian) >= 40:
                potongan.append({"judul": judul_dokumen, "bagian": subjudul, "teks": bagian,
                                 "untuk_cari": f"{judul_dokumen} {subjudul} {bagian}"})
        isi_bagian.clear()

    for blok in re.split(r"\n\s*\n", teks):
        blok = blok.strip()
        if not blok or blok.lower().startswith("sumber ringkasan"):
            continue
        if blok.startswith("# "):
            simpan(); judul_dokumen = blok[2:].strip(); subjudul = "Pengantar"
            continue
        if blok.startswith("## "):
            simpan(); subjudul = blok[3:].strip()
            continue
        isi_bagian.append(re.sub(r"\s+", " ", blok))
    simpan()
    return potongan


KATA_UMUM = set("""apa itu yang dan atau di ke dari untuk dengan pada adalah ini itu saja saya kamu anda
bapak ibu berapa bagaimana kenapa mengapa apakah bisa boleh harus tolong jelaskan dong ya tidak
akan sudah belum juga lebih agar supaya karena jika kalau maka seperti oleh dalam sih kah nya""".split())


def _bersihkan(teks: str) -> str:
    kata = re.findall(r"[a-z0-9]+", teks.lower())
    return " ".join(k for k in kata if k not in KATA_UMUM)


@lru_cache(maxsize=1)
def _indeks():
    semua = []
    for path in sorted(FOLDER_DOKUMEN.glob("*")):
        if path.suffix.lower() in {".md", ".txt", ".pdf"}:
            semua += _potong(_baca_file(path), path.stem.replace("_", " "))
    if not semua:
        return [], None, None
    # char n-gram membuat kata berimbuhan tetap cocok (makan ~ makanan, batas ~ dibatasi)
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    matriks = vectorizer.fit_transform([_bersihkan(p["untuk_cari"]) for p in semua])
    return semua, vectorizer, matriks


def cari(pertanyaan: str, k: int = JUMLAH_POTONGAN) -> list[dict]:
    """Mengembalikan potongan dokumen paling relevan beserta skornya."""
    potongan, vectorizer, matriks = _indeks()
    if not potongan:
        return []
    bersih = _bersihkan(pertanyaan)
    if not bersih:
        return []
    skor = cosine_similarity(vectorizer.transform([bersih]), matriks)[0]
    urut = skor.argsort()[::-1][:k]
    return [{**potongan[i], "skor": round(float(skor[i]), 3)} for i in urut if skor[i] >= BATAS_SKOR]
