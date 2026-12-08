"""Definisi State yang dibawa dari satu agen ke agen berikutnya."""
from typing import TypedDict


class StatusPasien(TypedDict, total=False):
    # Input
    data_mentah: dict              # data pasien sebelum diproses (kolom asli dataset)

    # Agen 1 - Validator Data
    data_bersih: dict              # data setelah rename kolom, konversi, dan imputasi
    valid: bool                    # apakah data layak diproses model
    catatan_validasi: list[str]    # catatan masalah yang ditemukan pada data

    # Agen 2 - Klasifikator ML
    probabilitas: float            # probabilitas diabetes dari model (0-1)
    prediksi: str                  # "Positif" / "Negatif"

    # Agen 3 - Analis Faktor Risiko
    faktor_risiko: list[str]       # faktor klinis yang melewati ambang batas

    # Agen 4 - Penilai Risiko
    tingkat_risiko: str            # TINGGI / SEDANG / RENDAH / TINJAUAN
    alasan_risiko: str             # penjelasan singkat penentuan tingkat risiko

    # Agen 5 - Pemberi Rekomendasi
    rekomendasi: list[str]         # saran tindak lanjut sesuai tingkat risiko

    # Agen 6 - Pelapor
    laporan: str                   # laporan akhir skrining dalam bentuk teks
