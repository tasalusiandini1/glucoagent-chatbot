from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages

from state import StatusPasien


def gabung_statistik(lama, baru):
    """Menjumlahkan hitungan OK/ERROR per agent dari setiap langkah."""
    hasil = dict(lama or {})
    for nama, info in (baru or {}).items():
        sebelum = hasil.get(nama, {"ok": 0, "error": 0, "pesan_error": ""})
        hasil[nama] = {
            "ok": sebelum["ok"] + info.get("ok", 0),
            "error": sebelum["error"] + info.get("error", 0),
            "pesan_error": info.get("pesan_error") or sebelum["pesan_error"],
        }
    return hasil


class StatusChat(StatusPasien, total=False):
    messages: Annotated[list, add_messages]

    maksud: str
    data_pasien: dict
    data_kurang: list
    hasil_skrining: dict
    sumber: list
    balasan: str
    balasan_hasil: str
    balasan_edukasi: str
    status_solusi: str
    saran_lanjutan: list
    nomor_tiket: str

    simulasi_aktif: bool
    selesai_simulasi: bool
    indeks_pasien: int
    putaran: int
    batas_putaran: int

    statistik: Annotated[dict, gabung_statistik]