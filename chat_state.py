"""State untuk Graph chatbot GlucoAgent."""
from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages


class StatusChat(TypedDict, total=False):
    messages: Annotated[list, add_messages]  # riwayat percakapan (pesan pengguna & chatbot)
    maksud: str                 # hasil Agen 7: "skrining" / "tanya" / "lainnya" / "reset"
    data_pasien: dict           # data kesehatan yang terkumpul dari percakapan (Agen 8)
    data_kurang: list[str]      # data wajib yang belum disebutkan pengguna
    hasil_skrining: dict        # ringkasan hasil Graph pasien (Agen 1-6)
    sumber: list[str]           # judul dokumen yang dipakai Agen 9 (RAG)
    status_solusi: str
    saran_lanjutan: list[str]
    nomor_tiket: str
