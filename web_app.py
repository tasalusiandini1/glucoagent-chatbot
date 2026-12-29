"""Tampilan web chatbot GlucoAgent (FastAPI).

Jalankan:  uvicorn web_app:app --reload
Buka    :  http://127.0.0.1:8000
"""
import uuid
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

try:
    from langgraph.checkpoint.memory import InMemorySaver as Memori
except ImportError:
    from langgraph.checkpoint.memory import MemorySaver as Memori

from chat_graph import buat_graf_chat
from chat_nodes import _teks
from llm import llm_aktif

BATAS_LANGKAH = 5000  # batas langkah LangGraph per permintaan (simulasi bisa ratusan langkah)

app = FastAPI(title="GlucoAgent Chatbot")
graf_web = buat_graf_chat(checkpointer=Memori())   # memori percakapan per sesi
HALAMAN = Path(__file__).parent / "static" / "index.html"


class Pesan(BaseModel):
    pesan: str
    sesi_id: str | None = None


class Simulasi(BaseModel):
    jumlah: int = 100
    tanpa_batas: bool = False


@app.get("/")
def beranda():
    return FileResponse(HALAMAN)


@app.get("/api/status")
def status():
    return {"ok": True, "llm_aktif": llm_aktif()}


@app.post("/api/chat")
def chat(data: Pesan):
    sesi = data.sesi_id or str(uuid.uuid4())
    teks_user = data.pesan.strip()[:2000]
    keluaran = graf_web.invoke(
        {
            "messages": [{"role": "user", "content": teks_user}],
            "pesan": teks_user,
            "simulasi_aktif": False,
            "simulasi_tanpa_batas": False,
            "selesai_simulasi": False,
        },
        config={"configurable": {"thread_id": sesi}, "recursion_limit": BATAS_LANGKAH},
    )
    hasil = keluaran.get("hasil_skrining") or {}
    balasan_akhir = keluaran.get("balasan") or _teks(keluaran["messages"][-1])
    return {
        "sesi_id": sesi,
        "balasan": balasan_akhir,
        "maksud": keluaran.get("maksud"),
        "tingkat_risiko": hasil.get("tingkat_risiko") if keluaran.get("maksud") == "skrining" else None,
        "saran_lanjutan": keluaran.get("saran_lanjutan", []),
        "status_solusi": keluaran.get("status_solusi", "lanjut"),
    }


@app.post("/api/simulasi")
def simulasi(data: Simulasi):
    jumlah = max(1, min(data.jumlah, 1000))
    tanpa_batas = bool(data.tanpa_batas)
    keluaran = graf_web.invoke(
        {
            "messages": [{"role": "user", "content": "mulai simulasi"}],
            "batas_putaran": jumlah,
            "simulasi_aktif": True,
            "simulasi_tanpa_batas": tanpa_batas,
            "selesai_simulasi": False,
        },
        config={"configurable": {"thread_id": str(uuid.uuid4())}, "recursion_limit": BATAS_LANGKAH},
    )
    return {
        "ringkasan": keluaran.get("balasan") or "Simulasi selesai tanpa ringkasan.",
        "statistik": keluaran.get("statistik", {}),
    }


# Endpoint simulasi streaming (pertanyaan pasien dan jawaban muncul satu per satu)
from simulasi_stream import router as simulasi_router  # noqa: E402
app.include_router(simulasi_router)