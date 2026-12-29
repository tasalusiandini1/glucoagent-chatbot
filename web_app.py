"""Tampilan web chatbot GlucoAgent (FastAPI).

Jalankan:  uvicorn web_app:app --reload
Buka    :  http://127.0.0.1:8000
"""
import uuid
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

try:
    from langgraph.checkpoint.memory import InMemorySaver as Memori
except ImportError:
    from langgraph.checkpoint.memory import MemorySaver as Memori

from chat_graph import buat_graf_chat
from chat_nodes import _teks
from llm import llm_aktif

app = FastAPI(title="GlucoAgent Chatbot")

STATIC_DIR = Path(__file__).parent / "static"
HALAMAN = STATIC_DIR / "index.html"

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

graf_web = buat_graf_chat(checkpointer=Memori())   # memori percakapan per sesi


class Pesan(BaseModel):
    pesan: str
    sesi_id: str | None = None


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
        },
        config={"configurable": {"thread_id": sesi}},
    )
    hasil = keluaran.get("hasil_skrining") or {}
    balasan_akhir = keluaran.get("balasan") or _teks(keluaran["messages"][-1])
    maksud = keluaran.get("maksud")
    tingkat_risiko = (
        hasil.get("tingkat_risiko")
        if maksud == "skrining" and isinstance(hasil, dict)
        else None
    )
    return {
        "sesi_id": sesi,
        "balasan": balasan_akhir,
        "maksud": maksud,
        "tingkat_risiko": tingkat_risiko,
        "saran_lanjutan": keluaran.get("saran_lanjutan", []),
        "status_solusi": keluaran.get("status_solusi", "lanjut"),
    }