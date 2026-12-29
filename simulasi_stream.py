import json
import time
import uuid

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel

try:
    from langgraph.checkpoint.memory import InMemorySaver as Memori
except ImportError:
    from langgraph.checkpoint.memory import MemorySaver as Memori

from chat_graph import buat_graf_chat

JEDA_PERTANYAAN = 2   # detik, setelah pertanyaan muncul
JEDA_JAWABAN = 4      # detik, setelah jawaban muncul

router = APIRouter()
_graf = buat_graf_chat(checkpointer=Memori())


class SimulasiStream(BaseModel):
    jumlah: int = 100
    tanpa_batas: bool = False


@router.post("/api/simulasi-stream")
def simulasi_stream(body: SimulasiStream):
    jumlah = max(1, min(body.jumlah, 1000))
    tanpa_batas = bool(body.tanpa_batas)
    konfigurasi = {"configurable": {"thread_id": str(uuid.uuid4())}, "recursion_limit": 5000}
    masukan = {
        "messages": [{"role": "user", "content": "mulai simulasi"}],
        "batas_putaran": jumlah,
        "simulasi_aktif": True,
        "simulasi_tanpa_batas": tanpa_batas,
    }

    def hasilkan():
        try:
            for bagian in _graf.stream(masukan, konfigurasi, stream_mode="updates"):
                for isi in bagian.values():
                    if not isi:
                        continue
                    for pesan in isi.get("messages") or []:
                        if isinstance(pesan, HumanMessage):
                            tipe, jeda = "pasien", JEDA_PERTANYAAN
                        elif isinstance(pesan, AIMessage):
                            tipe, jeda = "bot", JEDA_JAWABAN
                        else:
                            continue
                        yield json.dumps({"tipe": tipe, "teks": str(pesan.content)}, ensure_ascii=False) + "\n"
                        time.sleep(jeda)
        except (GeneratorExit, KeyboardInterrupt):
            return

    return StreamingResponse(hasilkan(), media_type="application/x-ndjson")