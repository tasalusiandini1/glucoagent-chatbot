"""Pemanggilan LLM (Large Language Model) untuk chatbot GlucoAgent.

Mendukung Groq maupun layanan lain yang formatnya kompatibel dengan OpenAI.
Pengaturan dibaca dari file .env:
    GROQ_API_KEY   = kunci API
    GROQ_BASE_URL  = (opsional) alamat layanan; kosong = Groq
    GROQ_MODEL     = nama model
Jika API belum diisi atau gagal dihubungi, fungsi mengembalikan None dan
chatbot memakai mode cadangan (tanpa LLM).
"""
import json
import os
import urllib.error
import urllib.request

from langchain_core.runnables import RunnableLambda

try:
    from dotenv import load_dotenv
    load_dotenv(override=True)
except ImportError:
    pass

GROQ_DEFAULT_URL = "https://api.groq.com/openai/v1"


def llm_aktif() -> bool:
    kunci = os.getenv("GROQ_API_KEY", "").strip()
    return bool(kunci) and not kunci.startswith("MASUKKAN")


def _baca_respons(raw_text: str) -> str:
    """Membaca balasan dalam format JSON biasa, JSON bersambung, atau streaming (SSE)."""
    text = raw_text.strip()
    objek = []
    if text.startswith("data:") or "\ndata:" in text:
        for baris in text.splitlines():
            baris = baris.strip()
            if baris.startswith("data:"):
                isi = baris[5:].strip()
                if isi and isi != "[DONE]":
                    try:
                        objek.append(json.loads(isi))
                    except json.JSONDecodeError:
                        pass
    else:
        dekoder, i = json.JSONDecoder(), 0
        while i < len(text):
            while i < len(text) and text[i].isspace():
                i += 1
            if i >= len(text):
                break
            try:
                obj, i = dekoder.raw_decode(text, i)
            except json.JSONDecodeError:
                break
            if isinstance(obj, dict):
                objek.append(obj)
    pesan, potongan = "", []
    for obj in objek:
        if obj.get("error"):
            raise RuntimeError(f"API error: {obj['error']}")
        for ch in obj.get("choices") or []:
            if (ch.get("message") or {}).get("content"):
                pesan = ch["message"]["content"]
            if (ch.get("delta") or {}).get("content"):
                potongan.append(ch["delta"]["content"])
    return (pesan or "".join(potongan)).strip()


def _panggil(masukan: dict) -> str | None:
    """masukan = {"sistem": str, "pengguna": str, "suhu": float, "maks_token": int}"""
    if not llm_aktif():
        return None
    base = (os.getenv("GROQ_BASE_URL", "").strip() or GROQ_DEFAULT_URL).rstrip("/")
    model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip()
    body = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": masukan["sistem"]},
            {"role": "user", "content": masukan["pengguna"]},
        ],
        "temperature": masukan.get("suhu", 0.2),
        "max_tokens": masukan.get("maks_token", 1500),
        "stream": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        base + "/chat/completions", data=body, method="POST",
        headers={"Authorization": "Bearer " + os.getenv("GROQ_API_KEY", "").strip(),
                 "Content-Type": "application/json", "User-Agent": "glucoagent/1.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            teks = _baca_respons(resp.read().decode("utf-8", errors="ignore"))
    except (urllib.error.URLError, RuntimeError, TimeoutError, OSError) as err:
        print(f"[LLM] gagal, memakai mode cadangan: {err}")
        return None
    # buang bagian <think>...</think> dari model penalaran
    while "<think>" in teks and "</think>" in teks:
        a, b = teks.index("<think>"), teks.index("</think>") + len("</think>")
        teks = (teks[:a] + teks[b:]).strip()
    if teks and teks.rstrip().endswith(("-", ":", ",")):
        print("[LLM] peringatan: jawaban tampak terpotong; naikkan maks_token atau ganti model")
    return teks or None


# LLM dibungkus sebagai LangChain Runnable agar bisa dipakai di dalam Node LangGraph
llm = RunnableLambda(_panggil)


def tanya_llm(sistem: str, pengguna: str, suhu: float = 0.2, maks_token: int = 1500) -> str | None:
    return llm.invoke({"sistem": sistem, "pengguna": pengguna, "suhu": suhu, "maks_token": maks_token})
