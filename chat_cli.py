"""Mengobrol dengan chatbot GlucoAgent langsung di terminal.

Jalankan: python chat_cli.py   (ketik 'keluar' untuk berhenti)
"""
try:
    from langgraph.checkpoint.memory import InMemorySaver as Memori
except ImportError:
    from langgraph.checkpoint.memory import MemorySaver as Memori

from chat_graph import buat_graf_chat
from chat_nodes import _teks
from llm import llm_aktif

graf = buat_graf_chat(checkpointer=Memori())
config = {"configurable": {"thread_id": "terminal"}}

print("GlucoAgent Chatbot  |  LLM:", "aktif" if llm_aktif() else "tidak aktif (mode cadangan)")
print("Ketik 'keluar' untuk berhenti, 'reset' untuk menghapus data.\n")
while True:
    pesan = input("Anda      : ").strip()
    if pesan.lower() in ("keluar", "exit", "quit"):
        break
    if not pesan:
        continue
    hasil = graf.invoke({"messages": [{"role": "user", "content": pesan}]}, config=config)
    print("GlucoAgent:", _teks(hasil["messages"][-1]), "\n")
