"""Graph chatbot GlucoAgent: lapisan percakapan di atas Graph pasien (Agen 1-6)."""
from langgraph.graph import END, START, StateGraph

from chat_nodes import (konsultan_node, minta_data_node, penerima_node, penjelas_node, pengurai_node,
                        reset_node, sapa_node, skrining_node)
from chat_state import StatusChat


def arah_maksud(keadaan: StatusChat):
    """Percabangan 1: menentukan jalur berdasarkan maksud pesan (Agen 7)."""
    return {"skrining": "pengurai_node", "tanya": "konsultan_node",
            "lainnya": "sapa_node", "reset": "reset_node"}[keadaan.get("maksud", "tanya")]


def cek_kelengkapan(keadaan: StatusChat):
    """Percabangan 2: data lengkap -> skrining; kurang -> tanya balik ke pengguna."""
    return "minta_data_node" if keadaan.get("data_kurang") else "skrining_node"


def buat_graf_chat(checkpointer=None):
    alur = StateGraph(StatusChat)
    alur.add_node("penerima_node", penerima_node)        # Agen 7 - Penerima Pesan
    alur.add_node("pengurai_node", pengurai_node)        # Agen 8 - Pengurai Data
    alur.add_node("minta_data_node", minta_data_node)    # Agen 8 - menanyakan data yang kurang
    alur.add_node("skrining_node", skrining_node)        # Graph pasien (Agen 1-6)
    alur.add_node("penjelas_node", penjelas_node)        # Agen 10 - Penyusun Balasan
    alur.add_node("konsultan_node", konsultan_node)      # Agen 9 - Konsultan RAG
    alur.add_node("sapa_node", sapa_node)
    alur.add_node("reset_node", reset_node)

    alur.add_edge(START, "penerima_node")
    alur.add_conditional_edges("penerima_node", arah_maksud, {
        "pengurai_node": "pengurai_node", "konsultan_node": "konsultan_node",
        "sapa_node": "sapa_node", "reset_node": "reset_node"})
    alur.add_conditional_edges("pengurai_node", cek_kelengkapan, {
        "minta_data_node": "minta_data_node", "skrining_node": "skrining_node"})
    alur.add_edge("skrining_node", "penjelas_node")
    for node in ["penjelas_node", "minta_data_node", "konsultan_node", "sapa_node", "reset_node"]:
        alur.add_edge(node, END)
    return alur.compile(checkpointer=checkpointer)


# Untuk LangSmith Studio (memori percakapan disediakan oleh server langgraph dev)
graf_chat = buat_graf_chat()
