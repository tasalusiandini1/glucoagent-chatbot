"""Graph chatbot GlucoAgent: Graph pasien (Agen 1-6) sebagai subgraph, Agen 7-11,
Eskalasi Admin, dan mode simulasi (pasien dari dataset, berputar sampai batas)."""
import json
import re
import uuid

from langgraph.graph import END, START, StateGraph

from chat_nodes import (
    catat, konsultan_node, edukasi_faktor_node, gabung_balasan_node, minta_data_node,
    penerima_node, penjelas_node, penyedia_pasien_node, pengurai_node, reset_node,
    sapa_node, siapkan_data_node,
)
from chat_state import StatusChat
from graph import graf as graf_pasien
from llm import llm_aktif, tanya_llm

# Kata kunci penanda bahwa pengguna sudah menemukan solusi yang sesuai & fiks
KATA_KUNCI_SELESAI = [
    "sudah jelas", "sudah paham", "sudah cukup", "cukup jelas",
    "terima kasih", "makasih", "thanks", "ok fiks", "fix", "fiks",
    "sudah ketemu solusinya", "selesai", "udah paham", "sip cukup",
]

# Kata kunci penanda bahwa pengguna ingin dialihkan ke Admin / Manusia (CS Handoff)
KATA_KUNCI_ADMIN = [
    "hubungkan ke admin", "chat admin", "bicara dengan admin", "cs manusia",
    "live agent", "customer service", "belum ketemu jawabannya",
    "dokter jaga", "konsultasi langsung", "minta admin", "orang asli",
    "tanya ke admin", "hubungkan ke admin / dokter", "belum puas? chat admin",
    "belum ketemu? hubungkan ke admin",
]


def _buat_opsi_dinamis_llm(pesan_user: str, balasan_ai: str, tingkat_risiko: str | None) -> tuple[str, list[str]]:
    """Minta LLM membuat 1 kalimat tindak lanjut dan 3 tombol pertanyaan lanjutan."""
    konteks_risiko = f"Hasil skrining user: Risiko {tingkat_risiko}." if tingkat_risiko else ""
    sistem = (
        "Kamu adalah Agen 11 (Pengelola Jawaban & Looping) pada chatbot kesehatan diabetes GlucoAgent. "
        "Tugasmu adalah membuat 1 kalimat ajakan tindak lanjut yang ramah (maksimal 18 kata) dan "
        "3 tombol pertanyaan lanjutan yang SANGAT SPESIFIK, BERVARIASI, dan LANGSUNG NYAMBUNG dengan "
        "pertanyaan user serta jawaban AI terakhir.\n"
        "Aturan wajib:\n"
        "1. 3 pertanyaan lanjutan harus menggali lebih dalam isi jawaban AI di atas (jangan generik atau mengulang pertanyaan yang sama).\n"
        "2. Awali tiap pertanyaan dengan 1 emoji yang sesuai.\n"
        "3. Panjang tiap tombol maksimal 7 kata.\n"
        "4. Balas HANYA dalam format JSON valid tanpa teks tambahan:\n"
        '{"ajakan": "kalimat tindak lanjut ramah di sini", "saran": ["🔍 pertanyaan 1?", "🥗 pertanyaan 2?", "🧪 pertanyaan 3?"]}'
    )
    pengguna = (
        f'Pertanyaan user terakhir: "{pesan_user}"\n'
        f'Jawaban AI barusan: "{balasan_ai[:800]}"\n'
        f"{konteks_risiko}"
    )
    try:
        if llm_aktif():
            mentah = tanya_llm(sistem=sistem, pengguna=pengguna, suhu=0.7, maks_token=300)
            if mentah:
                cocok = re.search(r"\{.*\}", mentah, re.DOTALL)
                if cocok:
                    data = json.loads(cocok.group(0))
                    ajakan = str(data.get("ajakan", "")).strip()
                    saran = [str(s).strip() for s in data.get("saran", []) if str(s).strip()][:3]
                    if ajakan and len(saran) == 3:
                        return ajakan, saran
    except Exception:
        pass
    return (
        "Ada bagian dari penjelasan di atas yang ingin Anda bahas lebih dalam?",
        [
            "🔍 Contoh kasus sehari-hari dari ini?",
            "🧪 Kapan perlu cek laboratorium?",
            "📋 Lanjut skrining risiko pribadi saya",
        ],
    )


@catat("pengelola_jawaban_node")
def pengelola_jawaban_node(keadaan: StatusChat) -> dict:
    """Agen 11 - Mengelola jawaban akhir dan opsi lanjutan. Dalam simulasi, tidak memanggil LLM."""
    if keadaan.get("simulasi_aktif") or keadaan.get("simulasi_tanpa_batas"):
        return {"status_solusi": "lanjut", "saran_lanjutan": []}

    pesan_user = (keadaan.get("pesan") or "").strip()
    pesan_l = pesan_user.lower()
    balasan_sebelumnya = (keadaan.get("balasan") or "").strip()
    hasil_skrining = keadaan.get("hasil_skrining") or {}
    tingkat_risiko = (
        keadaan.get("tingkat_risiko")
        or (hasil_skrining.get("tingkat_risiko") if isinstance(hasil_skrining, dict) else None)
    )

    # 1. Eskalasi ke Admin / Manusia
    if any(k in pesan_l for k in KATA_KUNCI_ADMIN):
        return {"balasan": balasan_sebelumnya, "status_solusi": "eskalasi_admin", "saran_lanjutan": []}

    # 2. Pengguna sudah puas / fiks
    if any(k in pesan_l for k in KATA_KUNCI_SELESAI):
        penutup = (
            "Senang sekali bisa membantu hingga jawaban yang Anda butuhkan sudah sesuai dan jelas 😊\n"
            "Jika suatu saat ingin melakukan skrining ulang atau ada keluhan baru, "
            "GlucoAgent selalu siap di sini. Sehat selalu ya!"
        )
        balasan_final = f"{balasan_sebelumnya}\n\n{penutup}" if balasan_sebelumnya else penutup
        return {
            "balasan": balasan_final,
            "status_solusi": "selesai",
            "saran_lanjutan": ["🔄 Mulai skrining ulang", "🥗 Tips pola makan harian", "💬 Hubungkan ke Admin"],
        }

    # 3. Opsi pertanyaan lanjutan (LLM)
    ajakan, saran_dinamis = _buat_opsi_dinamis_llm(pesan_user, balasan_sebelumnya, tingkat_risiko)
    saran_final = [s for s in saran_dinamis if s.lower().strip() != pesan_l] + [
        "👤 Belum ketemu? Hubungkan ke Admin",
        "✅ Sudah paham, terima kasih",
    ]
    balasan_final = f"{balasan_sebelumnya}\n\n{ajakan}" if balasan_sebelumnya else ajakan
    return {"balasan": balasan_final, "status_solusi": "lanjut", "saran_lanjutan": saran_final}


@catat("eskalasi_admin_node")
def eskalasi_admin_node(keadaan: StatusChat) -> dict:
    """Handoff ke Manusia (CS / Admin / Tenaga Kesehatan)."""
    nomor_tiket = f"GLU-{str(uuid.uuid4())[:6].upper()}"
    pesan_handoff = (
        "Baik, saya akan menghubungkan Anda ke Admin / Tenaga Kesehatan GlucoAgent 👨‍💼👩‍⚕️\n\n"
        f"• Nomor Tiket Antrean: {nomor_tiket}\n"
        "• Status: Menunggu admin bergabung\n"
        "• Estimasi Balasan: 1–5 menit (Jam layanan 08.00–21.00 WIB)\n\n"
        "Sambil menunggu admin membalas, silakan tuliskan pertanyaan atau keluhan detail Anda di bawah. "
        "Anda juga bisa kembali ke asisten AI kapan saja."
    )
    return {
        **_balas_eskalasi(pesan_handoff),
        "nomor_tiket": nomor_tiket,
        "status_solusi": "eskalasi_admin",
        "saran_lanjutan": ["🤖 Kembali ke Asisten AI", "📋 Kirim ringkasan skrining ke Admin", "🔄 Mulai skrining baru"],
    }


def _balas_eskalasi(teks: str) -> dict:
    from langchain_core.messages import AIMessage
    return {"balasan": teks, "messages": [AIMessage(content=teks)]}


def arah_maksud(keadaan: StatusChat):
    """Percabangan 1: menentukan jalur berdasarkan maksud pesan (Agen 7)."""
    return {
        "simulasi": "penyedia_pasien_node",
        "skrining": "pengurai_node",
        "tanya": "konsultan_node",
        "lainnya": "sapa_node",
        "reset": "reset_node",
    }[keadaan.get("maksud", "tanya")]


def arah_setelah_penyedia(keadaan: StatusChat):
    if keadaan.get("simulasi_tanpa_batas"):
        return "penerima_node"
    return "selesai" if keadaan.get("selesai_simulasi") else "penerima_node"


def cek_kelengkapan(keadaan: StatusChat):
    """Percabangan 2: data lengkap -> skrining; kurang -> tanya balik (kecuali saat simulasi)."""
    if keadaan.get("data_kurang") and not keadaan.get("simulasi_aktif") and not keadaan.get("simulasi_tanpa_batas"):
        return "minta_data_node"
    return "siapkan_data_node"


def arah_setelah_agen11(keadaan: StatusChat):
    """Percabangan 3: saat simulasi, kembali ke pemasok pasien; di luar itu, ikuti status."""
    if keadaan.get("simulasi_tanpa_batas") or keadaan.get("simulasi_aktif"):
        return "lanjut_simulasi"
    status = keadaan.get("status_solusi", "lanjut")
    if status == "eskalasi_admin":
        return "eskalasi_admin_node"
    return "selesai" if status == "selesai" else "lanjut"


def buat_graf_chat(checkpointer=None):
    alur = StateGraph(StatusChat)
    alur.add_node("penerima_node", penerima_node)                    # Agen 7
    alur.add_node("penyedia_pasien_node", penyedia_pasien_node)      # Pemasok pasien (simulasi)
    alur.add_node("pengurai_node", pengurai_node)                    # Agen 8
    alur.add_node("minta_data_node", minta_data_node)                # Agen 8 - tanya data kurang
    alur.add_node("siapkan_data_node", siapkan_data_node)            # Persiapan data untuk Agen 1-6
    alur.add_node("graph_pasien", graf_pasien)                       # Agen 1-6 (subgraph)
    alur.add_node("penjelas_node", penjelas_node)                    # Agen 10
    alur.add_node("edukasi_faktor_node", edukasi_faktor_node)        # Agen 9 (edukasi faktor)
    alur.add_node("gabung_balasan_node", gabung_balasan_node)        # Agen 10 (penggabung)
    alur.add_node("konsultan_node", konsultan_node)                  # Agen 9 (RAG)
    alur.add_node("sapa_node", sapa_node)
    alur.add_node("reset_node", reset_node)
    alur.add_node("pengelola_jawaban_node", pengelola_jawaban_node)  # Agen 11
    alur.add_node("eskalasi_admin_node", eskalasi_admin_node)

    alur.add_edge(START, "penerima_node")
    alur.add_conditional_edges("penerima_node", arah_maksud, {
        "penyedia_pasien_node": "penyedia_pasien_node",
        "pengurai_node": "pengurai_node",
        "konsultan_node": "konsultan_node",
        "sapa_node": "sapa_node",
        "reset_node": "reset_node",
    })
    alur.add_conditional_edges("penyedia_pasien_node", arah_setelah_penyedia, {
        "penerima_node": "penerima_node",
        "selesai": END,
    })
    alur.add_conditional_edges("pengurai_node", cek_kelengkapan, {
        "minta_data_node": "minta_data_node",
        "siapkan_data_node": "siapkan_data_node",
    })

    alur.add_edge("siapkan_data_node", "graph_pasien")
    alur.add_edge("graph_pasien", "penjelas_node")
    alur.add_edge("graph_pasien", "edukasi_faktor_node")
    alur.add_edge(["penjelas_node", "edukasi_faktor_node"], "gabung_balasan_node")
    alur.add_edge("gabung_balasan_node", "pengelola_jawaban_node")
    alur.add_edge("konsultan_node", "pengelola_jawaban_node")
    alur.add_edge("sapa_node", "pengelola_jawaban_node")

    alur.add_edge("minta_data_node", END)
    alur.add_edge("reset_node", END)
    alur.add_conditional_edges("pengelola_jawaban_node", arah_setelah_agen11, {
        "lanjut_simulasi": "penyedia_pasien_node",
        "eskalasi_admin_node": "eskalasi_admin_node",
        "lanjut": END,
        "selesai": END,
    })
    alur.add_edge("eskalasi_admin_node", END)

    return alur.compile(checkpointer=checkpointer)


# Untuk LangSmith Studio (memori percakapan disediakan oleh server langgraph dev)
graf_chat = buat_graf_chat()