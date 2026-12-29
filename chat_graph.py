"""Graph chatbot GlucoAgent: lapisan percakapan di atas Graph pasien (Agen 1-6)
dengan Agen 11 (Pengelola Jawaban & Looping Dinamis berbasis LLM ala Halodoc/Shopee)
serta node Eskalasi Admin (Human Handoff)."""
import json
import re
import uuid
from langgraph.graph import END, START, StateGraph

from chat_nodes import (
    konsultan_node,
    minta_data_node,
    penerima_node,
    penjelas_node,
    pengurai_node,
    reset_node,
    sapa_node,
    skrining_node,
)
from chat_state import StatusChat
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
    """Minta LLM membuat 1 kalimat tindak lanjut dan 3 tombol pertanyaan lanjutan
    yang BENAR-BENAR spesifik, bervariasi, dan nyambung dengan pertanyaan & jawaban barusan."""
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
            # Gunakan suhu 0.7 agar variasi opsi pertanyaan selalu segar dan tidak monoton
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

    # Fallback jika LLM sedang tidak merespons JSON valid
    return (
        "Ada bagian dari penjelasan di atas yang ingin Anda bahas lebih dalam?",
        [
            "🔍 Contoh kasus sehari-hari dari ini?",
            "🧪 Kapan perlu cek laboratorium?",
            "📋 Lanjut skrining risiko pribadi saya",
        ],
    )


def pengelola_jawaban_node(keadaan: StatusChat) -> dict:
    """Agen 11 - Mengelola jawaban akhir, membuat opsi pertanyaan lanjutan dinamis
    via LLM agar setiap putaran looping berbeda-beda dan nyambung dengan user."""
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
        return {
            "balasan": balasan_sebelumnya,
            "status_solusi": "eskalasi_admin",
            "saran_lanjutan": [],
        }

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
            "saran_lanjutan": [
                "🔄 Mulai skrining ulang",
                "🥗 Tips pola makan harian",
                "💬 Hubungkan ke Admin",
            ],
        }

    # 3. Buat 3 opsi pertanyaan lanjutan dinamis & bervariasi via LLM
    ajakan, saran_dinamis = _buat_opsi_dinamis_llm(pesan_user, balasan_sebelumnya, tingkat_risiko)

    # Tambahkan 2 tombol standar CS (Eskalasi Admin & Selesai)
    saran_final = [s for s in saran_dinamis if s.lower().strip() != pesan_l] + [
        "👤 Belum ketemu? Hubungkan ke Admin",
        "✅ Sudah paham, terima kasih",
    ]

    balasan_final = (
        f"{balasan_sebelumnya}\n\n{ajakan}"
        if balasan_sebelumnya
        else ajakan
    )

    return {
        "balasan": balasan_final,
        "status_solusi": "lanjut",
        "saran_lanjutan": saran_final,
    }


def eskalasi_admin_node(keadaan: StatusChat) -> dict:
    """Node Handoff ke Manusia (CS / Admin / Tenaga Kesehatan) ala Shopee & Halodoc."""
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
        "balasan": pesan_handoff,
        "status_solusi": "eskalasi_admin",
        "nomor_tiket": nomor_tiket,
        "saran_lanjutan": [
            "🤖 Kembali ke Asisten AI",
            "📋 Kirim ringkasan skrining ke Admin",
            "🔄 Mulai skrining baru",
        ],
    }


def arah_maksud(keadaan: StatusChat):
    """Percabangan 1: menentukan jalur berdasarkan maksud pesan (Agen 7)."""
    return {
        "skrining": "pengurai_node",
        "tanya": "konsultan_node",
        "lainnya": "sapa_node",
        "reset": "reset_node",
    }[keadaan.get("maksud", "tanya")]


def cek_kelengkapan(keadaan: StatusChat):
    """Percabangan 2: data lengkap -> skrining; kurang -> tanya balik ke pengguna."""
    return "minta_data_node" if keadaan.get("data_kurang") else "skrining_node"


def arah_setelah_agen11(keadaan: StatusChat):
    """Percabangan 3 (Routing Agen 11): lanjut looping, selesai, atau eskalasi ke admin."""
    status = keadaan.get("status_solusi", "lanjut")
    if status == "eskalasi_admin":
        return "eskalasi_admin_node"
    return "selesai" if status == "selesai" else "lanjut"


def buat_graf_chat(checkpointer=None):
    alur = StateGraph(StatusChat)
    alur.add_node("penerima_node", penerima_node)                      # Agen 7 - Penerima Pesan
    alur.add_node("pengurai_node", pengurai_node)                      # Agen 8 - Pengurai Data
    alur.add_node("minta_data_node", minta_data_node)                  # Agen 8 - Tanya data yang kurang
    alur.add_node("skrining_node", skrining_node)                      # Graph pasien (Agen 1-6)
    alur.add_node("penjelas_node", penjelas_node)                      # Agen 10 - Penyusun Balasan
    alur.add_node("konsultan_node", konsultan_node)                    # Agen 9 - Konsultan RAG
    alur.add_node("sapa_node", sapa_node)
    alur.add_node("reset_node", reset_node)
    alur.add_node("pengelola_jawaban_node", pengelola_jawaban_node)    # Agen 11 - Looping Manager (LLM)
    alur.add_node("eskalasi_admin_node", eskalasi_admin_node)          # Handoff ke Admin / Manusia

    alur.add_edge(START, "penerima_node")
    alur.add_conditional_edges(
        "penerima_node",
        arah_maksud,
        {
            "pengurai_node": "pengurai_node",
            "konsultan_node": "konsultan_node",
            "sapa_node": "sapa_node",
            "reset_node": "reset_node",
        },
    )
    alur.add_conditional_edges(
        "pengurai_node",
        cek_kelengkapan,
        {
            "minta_data_node": "minta_data_node",
            "skrining_node": "skrining_node",
        },
    )

    alur.add_edge("skrining_node", "penjelas_node")

    for node in ["penjelas_node", "konsultan_node", "sapa_node"]:
        alur.add_edge(node, "pengelola_jawaban_node")

    alur.add_edge("minta_data_node", END)
    alur.add_edge("reset_node", END)

    alur.add_conditional_edges(
        "pengelola_jawaban_node",
        arah_setelah_agen11,
        {
            "eskalasi_admin_node": "eskalasi_admin_node",
            "lanjut": END,
            "selesai": END,
        },
    )
    alur.add_edge("eskalasi_admin_node", END)

    return alur.compile(checkpointer=checkpointer)


# Untuk LangSmith Studio (memori percakapan disediakan oleh server langgraph dev)
graf_chat = buat_graf_chat()