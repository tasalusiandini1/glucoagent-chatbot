"""Graph chatbot GlucoAgent: lapisan percakapan di atas Graph pasien (Agen 1-6)
dengan Agen 11 (Pengelola Jawaban & Looping Dinamis berbasis LLM) tanpa node Admin."""
import json
import random
import re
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

# Kata kunci penanda pengguna merasa cukup (tetap diberi opsi baru agar tidak buntu)
KATA_KUNCI_SELESAI = [
    "sudah jelas", "sudah paham", "sudah cukup", "cukup jelas",
    "terima kasih", "makasih", "thanks", "ok fiks", "fix", "fiks",
    "sudah ketemu solusinya", "selesai", "udah paham", "sip cukup",
]

# Kumpulan fallback bervariasi yang seluruhnya berisi kata kunci topik RAG diabetes
POOL_FALLBACK_RAG = [
    "🔍 Apa saja gejala awal diabetes?",
    "🧪 Kapan perlu cek HbA1c dan gula darah puasa?",
    "🛡️ Bagaimana cara mencegah diabetes sejak dini?",
    "📊 Apa saja faktor risiko diabetes yang bisa diubah?",
    "🍽️ Bagaimana pola makan yang baik untuk cegah diabetes?",
    "⚖️ Bagaimana cara menghitung IMT untuk risiko diabetes?",
    "🏃 Berapa lama olahraga yang disarankan untuk diabetes?",
    "🩺 Kapan harus melakukan skrining risiko diabetes?",
]


def _ambil_pesan_user(keadaan: StatusChat) -> str:
    """Ambil teks pesan terbaru dari field mana pun yang dipakai penerima_node / messages."""
    for kunci in ("pesan", "pesan_user", "input", "pertanyaan"):
        nilai = keadaan.get(kunci)
        if nilai and str(nilai).strip():
            return str(nilai).strip()

    for m in reversed(keadaan.get("messages") or []):
        isi = m.get("content", "") if isinstance(m, dict) else getattr(m, "content", "")
        role = m.get("role", "") if isinstance(m, dict) else getattr(m, "type", "")
        if role in ("user", "human") and str(isi).strip():
            return str(isi).strip()
    return ""


def _ambil_tingkat_risiko(keadaan: StatusChat) -> str | None:
    """Hanya ambil tingkat risiko jika maksud pesan adalah 'skrining'."""
    if keadaan.get("maksud") != "skrining":
        return None
    hasil_skrining = keadaan.get("hasil_skrining") or {}
    risiko = (
        keadaan.get("tingkat_risiko")
        or (hasil_skrining.get("tingkat_risiko") if isinstance(hasil_skrining, dict) else None)
    )
    if risiko:
        risiko_str = str(risiko).upper().strip()
        if risiko_str in ("RENDAH", "SEDANG", "TINGGI"):
            return risiko_str
    return None


def _buat_opsi_dinamis_llm(
    pesan_user: str,
    balasan_ai: str,
    tingkat_risiko: str | None,
) -> tuple[str, list[str]]:
    """Minta LLM (Groq/Gemini) membuat 1 kalimat ajakan tindak lanjut dan 4 tombol
    pertanyaan lanjutan yang SPESIFIK, BERVARIASI, dan pasti bisa dijawab oleh RAG."""
    konteks_risiko = f"Hasil skrining user: Risiko {tingkat_risiko}." if tingkat_risiko else ""

    sistem = (
        "Kamu adalah Agen 11 (Pengelola Jawaban & Looping) pada chatbot kesehatan diabetes GlucoAgent. "
        "Tugasmu adalah membuat 1 kalimat ajakan tindak lanjut yang ramah (maksimal 18 kata) dan "
        "4 tombol pertanyaan lanjutan yang SANGAT SPESIFIK, BERVARIASI, dan LANGSUNG NYAMBUNG dengan "
        "pertanyaan user serta jawaban AI terakhir.\n"
        "Aturan wajib:\n"
        "1. Setiap pertanyaan HARUS mengandung kata kunci topik diabetes yang jelas "
        "(seperti gejala, gula darah, HbA1c, faktor risiko, IMT, pola makan, olahraga, pencegahan, atau skrining) "
        "agar pasti bisa dijawab sistem RAG—JANGAN buat kalimat menggantung.\n"
        "2. Jangan mengulang pertanyaan user terakhir.\n"
        "3. Awali tiap pertanyaan dengan 1 emoji yang sesuai.\n"
        "4. Panjang tiap tombol maksimal 7 kata.\n"
        "5. Balas HANYA dalam format JSON valid tanpa teks tambahan:\n"
        '{"ajakan": "kalimat tindak lanjut ramah di sini", "saran": ["🔍 pertanyaan 1?", "🥗 pertanyaan 2?", "🧪 pertanyaan 3?", "📋 pertanyaan 4?"]}'
    )

    pengguna = (
        f'Pertanyaan user terakhir: "{pesan_user}"\n'
        f'Jawaban AI barusan: "{balasan_ai[:800]}"\n'
        f"{konteks_risiko}"
    )

    try:
        if llm_aktif():
            mentah = tanya_llm(sistem=sistem, pengguna=pengguna, suhu=0.8, maks_token=350)
            if mentah:
                cocok = re.search(r"\{.*\}", mentah, re.DOTALL)
                if cocok:
                    data = json.loads(cocok.group(0))
                    ajakan = str(data.get("ajakan", "")).strip()
                    saran = [str(s).strip() for s in data.get("saran", []) if str(s).strip()]
                    saran = [s for s in saran if s.lower().strip() != pesan_user.lower().strip()][:4]
                    if ajakan and len(saran) >= 3:
                        return ajakan, saran
    except Exception:
        pass

    kandidat = [s for s in POOL_FALLBACK_RAG if s.lower().strip() != pesan_user.lower().strip()]
    return (
        "Ada bagian dari penjelasan di atas yang ingin Anda bahas lebih dalam?",
        random.sample(kandidat, k=min(4, len(kandidat))),
    )


def motivasi_node(keadaan: StatusChat) -> dict:
    """Node khusus feedback hangat & motivasi ketika pengguna bilang sudah paham/terima kasih."""
    pilihan_motivasi = [
        (
            "Sama-sama! Senang sekali informasi ini bisa membantu dan terasa jelas 😊\n\n"
            "Ingat ya, langkah kecil yang konsisten—seperti menjaga pola makan seimbang, "
            "rutin bergerak, dan cek kesehatan berkala—adalah investasi terbaik untuk kesehatan "
            "jangka panjang Anda. Tetap semangat menjaga tubuh tetap sehat! 💪✨\n\n"
            "Kalau nanti ada hal lain yang ingin didiskusikan atau mau cek topik baru, "
            "pilih opsi di bawah atau ketik langsung saja:"
        ),
        (
            "Terima kasih kembali! Hebat banget karena Anda sudah peduli dan meluangkan waktu "
            "untuk memahami kesehatan diri sendiri 😊\n\n"
            "Setiap kebiasaan sehat yang dimulai hari ini sangat berarti untuk masa depan Anda. "
            "Jangan ragu untuk terus belajar dan memantau kesehatan secara rutin. Sehat selalu ya! 🌿\n\n"
            "Mau lanjut eksplorasi topik lain atau mulai skrining? Silakan pilih di bawah:"
        ),
    ]
    kandidat = random.sample(POOL_FALLBACK_RAG, k=3)
    return {
        "balasan": random.choice(pilihan_motivasi),
        "status_solusi": "lanjut",
        "tingkat_risiko": None,
        "saran_lanjutan": [
            "🔄 Mulai skrining risiko diabetes",
            *kandidat,
        ],
    }


def pengelola_jawaban_node(keadaan: StatusChat) -> dict:
    """Agen 11 - Mengelola jawaban akhir, menyertakan keterangan risiko hanya saat skrining,
    dan menjaga percakapan selalu looping dengan 4 opsi pertanyaan lanjutan dinamis via LLM."""
    pesan_user = _ambil_pesan_user(keadaan)
    balasan_sebelumnya = (keadaan.get("balasan") or "").strip()
    tingkat_risiko = _ambil_tingkat_risiko(keadaan)

    # Tambahkan keterangan Risiko RENDAH/SEDANG/TINGGI hanya jika maksud == 'skrining'
    if tingkat_risiko and f"risiko {tingkat_risiko.lower()}" not in balasan_sebelumnya.lower():
        label_ikon = {"RENDAH": "🟢", "SEDANG": "🟡", "TINGGI": "🔴"}.get(tingkat_risiko, "")
        header_risiko = f"{label_ikon} Risiko {tingkat_risiko}".strip()
        balasan_sebelumnya = (
            f"{header_risiko}\n\n{balasan_sebelumnya}"
            if balasan_sebelumnya
            else header_risiko
        )

    ajakan, saran_dinamis = _buat_opsi_dinamis_llm(pesan_user, balasan_sebelumnya, tingkat_risiko)
    saran_final = saran_dinamis + ["✅ Sudah paham, terima kasih"]

    balasan_final = (
        f"{balasan_sebelumnya}\n\n{ajakan}"
        if balasan_sebelumnya
        else ajakan
    )

    return {
        "balasan": balasan_final,
        "status_solusi": "lanjut",
        "tingkat_risiko": tingkat_risiko,
        "saran_lanjutan": saran_final,
    }


def arah_maksud(keadaan: StatusChat):
    """Percabangan 1: cegat kata selesai/terima kasih agar langsung ke motivasi_node (bukan RAG)."""
    pesan_l = _ambil_pesan_user(keadaan).lower()
    if any(k in pesan_l for k in KATA_KUNCI_SELESAI):
        return "motivasi_node"
    return {
        "skrining": "pengurai_node",
        "tanya": "konsultan_node",
        "lainnya": "sapa_node",
        "reset": "reset_node",
    }[keadaan.get("maksud", "tanya")]


def cek_kelengkapan(keadaan: StatusChat):
    """Percabangan 2: data lengkap -> skrining; kurang -> tanya balik ke pengguna."""
    return "minta_data_node" if keadaan.get("data_kurang") else "skrining_node"


def buat_graf_chat(checkpointer=None, mode_studio: bool = False):
    alur = StateGraph(StatusChat)
    alur.add_node("penerima_node", penerima_node)
    alur.add_node("pengurai_node", pengurai_node)
    alur.add_node("minta_data_node", minta_data_node)
    alur.add_node("skrining_node", skrining_node)
    alur.add_node("penjelas_node", penjelas_node)
    alur.add_node("konsultan_node", konsultan_node)
    alur.add_node("sapa_node", sapa_node)
    alur.add_node("reset_node", reset_node)
    alur.add_node("motivasi_node", motivasi_node)
    alur.add_node("pengelola_jawaban_node", pengelola_jawaban_node)

    alur.add_edge(START, "penerima_node")
    alur.add_conditional_edges(
        "penerima_node",
        arah_maksud,
        {
            "pengurai_node": "pengurai_node",
            "konsultan_node": "konsultan_node",
            "sapa_node": "sapa_node",
            "reset_node": "reset_node",
            "motivasi_node": "motivasi_node",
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

    if mode_studio:
        alur.add_edge("pengelola_jawaban_node", "penerima_node")
        alur.add_edge("motivasi_node", "penerima_node")
        return alur.compile(
            checkpointer=checkpointer,
            interrupt_after=["pengelola_jawaban_node", "motivasi_node"],
        )

    alur.add_edge("pengelola_jawaban_node", END)
    alur.add_edge("motivasi_node", END)

    return alur.compile(checkpointer=checkpointer)


# Untuk LangSmith Studio (memori percakapan disediakan oleh server langgraph dev)
graf_chat = buat_graf_chat(mode_studio=True)