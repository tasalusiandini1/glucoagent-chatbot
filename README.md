# GlucoAgent — Multi-Agent System + Chatbot Skrining Risiko Diabetes

Tugas Besar Kecerdasan Artifisial dan Penerapannya (LangGraph + LangChain).

- **Dataset**: Pima Indians Diabetes (NIDDK), Kaggle: https://www.kaggle.com/datasets/amarzouyoussef/pima-indians-diabetes
- **Model AI**: klasifikasi Random Forest (dipilih dari 2 model berdasarkan F1-score)
- **Chatbot**: percakapan + RAG (tanya jawab dari dokumen diabetes) di atas Graph skrining

## Struktur Proyek

| File / folder | Isi |
|---|---|
| `state.py`, `nodes.py`, `graph.py` | Graph skrining `pasien` dan `semua_pasien` (Agen 1–6) |
| `model_ml.py` | Pelatihan dan pemuatan model Random Forest |
| `chat_state.py`, `chat_nodes.py`, `chat_graph.py` | Graph `chatbot` (Agen 7–10) |
| `llm.py` | Pemanggilan LLM (Groq / layanan kompatibel OpenAI) sebagai LangChain Runnable |
| `pengetahuan.py`, `dokumen/` | Basis pengetahuan RAG (TF-IDF) dan dokumen edukasi diabetes |
| `main.py` | Skrining seluruh dataset di terminal |
| `chat_cli.py` | Mengobrol dengan chatbot di terminal |
| `web_app.py`, `static/index.html` | Tampilan web chatbot (FastAPI) |
| `langgraph.json` | Mendaftarkan 3 graph ke LangSmith Studio |

## Pembagian Agen

| Agen | Node | Tugas |
|---|---|---|
| 1. Validator Data | `validasi_node` | rename kolom, imputasi median, cek rentang wajar |
| 2. Klasifikator ML | `klasifikasi_node` | probabilitas diabetes (Random Forest) — paralel dengan Agen 3 |
| 3. Analis Faktor Risiko | `analisis_faktor_node` | faktor klinis (glukosa, BMI, usia, dll.) |
| 4. Penilai Risiko | `penilaian_risiko_node` | TINGGI / SEDANG / RENDAH + eskalasi |
| 5. Pemberi Rekomendasi | `rujukan/pemantauan/edukasi/tinjauan_manual_node` | saran per jalur |
| 6. Pelapor | `laporan_node` | laporan skrining (PromptTemplate) |
| 7. Penerima Pesan | `penerima_node` | menentukan maksud pesan: skrining / tanya / lainnya / reset |
| 8. Pengurai Data | `pengurai_node`, `minta_data_node` | mengubah kalimat menjadi data; menanyakan data yang kurang |
| 9. Konsultan RAG | `konsultan_node` | menjawab pertanyaan dari dokumen diabetes + sumber |
| 10. Penyusun Balasan | `penjelas_node` | mengubah hasil skrining menjadi balasan yang ramah |

## Alur Graph `chatbot`

```
START → penerima_node (Agen 7)
          ├─ skrining → pengurai_node (Agen 8)
          │               ├─ data kurang  → minta_data_node → END   (chatbot bertanya balik)
          │               └─ data lengkap → skrining_node (Graph pasien: Agen 1–6) → penjelas_node (Agen 10) → END
          ├─ tanya    → konsultan_node (Agen 9, RAG) → END
          ├─ lainnya  → sapa_node → END
          └─ reset    → reset_node → END
```

Tanpa API LLM, chatbot tetap berjalan dengan **mode cadangan**: pengurai berbasis aturan (regex),
jawaban RAG berupa potongan dokumen paling relevan, dan balasan skrining berbentuk templat.

## Cara Menjalankan

```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python model_ml.py          # latih model
python main.py              # skrining seluruh data
python chat_cli.py          # mengobrol di terminal
```

Isi `.env`: `LANGSMITH_API_KEY` (Studio) dan `GROQ_API_KEY` / `GROQ_BASE_URL` / `GROQ_MODEL` (LLM chatbot).

**LangSmith Studio** (pilih graph `chatbot`, lalu tab **Chat**):
```
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\langgraph.exe dev --port 2025
```
https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2025

**Web chatbot**: `uvicorn web_app:app --reload`, lalu buka http://127.0.0.1:8000

## Skenario Pengujian Chatbot

| No | Pesan | Hasil yang diharapkan |
|---|---|---|
| 1 | `Halo` | sapaan dan cara memakai |
| 2 | `saya mau cek risiko diabetes, usia 45 tahun, gula darah 160` | chatbot menanyakan BMI, tensi, kehamilan |
| 3 | `berat 72 kg tinggi 158 cm, tensi 130/85, pernah hamil 3 kali, ibu saya diabetes` | hasil skrining (SEDANG) + saran |
| 4 | `apa itu HbA1c?` | jawaban dari dokumen + sumber |
| 5 | `kenapa risiko saya tinggi?` | penjelasan berdasarkan hasil skrining |
| 6 | `resep nasi goreng enak` | informasi belum tersedia |
| 7 | `reset` lalu `gula 0, usia 30, bmi 25, tensi 0, hamil 1` | TINJAUAN (data tidak valid) |

## Catatan

- Dokumen di folder `dokumen/` adalah ringkasan edukasi yang disarikan dari WHO, Kementerian Kesehatan RI, PERKENI, dan ADA. Dokumen resmi (PDF) dapat ditambahkan ke folder yang sama.
- Hasil sistem adalah skrining awal untuk pembelajaran, **bukan diagnosis medis**.
