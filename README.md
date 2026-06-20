# 🧴 AI Skincare Consultant

Chatbot konsultasi skincare berbasis **LLM (Gemini 2.5 Flash)** yang dibangun
menggunakan **LangChain**, **LangGraph**, dan **LangSmith**. Sistem ini
menerima cerita kondisi kulit dari user dalam bahasa natural, lalu memberikan
rekomendasi rutinitas perawatan kulit secara umum melalui alur kerja
multi-langkah yang dapat memvalidasi jawabannya sendiri sebelum ditampilkan.

> ⚠️ **Disclaimer**: Sistem ini hanya memberikan rekomendasi umum (skincare
> routine), **bukan diagnosis medis**. Untuk masalah kulit yang serius,
> pengguna tetap disarankan berkonsultasi ke dokter kulit (dermatologist).

---

## 📌 Daftar Isi

- [Latar Belakang](#-latar-belakang)
- [Arsitektur Sistem](#-arsitektur-sistem)
- [Peran Tiga Library Wajib](#-peran-tiga-library-wajib)
- [Struktur Project](#-struktur-project)
- [Cara Instalasi & Menjalankan](#-cara-instalasi--menjalankan)
- [Cara Kerja Detail](#-cara-kerja-detail)
- [Contoh Penggunaan](#-contoh-penggunaan)
- [Pengujian](#-pengujian)
- [Teknologi yang Digunakan](#-teknologi-yang-digunakan)

---

## 🎯 Latar Belakang

Project ini dibuat untuk memenuhi tugas mata kuliah NLP/LLM dengan ketentuan:
1. Sistem berbasis NLP/LLM
2. Menggunakan **LangChain**, **LangGraph**, dan **LangSmith**
3. Menunjukkan secara eksplisit penggunaan ketiga library tersebut
4. Repository GitHub bersifat publik dan memiliki dokumentasi (README)

Topik yang dipilih adalah **konsultasi skincare**, karena domain ini secara
natural membutuhkan **percabangan alur** (jenis kulit berbeda → rekomendasi
berbeda) dan **validasi jawaban** (menghindari klaim medis berlebihan) —
sehingga penggunaan LangGraph menjadi relevan dan substansial, bukan sekadar
formalitas.

---

## 🏗️ Arsitektur Sistem

Sistem dibangun sebagai sebuah **graph** (bukan chain linear biasa), dengan
alur sebagai berikut:

```
                    Input cerita user
                            │
                            ▼
                    ┌───────────────┐
                    │  CLASSIFIER   │  Deteksi jenis kulit/masalah,
                    │               │  cek kelengkapan informasi
                    └───────┬───────┘
                            │
              ┌─────────────┴─────────────┐
              │                           │
       info belum cukup             info sudah cukup
              │                           │
              ▼                           ▼
    ┌───────────────────┐      ┌───────────────────────┐
    │   TANYA DETAIL     │      │ GENERATE REKOMENDASI  │
    │ (tanya balik user) │      │ (susun rutinitas)     │◄──┐
    └─────────┬──────────┘      └───────────┬───────────┘   │
              │                             │               │
              ▼                             ▼               │
        (Selesai, tunggu          ┌───────────────────┐     │
         jawaban user)            │    SELF-CHECK      │     │
                                  │ (validasi jawaban) │     │
                                  └─────────┬──────────┘     │
                                            │                │
                              ┌─────────────┴────────┐        │
                              │                      │        │
                           GAGAL                   LOLOS      │
                              │                      │        │
                              └──────────────────────┘────────┘
                                                       │
                                                       ▼
                                              Jawaban final ke user
```

**Empat node utama:**

| Node | Fungsi |
|---|---|
| `classifier` | Mendeteksi jenis kulit/masalah dari cerita user, dan menentukan apakah informasi sudah cukup |
| `tanya_detail` | Membuat pertanyaan lanjutan otomatis jika informasi user masih kurang |
| `generate_rekomendasi` | Menyusun rekomendasi rutinitas skincare (pagi/malam) berdasarkan info yang terkumpul |
| `self_check` | Memvalidasi jawaban (mengecek klaim medis berlebihan) sebelum dikirim ke user — jika gagal, otomatis kembali ke node `generate_rekomendasi` |

---

## 🔧 Peran Tiga Library Wajib

### 1. LangChain
Digunakan sebagai **lapisan integrasi** ke model Gemini dan penyusunan prompt:
- `ChatGoogleGenerativeAI` — menghubungkan ke Gemini 2.5 Flash API (lihat `graph.py`)
- `ChatPromptTemplate` — menyusun instruksi terstruktur untuk setiap node, alih-alih menulis string prompt manual berulang (lihat `prompts.py`)
- LCEL (`prompt | llm`) — menyusun chain sederhana di setiap node

### 2. LangGraph
Digunakan sebagai **kerangka orkestrasi alur kerja**:
- `StateGraph` & `TypedDict` — mendefinisikan state yang dibawa antar node (lihat `graph.py`)
- `add_conditional_edges` — percabangan alur (info cukup/tidak, self-check lolos/gagal)
- Loop otomatis — node `self_check` dapat mengembalikan alur ke `generate_rekomendasi` jika jawaban belum memenuhi kriteria

### 3. LangSmith
Digunakan sebagai **alat tracing & monitoring**:
- Diaktifkan otomatis melalui environment variable di `config.py`
- Setiap kali graph dijalankan (`skincare_graph.invoke(...)`), seluruh proses (input/output tiap node, durasi, token usage) otomatis tercatat ke dashboard LangSmith tanpa kode tambahan
- Dashboard dapat diakses di [smith.langchain.com](https://smith.langchain.com) untuk melihat detail eksekusi tiap node dalam graph

---

## 📁 Struktur Project

```
ai-skincare-consultant/
├── app.py              # Antarmuka chat (Streamlit)
├── graph.py             # Definisi LangGraph: state, node, conditional edges
├── prompts.py            # Kumpulan prompt template (LangChain)
├── config.py              # Load API key & aktivasi LangSmith tracing
├── test_graph.py           # Unit test logika graph (menggunakan mock LLM)
├── requirements.txt
├── .env.example            # Template environment variable
├── .gitignore
└── README.md
```

---

## 🚀 Cara Instalasi & Menjalankan

### 1. Clone repository

```bash
git clone https://github.com/USERNAME/ai-skincare-consultant.git
cd ai-skincare-consultant
```

### 2. Buat virtual environment (opsional tapi disarankan)

```bash
python -m venv venv
source venv/bin/activate      # Mac/Linux
venv\Scripts\activate         # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Siapkan API Key

Salin `.env.example` menjadi `.env`:

```bash
cp .env.example .env
```

Lalu isi `.env` dengan API key milikmu:

- **Gemini API Key**: ambil gratis di [Google AI Studio](https://aistudio.google.com/apikey)
- **LangSmith API Key**: ambil gratis di [smith.langchain.com](https://smith.langchain.com) → Settings → API Keys

```env
GOOGLE_API_KEY=isi_dengan_api_key_gemini
LANGSMITH_API_KEY=isi_dengan_api_key_langsmith
LANGSMITH_TRACING=true
LANGSMITH_PROJECT=ai-skincare-consultant
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
```

### 5. Jalankan aplikasi

```bash
streamlit run app.py
```

Aplikasi akan terbuka otomatis di browser pada `http://localhost:8501`.

---

## 🔍 Cara Kerja Detail

1. User menuliskan cerita kondisi kulitnya di chat (contoh: *"kulit saya berminyak dan sering berjerawat di dahi"*)
2. Node `classifier` menganalisis cerita tersebut, menghasilkan jenis kulit yang terdeteksi dan status kelengkapan informasi
3. **Jika informasi belum cukup** → node `tanya_detail` akan membuat pertanyaan lanjutan secara otomatis (misalnya menanyakan usia atau riwayat alergi), dan chatbot menunggu jawaban user selanjutnya
4. **Jika informasi sudah cukup** → node `generate_rekomendasi` menyusun rutinitas skincare pagi & malam
5. Node `self_check` memvalidasi jawaban tersebut — mengecek apakah ada klaim medis berlebihan (misalnya kata "menyembuhkan", "dijamin sembuh")
6. **Jika validasi gagal** → graph otomatis mengulang ke node `generate_rekomendasi` untuk menyusun ulang jawaban (maksimal 2 kali percobaan untuk mencegah infinite loop)
7. **Jika validasi lolos** → jawaban final ditampilkan ke user

Seluruh proses ini (langkah 2–7) otomatis tercatat sebagai satu *trace* di LangSmith.

---

## 💬 Contoh Penggunaan

**Input user:**
> "kulit saya berminyak dan gampang berjerawat di area T-zone"

**Output sistem (setelah melalui classifier → generate → self-check):**
> **Pagi:** Cuci muka dengan facial wash khusus kulit berminyak, gunakan toner bebas alkohol, lanjutkan dengan moisturizer ringan (oil-free), tutup dengan sunscreen.
>
> **Malam:** Double cleansing, gunakan serum dengan niacinamide untuk membantu mengontrol minyak, akhiri dengan moisturizer.
>
> **Catatan:** Hindari produk berbahan dasar minyak berat (heavy oils). Jika jerawat semakin parah atau meradang, sebaiknya konsultasi ke dokter kulit.

---

## ✅ Pengujian

Logika percabangan dan loop pada graph diuji tanpa memerlukan API key asli
menggunakan teknik *mocking* pada `test_graph.py`:

```bash
python test_graph.py
```

Tiga skenario yang diuji:
1. Informasi user lengkap → langsung lolos self-check
2. Informasi user belum lengkap → graph berhenti di node `tanya_detail`
3. Self-check gagal di percobaan pertama → graph otomatis mengulang `generate_rekomendasi`

---

## 🛠️ Teknologi yang Digunakan

- [LangChain](https://python.langchain.com/) — integrasi LLM & prompt template
- [LangGraph](https://langchain-ai.github.io/langgraph/) — orkestrasi alur kerja multi-node
- [LangSmith](https://smith.langchain.com/) — tracing & monitoring
- [Google Gemini 2.5 Flash](https://ai.google.dev/) — Large Language Model
- [Streamlit](https://streamlit.io/) — antarmuka chat
- Python 3.10+

---

## 📄 Lisensi

Project ini dibuat untuk keperluan tugas akademik.
