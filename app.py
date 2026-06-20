"""
app.py
------
Antarmuka chat berbasis Streamlit untuk AI Skincare Consultant.

File ini bertugas:
- Menampilkan UI chat
- Menyimpan riwayat percakapan di session_state
- Memanggil graph (graph.py) setiap kali user mengirim pesan
- Menampilkan jawaban: bisa berupa pertanyaan lanjutan (jika info kurang)
  atau rekomendasi final (setelah lolos self-check)

Jalankan dengan:
    streamlit run app.py
"""
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import streamlit as st
from graph import skincare_graph
import streamlit as st
from graph import skincare_graph

st.set_page_config(
    page_title="AI Skincare Consultant",
    page_icon="🧴",
    layout="centered",
)

# Load custom CSS
with open("style.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

st.title("🧴 AI Skincare Consultant")
st.caption(
    "Chatbot konsultasi skincare berbasis LangChain + LangGraph + Gemini 2.5 Flash. "
    "Ceritakan kondisi kulitmu, dan AI akan memberi rekomendasi rutinitas perawatan umum."
)

st.info(
    "⚠️ Catatan: AI ini hanya memberi rekomendasi **umum** (bukan diagnosis medis). "
    "Untuk masalah kulit yang serius, tetap konsultasikan ke dokter kulit.",
    icon="ℹ️",
)

# ============================================================
# INISIALISASI SESSION STATE
# ============================================================
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of {"role": ..., "content": ...}

if "akumulasi_input" not in st.session_state:
    # Menyimpan gabungan cerita user (termasuk jawaban atas pertanyaan lanjutan)
    st.session_state.akumulasi_input = ""

if "menunggu_detail" not in st.session_state:
    st.session_state.menunggu_detail = False


# ============================================================
# TAMPILKAN RIWAYAT CHAT
# ============================================================
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# ============================================================
# INPUT USER
# ============================================================
user_message = st.chat_input("Ceritakan kondisi kulitmu di sini...")

if user_message:
    # Tampilkan pesan user di chat
    st.session_state.chat_history.append({"role": "user", "content": user_message})
    with st.chat_message("user"):
        st.markdown(user_message)

    # Gabungkan dengan input sebelumnya (kalau ini jawaban dari pertanyaan lanjutan)
    if st.session_state.akumulasi_input:
        st.session_state.akumulasi_input += f"\n{user_message}"
    else:
        st.session_state.akumulasi_input = user_message

    # Siapkan state awal untuk dikirim ke graph
    initial_state = {
        "user_input": st.session_state.akumulasi_input,
        "jenis_kulit": None,
        "info_cukup": False,
        "pertanyaan_lanjutan": None,
        "jawaban_sementara": None,
        "jawaban_final": None,
        "jumlah_percobaan": 0,
        "status": "",
    }

    with st.chat_message("assistant"):
        with st.spinner(""):
            # Memanggil graph LangGraph - inilah titik utama "AI" bekerja.
            # Setiap pemanggilan .invoke() ini otomatis tercatat di LangSmith.
            result_state = skincare_graph.invoke(initial_state)

        if result_state["status"] == "butuh_info":
            # Graph berhenti di node tanya_detail -> tampilkan pertanyaan lanjutan
            jawaban = result_state["pertanyaan_lanjutan"]
            st.session_state.menunggu_detail = True
        else:
            # Graph sampai ke jawaban final yang sudah lolos self-check
            jawaban = result_state["jawaban_final"]
            st.session_state.menunggu_detail = False
            # Reset akumulasi input untuk sesi konsultasi baru setelah selesai
            st.session_state.akumulasi_input = ""

        st.markdown(jawaban)

    st.session_state.chat_history.append({"role": "assistant", "content": jawaban})


# ============================================================
# SIDEBAR INFORMASI (opsional, membantu saat demo video)
# ============================================================
with st.sidebar:
    st.header("Tentang Project")
    st.markdown(
        """
        **Stack yang dipakai:**
        - 🦜 LangChain - prompt template & koneksi ke Gemini
        - 🕸️ LangGraph - alur kerja multi-node dengan percabangan
        - 🔍 LangSmith - tracing & monitoring tiap pemanggilan
        - ✨ Gemini 2.5 Flash - LLM
        - 🎈 Streamlit - antarmuka chat

        **Alur kerja:**
        1. Classifier mendeteksi jenis kulit & cek kelengkapan info
        2. Jika belum lengkap → tanya detail tambahan
        3. Jika lengkap → generate rekomendasi
        4. Self-check memvalidasi jawaban sebelum ditampilkan
        """
    )
    if st.button("🔄 Mulai Konsultasi Baru"):
        st.session_state.chat_history = []
        st.session_state.akumulasi_input = ""
        st.session_state.menunggu_detail = False
        st.rerun()
