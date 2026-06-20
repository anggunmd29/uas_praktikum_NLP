"""
config.py
----------
File ini bertugas:
1. Membaca API key dari file .env
2. Mengaktifkan LangSmith tracing secara otomatis

Dengan mengaktifkan LangSmith di sini, SETIAP pemanggilan LangChain/LangGraph
di seluruh project ini akan otomatis tercatat (ter-trace) ke dashboard LangSmith,
tanpa perlu kode tambahan di tempat lain.
"""

import os
from dotenv import load_dotenv

# Membaca file .env dan memasukkan isinya ke environment variable Python
load_dotenv()

# --- Validasi API Key Gemini ---
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY or GOOGLE_API_KEY == "isi_api_key_gemini_kamu_disini":
    raise ValueError(
        "GOOGLE_API_KEY belum diisi. "
        "Buka file .env dan isi dengan API key dari https://aistudio.google.com/apikey"
    )

# --- Validasi & Setup LangSmith ---
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")
if not LANGSMITH_API_KEY or LANGSMITH_API_KEY == "isi_api_key_langsmith_kamu_disini":
    raise ValueError(
        "LANGSMITH_API_KEY belum diisi. "
        "Buka file .env dan isi dengan API key dari https://smith.langchain.com"
    )

# LangChain & LangGraph akan otomatis membaca environment variable berikut
# ini untuk mengaktifkan tracing ke LangSmith. Tidak perlu kode tambahan
# di file lain - cukup pastikan config.py di-import paling awal.
os.environ["LANGSMITH_TRACING"] = os.getenv("LANGSMITH_TRACING", "true")
os.environ["LANGSMITH_API_KEY"] = LANGSMITH_API_KEY
os.environ["LANGSMITH_PROJECT"] = os.getenv("LANGSMITH_PROJECT", "ai-skincare-consultant")
os.environ["LANGSMITH_ENDPOINT"] = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")

# Nama model Gemini yang dipakai di seluruh project
GEMINI_MODEL_NAME = "gemini-2.5-flash"
