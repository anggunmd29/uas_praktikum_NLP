"""
graph.py
--------
File ini adalah INTI dari penggunaan LANGGRAPH dan LANGCHAIN bersama-sama.

Struktur alur (lihat diagram yang sudah dibuat sebelumnya):

    Input user
        |
        v
    [classifier] --(belum lengkap)--> [tanya_detail] --> (kembali ke classifier)
        |
        (lengkap)
        v
    [generate_rekomendasi]
        |
        v
    [self_check] --(gagal)--> kembali ke [generate_rekomendasi]
        |
        (lolos)
        v
    Jawaban final

Konsep LangGraph yang dipakai:
- StateGraph     : kerangka utama graph
- TypedDict       : skema "state" yang dibawa berpindah antar node
- add_node        : mendaftarkan setiap langkah sebagai node
- add_edge        : menghubungkan node secara langsung
- add_conditional_edges : PERCABANGAN - inti dari LangGraph, menentukan node
                          mana yang dituju selanjutnya berdasarkan isi state
"""

import config  # noqa: F401  (import lebih dulu agar LangSmith tracing otomatis aktif)

from typing import TypedDict, Optional
from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI

from prompts import (
    classifier_prompt,
    ask_detail_prompt,
    recommendation_prompt,
    self_check_prompt,
)

# ============================================================
# SETUP LLM (LANGCHAIN)
# ============================================================
# Satu instance LLM dipakai berulang oleh semua node.
# Ini adalah bagian LANGCHAIN: ChatGoogleGenerativeAI adalah wrapper
# LangChain untuk memanggil Gemini API.

llm = ChatGoogleGenerativeAI(
    model="models/gemini-2.5-flash",
    temperature=0.4,
)


# ============================================================
# DEFINISI STATE
# ============================================================
# State adalah "memori bersama" yang dibawa dan diubah oleh setiap node
# selagi berjalan melalui graph.

class SkincareState(TypedDict):
    user_input: str            # input asli/akumulasi dari user
    jenis_kulit: Optional[str]  # hasil deteksi classifier
    info_cukup: bool            # apakah info sudah cukup untuk rekomendasi
    pertanyaan_lanjutan: Optional[str]  # pertanyaan balik jika info kurang
    jawaban_sementara: Optional[str]    # draft jawaban sebelum self-check
    jawaban_final: Optional[str]        # jawaban yang sudah lolos self-check
    jumlah_percobaan: int        # counter agar tidak infinite loop
    status: str                  # "butuh_info" | "selesai"


# ============================================================
# NODE 1: CLASSIFIER
# ============================================================
def node_classifier(state: SkincareState) -> SkincareState:
    """Mendeteksi jenis kulit/masalah dan cek kelengkapan info."""
    chain = classifier_prompt | llm
    result = chain.invoke({"user_input": state["user_input"]})
    text = result.content

    # Parsing output sederhana berbasis format yang sudah ditentukan di prompt
    jenis_kulit = "belum jelas"
    info_cukup = False
    for line in text.splitlines():
        if line.strip().startswith("JENIS_KULIT:"):
            jenis_kulit = line.split(":", 1)[1].strip()
        if line.strip().startswith("INFO_CUKUP:"):
            info_cukup = "YA" in line.upper()

    return {
        **state,
        "jenis_kulit": jenis_kulit,
        "info_cukup": info_cukup,
    }


# ============================================================
# NODE 2: TANYA DETAIL (dipanggil jika info belum cukup)
# ============================================================
def node_tanya_detail(state: SkincareState) -> SkincareState:
    """Membuat pertanyaan lanjutan ketika informasi dari user masih kurang."""
    chain = ask_detail_prompt | llm
    result = chain.invoke({"user_input": state["user_input"]})

    return {
        **state,
        "pertanyaan_lanjutan": result.content,
        "status": "butuh_info",
    }


# ============================================================
# NODE 3: GENERATE REKOMENDASI
# ============================================================
def node_generate_rekomendasi(state: SkincareState) -> SkincareState:
    """Menyusun rekomendasi rutinitas skincare berdasarkan info yang terkumpul."""
    chain = recommendation_prompt | llm
    result = chain.invoke({
        "jenis_kulit": state["jenis_kulit"],
        "user_input": state["user_input"],
    })

    return {
        **state,
        "jawaban_sementara": result.content,
        "jumlah_percobaan": state.get("jumlah_percobaan", 0) + 1,
    }


# ============================================================
# NODE 4: SELF-CHECK (reflection pattern)
# ============================================================
def node_self_check(state: SkincareState) -> SkincareState:
    """Mengecek ulang jawaban sebelum dikirim ke user."""
    chain = self_check_prompt | llm
    result = chain.invoke({"jawaban": state["jawaban_sementara"]})
    text = result.content

    status_lolos = "LOLOS" in text.upper()

    if status_lolos or state.get("jumlah_percobaan", 0) >= 2:
        # Lolos, ATAU sudah mencoba 2x (mencegah infinite loop) -> tetap diloloskan
        return {
            **state,
            "jawaban_final": state["jawaban_sementara"],
            "status": "selesai",
        }
    else:
        # Gagal self-check, dan masih ada kesempatan -> akan diulang oleh edge
        return {
            **state,
            "status": "ulangi",
        }


# ============================================================
# CONDITIONAL EDGE FUNCTIONS
# ============================================================
# Fungsi-fungsi ini menentukan "belok ke mana" setelah sebuah node selesai.
# Inilah bagian yang paling menunjukkan kekuatan LANGGRAPH dibanding
# LangChain biasa (yang umumnya linear / lurus saja).

def route_setelah_classifier(state: SkincareState) -> str:
    if state["info_cukup"]:
        return "generate_rekomendasi"
    return "tanya_detail"


def route_setelah_self_check(state: SkincareState) -> str:
    if state["status"] == "selesai":
        return "selesai"
    return "ulangi"


# ============================================================
# MEMBANGUN GRAPH
# ============================================================
def build_graph():
    workflow = StateGraph(SkincareState)

    # Mendaftarkan semua node
    workflow.add_node("classifier", node_classifier)
    workflow.add_node("tanya_detail", node_tanya_detail)
    workflow.add_node("generate_rekomendasi", node_generate_rekomendasi)
    workflow.add_node("self_check", node_self_check)

    # Titik masuk graph
    workflow.set_entry_point("classifier")

    # Percabangan setelah classifier: lengkap atau belum?
    workflow.add_conditional_edges(
        "classifier",
        route_setelah_classifier,
        {
            "generate_rekomendasi": "generate_rekomendasi",
            "tanya_detail": "tanya_detail",
        },
    )

    # Setelah tanya_detail, graph berhenti dulu menunggu jawaban baru dari user
    workflow.add_edge("tanya_detail", END)

    # Setelah generate rekomendasi, lanjut ke self-check
    workflow.add_edge("generate_rekomendasi", "self_check")

    # Percabangan setelah self-check: lolos (selesai) atau ulangi generate?
    workflow.add_conditional_edges(
        "self_check",
        route_setelah_self_check,
        {
            "selesai": END,
            "ulangi": "generate_rekomendasi",
        },
    )

    return workflow.compile()


# Instance graph yang sudah dikompilasi, siap dipakai oleh app.py
skincare_graph = build_graph()
