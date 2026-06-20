"""
test_graph.py
-------------
Script ini menguji LOGIKA graph (percabangan & loop) menggunakan LLM palsu
(mock), sehingga bisa dijalankan tanpa API key asli dan tanpa biaya API call.

Ini berguna untuk membuktikan bahwa struktur LangGraph (conditional edges
dan loop self-check) bekerja dengan benar sebelum dites dengan Gemini asli.

Jalankan dengan:
    python test_graph.py
"""

from unittest.mock import patch, MagicMock


def base_state(user_input: str) -> dict:
    return {
        "user_input": user_input,
        "jenis_kulit": None,
        "info_cukup": False,
        "pertanyaan_lanjutan": None,
        "jawaban_sementara": None,
        "jawaban_final": None,
        "jumlah_percobaan": 0,
        "status": "",
    }


def test_skenario_info_lengkap():
    """Skenario 1: info user sudah lengkap -> langsung lolos self-check."""
    mock_responses = [
        MagicMock(content="JENIS_KULIT: berminyak dan berjerawat\nINFO_CUKUP: YA"),
        MagicMock(content="Pagi: cuci muka, toner, moisturizer ringan, sunscreen."),
        MagicMock(content="STATUS: LOLOS\nALASAN: tidak ada masalah"),
    ]
    with patch("langchain_google_genai.ChatGoogleGenerativeAI.invoke", side_effect=mock_responses):
        from graph import build_graph
        result = build_graph().invoke(
            base_state("kulit saya berminyak dan sering berjerawat di dahi")
        )

    assert result["status"] == "selesai"
    assert result["jawaban_final"] is not None
    print("[PASS] test_skenario_info_lengkap")


def test_skenario_info_belum_lengkap():
    """Skenario 2: info user belum lengkap -> graph berhenti di tanya_detail."""
    mock_responses = [
        MagicMock(content="JENIS_KULIT: belum jelas\nINFO_CUKUP: TIDAK"),
        MagicMock(content="Apakah kulitmu cenderung berminyak, kering, atau kombinasi?"),
    ]
    with patch("langchain_google_genai.ChatGoogleGenerativeAI.invoke", side_effect=mock_responses):
        from graph import build_graph
        result = build_graph().invoke(base_state("kulit saya kurang bagus"))

    assert result["status"] == "butuh_info"
    assert result["pertanyaan_lanjutan"] is not None
    assert result["jawaban_final"] is None
    print("[PASS] test_skenario_info_belum_lengkap")


def test_skenario_self_check_gagal_lalu_retry():
    """Skenario 3: self-check gagal sekali (klaim medis berlebihan),
    graph otomatis mengulang generate_rekomendasi, lalu lolos."""
    mock_responses = [
        MagicMock(content="JENIS_KULIT: acne parah\nINFO_CUKUP: YA"),
        MagicMock(content="Obat ini akan MENYEMBUHKAN jerawatmu secara permanen."),
        MagicMock(content="STATUS: GAGAL\nALASAN: ada klaim medis berlebihan"),
        MagicMock(content="Pagi: cleanser lembut, moisturizer, sunscreen. Konsultasikan ke dokter kulit untuk acne parah."),
        MagicMock(content="STATUS: LOLOS\nALASAN: tidak ada masalah"),
    ]
    with patch("langchain_google_genai.ChatGoogleGenerativeAI.invoke", side_effect=mock_responses):
        from graph import build_graph
        result = build_graph().invoke(
            base_state("kulit saya berjerawat sangat parah dan meradang")
        )

    assert result["status"] == "selesai"
    assert result["jumlah_percobaan"] == 2, "Harus mencoba generate_rekomendasi 2 kali"
    assert "MENYEMBUHKAN" not in result["jawaban_final"]
    print("[PASS] test_skenario_self_check_gagal_lalu_retry")


if __name__ == "__main__":
    print("Menjalankan test logika graph (LLM di-mock, tidak perlu API key asli)...\n")
    test_skenario_info_lengkap()
    test_skenario_info_belum_lengkap()
    test_skenario_self_check_gagal_lalu_retry()
    print("\nSemua test berhasil! Struktur LangGraph (percabangan & loop) terbukti benar.")
