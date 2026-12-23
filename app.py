import pandas as pd
import streamlit as st
from student_feedback_agent import StudentFeedbackNLPAgent

st.set_page_config(
    page_title="NLP Agent — Keluhan & Saran Mahasiswa",
    page_icon="🎓",
    layout="wide",
)

# Custom subtle minimalist styling
st.markdown(
    """
    <style>
    .main-title {
        font-size: 2rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        color: #666;
        font-size: 0.95rem;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        border: 1px solid #e0e0e0;
        border-radius: 8px;
        padding: 1rem;
        background-color: #fafafa;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Memuat model pre-trained Transformer (mDeBERTa-v3)...")
def load_agent():
    return StudentFeedbackNLPAgent(
        model_name="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
        intents_path="intents.json",
        device=-1,
    )


st.markdown('<div class="main-title">NLP Agent: Klasifikasi Keluhan & Saran Mahasiswa</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title"> Pre-trained Zero-Shot Transformer + Routing Unit Otomatis</div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Tentang Sistem")
    st.write(
        "Aplikasi ini mengklasifikasikan aspirasi mahasiswa ke dalam 4 kategori "
        "(**Fasilitas**, **Akademik**, **Administrasi**, **Saran Umum**), menentukan "
        "tingkat prioritas, dan mengarahkan laporan ke unit terkait."
    )
    st.divider()
    st.subheader("Contoh Pesan Uji")
    examples = [
        "AC di ruang kelas lantai 3 mati dan panas sekali saat kuliah.",
        "Jadwal KRS bentrok antara mata kuliah wajib dan pilihan.",
        "Portal SIAKAD error saat mau bayar UKT mendekati deadline.",
        "Mohon tambahkan variasi menu sehat di kantin serta kursi taman.",
    ]
    selected_example = st.selectbox("Pilih contoh:", ["-- Kosongkan --"] + examples)

agent = load_agent()

tab1, tab2 = st.tabs(["Analisis Tunggal", "Batch CSV / Banyak Pesan"])

with tab1:
    default_text = "" if selected_example == "-- Kosongkan --" else selected_example
    user_input = st.text_area(
        "Masukkan keluhan atau saran mahasiswa:",
        value=default_text,
        height=120,
        placeholder="Contoh: Wi-Fi di perpustakaan lambat dan sering putus saat ujian...",
    )

    if st.button("Klasifikasikan", type="primary", use_container_width=False):
        if not user_input.strip():
            st.warning("Silakan masukkan teks pesan terlebih dahulu.")
        else:
            with st.spinner("Menganalisis pesan..."):
                result = agent.classify(user_input.strip())

            col1, col2, col3 = st.columns(3)
            col1.metric("Kategori", result["prediksi_kategori"])
            col2.metric("Confidence", f"{result['confidence'] * 100:.2f}%")
            col3.metric("Prioritas", result["prioritas"])

            st.info(f"**Unit Tujuan:** {result['unit_tujuan']}")
            st.success(f"**Respon Agent:** {result['respon_agent']}")

            st.subheader("Distribusi Skor Kategori")
            score_df = pd.DataFrame(
                list(result["all_scores"].items()), columns=["Kategori", "Skor"]
            ).sort_values("Skor", ascending=False)
            st.bar_chart(score_df.set_index("Kategori"))

with tab2:
    st.write("Masukkan beberapa pesan (satu pesan per baris) atau unggah file `.csv` dengan kolom `teks_pesan`.")
    uploaded = st.file_uploader("Unggah CSV (opsional)", type=["csv"])
    batch_text = st.text_area(
        "Atau ketik banyak pesan (1 baris = 1 pesan):",
        height=150,
        placeholder="AC ruang 201 rusak\nNilai UTS belum keluar di portal\nMohon tambah kursi di taman kampus",
    )

    if st.button("Proses Batch"):
        messages = []
        if uploaded is not None:
            df_in = pd.read_csv(uploaded)
            if "teks_pesan" in df_in.columns:
                messages = df_in["teks_pesan"].dropna().astype(str).tolist()
            else:
                st.error("File CSV harus memiliki kolom bernama `teks_pesan`.")
        elif batch_text.strip():
            messages = [line.strip() for line in batch_text.splitlines() if line.strip()]

        if messages:
            with st.spinner(f"Memproses {len(messages)} pesan..."):
                df_out = agent.batch_classify(messages)
            cols_show = ["teks_pesan", "prediksi_kategori", "confidence", "prioritas", "unit_tujuan", "respon_agent"]
            st.dataframe(df_out[cols_show], use_container_width=True)
            csv_bytes = df_out[cols_show].to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Unduh Hasil CSV",
                data=csv_bytes,
                file_name="hasil_klasifikasi_uas.csv",
                mime="text/csv",
            )
        elif uploaded is None:
            st.warning("Masukkan minimal satu pesan atau unggah file CSV.")
