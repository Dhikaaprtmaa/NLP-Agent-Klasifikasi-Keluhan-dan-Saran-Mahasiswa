# NLP Agent — Klasifikasi Keluhan dan Saran Mahasiswa

Implementasi web aplikasi berbasis **Streamlit** dan **Pre-trained Zero-Shot Transformer** (`MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`) untuk Asesmen CPMK0503 (UAS).

## Struktur File
- `app.py` — Antarmuka web Streamlit (analisis tunggal & batch CSV).
- `student_feedback_agent.py` — Modul utama NLP Agent (klasifikasi, prioritas, routing unit, dan balasan).
- `intents.json` — Basis pengetahuan intent & template respon otomatis.
- `requirements.txt` — Daftar dependensi Python untuk deployment.

## Menjalankan di Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud
1. Push semua file di folder ini ke repository GitHub publik.
2. Buka [share.streamlit.io](https://share.streamlit.io/) dan login dengan akun GitHub.
3. Klik **Create app** / **New app**.
4. Pilih repository, branch (`main`), dan main file path: `app.py`.
5. Klik **Deploy!** dan tunggu proses instalasi selesai.
