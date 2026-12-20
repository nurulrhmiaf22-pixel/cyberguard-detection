import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from pathlib import Path

# =========================================================
# 1. KONFIGURASI HALAMAN
# =========================================================
st.set_page_config(
    page_title="CyberGuard | Deteksi Cyberbullying",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = Path(__file__).resolve().parent / "model_indobert_cyberbullying"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================================================
# 2. CUSTOM CSS — MODERN, CLEAN, RESPONSIVE
# =========================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --navy: #142B4A;
    --blue: #3867E8;
    --blue-light: #EEF3FF;
    --text: #243247;
    --muted: #718096;
    --line: #E5EAF2;
    --surface: #FFFFFF;
}

.stApp {
    background: linear-gradient(180deg, #F5F8FF 0%, #F8FAFC 42%, #F4F7FB 100%);
    font-family: 'Inter', sans-serif;
    color: var(--text);
}
.block-container {
    max-width: 1180px;
    padding-top: 2rem;
    padding-bottom: 2.5rem;
}
header { background: transparent !important; }
[data-testid="stSidebar"] {
    background: #142B4A;
    border-right: 1px solid rgba(255,255,255,.08);
}
[data-testid="stSidebar"] * { color: #EAF0FF !important; }
[data-testid="stSidebar"] .stButton button {
    background: rgba(255,255,255,.12);
    border: 1px solid rgba(255,255,255,.2);
    color: white;
}
.hero {
    padding: 30px 34px;
    border-radius: 24px;
    background: linear-gradient(120deg, #142B4A 0%, #234B86 58%, #3867E8 100%);
    color: white;
    box-shadow: 0 16px 38px rgba(30, 64, 130, .16);
    position: relative;
    overflow: hidden;
}
.hero h1 {
    color: white !important;
    font-size: 2.25rem;
    font-weight: 800;
    letter-spacing: -1px;
    margin: 8px 0 10px 0;
}
.hero p {
    color: #E1E9FF;
    font-size: 1rem;
    line-height: 1.7;
    max-width: 720px;
    margin-bottom: 0;
}
.hero-pill {
    display: inline-block;
    background: rgba(255,255,255,.14);
    border: 1px solid rgba(255,255,255,.24);
    color: #F4F7FF;
    border-radius: 999px;
    padding: 6px 12px;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: .4px;
}
.section-heading {
    color: #142B4A;
    font-size: 1.35rem;
    font-weight: 800;
    letter-spacing: -.35px;
    margin: 8px 0 5px 0;
}
.section-subtitle {
    color: #718096;
    font-size: .92rem;
    margin-bottom: 18px;
}
.feature-card {
    background: white;
    border: 1px solid #E5EAF2;
    border-radius: 18px;
    padding: 19px 20px;
    box-shadow: 0 5px 18px rgba(20,43,74,.035);
    height: 100%;
}
.feature-icon {
    font-size: 25px;
    margin-bottom: 8px;
}
.feature-title {
    font-weight: 800;
    color: #142B4A;
    font-size: 1rem;
    margin-bottom: 5px;
}
.feature-desc {
    color: #718096;
    font-size: .85rem;
    line-height: 1.6;
}
div[data-testid="stTextArea"] textarea {
    background: #FFFFFF;
    border: 1px solid #D9E2EF;
    border-radius: 15px;
    color: #243247;
    font-size: 15px;
    line-height: 1.65;
    padding: 15px;
}
div[data-testid="stTextArea"] textarea:focus {
    border-color: #3867E8;
    box-shadow: 0 0 0 3px rgba(56,103,232,.10);
}
.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #3867E8, #2852C8);
    color: white;
    border: none;
    border-radius: 12px;
    min-height: 48px;
    font-weight: 800;
    box-shadow: 0 8px 18px rgba(56,103,232,.20);
    transition: .2s ease;
}
.stButton > button[kind="primary"]:hover {
    background: linear-gradient(90deg, #2D57D0, #1E43AC);
    transform: translateY(-1px);
}
div[data-testid="stMetric"] {
    background: #F7F9FF;
    border: 1px solid #E5EAF2;
    border-radius: 15px;
    padding: 15px 17px;
}
div[data-testid="stMetric"] label { color: #718096 !important; }
div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #142B4A;
    font-weight: 800;
}
.result-panel {
    background: white;
    border: 1px solid #E5EAF2;
    border-radius: 20px;
    padding: 24px;
    box-shadow: 0 8px 25px rgba(20,43,74,.045);
}
.result-label {
    color: #718096;
    font-size: .8rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1px;
}
.result-category {
    color: #142B4A;
    font-size: 1.7rem;
    font-weight: 800;
    margin: 5px 0 10px 0;
}
.footer {
    color: #8A97AA;
    text-align: center;
    font-size: 12px;
    padding: 22px 0 5px 0;
}
hr { border-color: #E5EAF2 !important; }
</style>
""", unsafe_allow_html=True)

# =========================================================
# 3. SIDEBAR
# =========================================================
with st.sidebar:
    st.markdown("""
    <div style="padding: 12px 2px 20px 2px;">
        <div style="font-size:34px;">🛡️</div>
        <div style="font-size:22px;font-weight:800;letter-spacing:-.5px;">CyberGuard</div>
        <div style="font-size:12px;color:#B8C9ED !important;margin-top:4px;">
            Indonesian Cyberbullying Classifier
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("### 🧭 Navigasi")
    st.markdown("**Analisis komentar**")
    st.markdown("**Kategori cyberbullying**")
    st.markdown("---")
    st.markdown("### ℹ️ Tentang aplikasi")
    st.markdown(
        "CyberGuard merupakan aplikasi identifikasi kategori cyberbullying "
        "pada teks berbahasa Indonesia menggunakan model *fine-tuned IndoBERT*."
    )
    st.markdown("---")
    st.caption("Model: Fine-Tuned IndoBERT")
    st.caption(f"Perangkat inferensi: {'GPU (CUDA)' if torch.cuda.is_available() else 'CPU'}")

# =========================================================
# 4. HERO HEADER
# =========================================================
st.markdown("""
<div class="hero">
    <span class="hero-pill">AI-POWERED TEXT ANALYSIS</span>
    <h1>Kenali Cyberbullying<br>Sejak dari Kata-kata.</h1>
    <p>
        Analisis komentar berbahasa Indonesia untuk mengidentifikasi kategori
        cyberbullying menggunakan model Fine-Tuned IndoBERT.
        Masukkan teks, jalankan analisis, dan lihat hasil prediksi model.
    </p>
</div>
""", unsafe_allow_html=True)

st.write("")
c1, c2, c3 = st.columns(3)
with c1:
    st.markdown("""<div class="feature-card"><div class="feature-icon">🧠</div>
    <div class="feature-title">Model IndoBERT</div><div class="feature-desc">
    Memanfaatkan model bahasa yang telah di-fine-tuning untuk klasifikasi teks Indonesia.</div></div>""",
    unsafe_allow_html=True)
with c2:
    st.markdown("""<div class="feature-card"><div class="feature-icon">🎯</div>
    <div class="feature-title">4 Kategori</div><div class="feature-desc">
    Prediksi mencakup Cyberstalking, Denigration, Exclusion, dan Harassment.</div></div>""",
    unsafe_allow_html=True)
with c3:
    st.markdown("""<div class="feature-card"><div class="feature-icon">📊</div>
    <div class="feature-title">Probabilitas Prediksi</div><div class="feature-desc">
    Menampilkan tingkat keyakinan dan distribusi probabilitas keluaran model.</div></div>""",
    unsafe_allow_html=True)

st.write("")
st.markdown('<div class="section-heading">🔎 Analisis Komentar</div>', unsafe_allow_html=True)
st.markdown('<div class="section-subtitle">Masukkan komentar yang ingin dianalisis. Gunakan teks sesuai konteks yang ingin diperiksa.</div>', unsafe_allow_html=True)

# =========================================================
# 5. MODEL LOADER
# =========================================================
@st.cache_resource

@st.cache_resource
def load_model():
    model_name = "nunuuu/model"

    tokenizer = AutoTokenizer.from_pretrained(
        model_name
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name
    )

    model.to(device)
    model.eval()

    return tokenizer, model


# =========================================================
# 6. PREDIKSI — KATEGORI DIPERTAHANKAN SESUAI MODEL
# =========================================================
LABEL_KATEGORI = {
    0: "Cyberstalking",
    1: "Denigration",
    2: "Exclusion",
    3: "Harassment",
}

DESKRIPSI = {
    "Cyberstalking": "Perilaku menguntit, memantau, atau mengawasi seseorang secara berulang melalui media digital.",
    "Denigration": "Perilaku menyebarkan informasi buruk atau merendahkan reputasi seseorang.",
    "Exclusion": "Perilaku mengucilkan atau sengaja mengeluarkan seseorang dari kelompok atau interaksi digital.",
    "Harassment": "Perilaku mengirimkan pesan atau komentar menyerang, menghina, atau mengganggu seseorang.",
}

def prediksi_cyberbullying(teks, tokenizer, model):
    inputs = tokenizer(
        teks,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128,
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    probabilitas = torch.softmax(outputs.logits, dim=1)[0]
    id_prediksi = torch.argmax(probabilitas).item()
    hasil = LABEL_KATEGORI[id_prediksi]
    confidence = probabilitas[id_prediksi].item()
    semua_probabilitas = {
        LABEL_KATEGORI[i]: probabilitas[i].item() for i in range(4)
    }
    return hasil, confidence, semua_probabilitas

# =========================================================
# 7. INPUT DAN TOMBOL ANALISIS
# =========================================================
teks = st.text_area(
    "Teks komentar",
    placeholder="Contoh: Kamu selalu mengejek dan merendahkan orang lain...",
    height=170,
    label_visibility="collapsed",
)

col_hint, col_count = st.columns([3, 1])
with col_hint:
    st.caption("💡 Tips: masukkan teks komentar secara utuh agar konteks lebih mudah dianalisis.")
with col_count:
    st.caption(f"Jumlah karakter: {len(teks)}")

analisis = st.button("✨  ANALISIS KOMENTAR", type="primary", use_container_width=True)

# =========================================================
# 8. HASIL ANALISIS
# =========================================================
if analisis:
    if not teks.strip():
        st.warning("Silakan masukkan komentar terlebih dahulu.")
    else:
        try:
            with st.spinner("Model IndoBERT sedang menganalisis teks..."):
                tokenizer, model = load_model()
                hasil, confidence, semua_probabilitas = prediksi_cyberbullying(
                    teks, tokenizer, model
                )

            st.write("")
            st.markdown('<div class="section-heading">📌 Hasil Analisis</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-subtitle">Berikut merupakan hasil prediksi dari model terhadap teks yang dimasukkan.</div>', unsafe_allow_html=True)

            st.markdown('<div class="result-panel">', unsafe_allow_html=True)
            st.markdown('<div class="result-label">Kategori terprediksi</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="result-category">{hasil}</div>', unsafe_allow_html=True)
            st.write(DESKRIPSI[hasil])
            st.write("")
            metric_col1, metric_col2 = st.columns(2)
            with metric_col1:
                st.metric("Keyakinan model", f"{confidence * 100:.2f}%")
            with metric_col2:
                st.metric("Kategori dianalisis", "4 kategori")
            st.markdown("</div>", unsafe_allow_html=True)

            st.write("")
            st.markdown("#### 📊 Distribusi Probabilitas")
            st.caption("Nilai persentase menunjukkan probabilitas keluaran model pada masing-masing kategori.")
            for label, nilai in sorted(semua_probabilitas.items(), key=lambda x: x[1], reverse=True):
                left, right = st.columns([4, 1])
                with left:
                    st.markdown(f"**{label}**")
                    st.progress(float(nilai))
                with right:
                    st.markdown(f"<div style='text-align:right;font-weight:800;color:#142B4A;padding-top:4px'>{nilai * 100:.2f}%</div>", unsafe_allow_html=True)

            with st.expander("Lihat teks yang dianalisis"):
                st.info(teks)

            st.warning(
                "Catatan: hasil merupakan prediksi berdasarkan pola yang dipelajari "
                "model saat fine-tuning. Prediksi ini bukan kepastian atau penilaian "
                "final bahwa suatu komentar merupakan tindakan cyberbullying. "
                "Konteks percakapan tetap perlu dipertimbangkan."
            )
        except Exception as e:
            st.error(f"Terjadi kesalahan saat analisis: {e}")

# =========================================================
# 9. KARTU INFORMASI KATEGORI
# =========================================================
st.write("")
st.markdown("---")
st.markdown('<div class="section-heading">📚 Kategori Cyberbullying</div>', unsafe_allow_html=True)
st.markdown('<div class="section-subtitle">Empat kategori yang digunakan pada model klasifikasi ini.</div>', unsafe_allow_html=True)

cat1, cat2 = st.columns(2)
with cat1:
    st.markdown(f"""<div class="feature-card">
    <div class="feature-icon">👁️</div><div class="feature-title">Cyberstalking</div>
    <div class="feature-desc">{DESKRIPSI["Cyberstalking"]}</div></div>""", unsafe_allow_html=True)
    st.write("")
    st.markdown(f"""<div class="feature-card">
    <div class="feature-icon">🗣️</div><div class="feature-title">Denigration</div>
    <div class="feature-desc">{DESKRIPSI["Denigration"]}</div></div>""", unsafe_allow_html=True)
with cat2:
    st.markdown(f"""<div class="feature-card">
    <div class="feature-icon">🚪</div><div class="feature-title">Exclusion</div>
    <div class="feature-desc">{DESKRIPSI["Exclusion"]}</div></div>""", unsafe_allow_html=True)
    st.write("")
    st.markdown(f"""<div class="feature-card">
    <div class="feature-icon">💬</div><div class="feature-title">Harassment</div>
    <div class="feature-desc">{DESKRIPSI["Harassment"]}</div></div>""", unsafe_allow_html=True)

# =========================================================
# 10. FOOTER
# =========================================================
st.markdown("""
<div class="footer">
    <b>CyberGuard</b> · Sistem Identifikasi Cyberbullying Berbasis Fine-Tuned IndoBERT<br>
    Aplikasi penelitian skripsi · Gunakan hasil secara bijak dan dengan mempertimbangkan konteks.
</div>
""", unsafe_allow_html=True)
