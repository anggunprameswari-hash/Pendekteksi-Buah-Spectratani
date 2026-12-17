"""
SpectraTani | Fruit Spectrum Analysis
Aplikasi analisis citra RGB dan klasifikasi tingkat kematangan buah
(KNN + pengolahan citra digital). Proyek Fisika Modern.

Jalankan:
    python -m streamlit run "spectratani buah app.py"

Catatan: bagian model Machine Learning dan pengolahan citra
(proses_gambar_array, latih_model, parameter KNN, rumus skor, batas kategori)
sama persis dengan versi sebelumnya. Revisi hanya pada tampilan,
input gambar, dan grafik RGB interaktif.
"""
import os
import cv2
import hashlib
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from sklearn.neighbors import KNeighborsClassifier

# =========================
# KONFIGURASI HALAMAN
# =========================
st.set_page_config(
    page_title="SpectraTani | Fruit Spectrum Analysis",
    page_icon="🍃",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def cari_folder_dataset():
    kandidat_nama = [
        "Dataset Tingkat Kematangan Pisang",
        "Dataset Tingkat Kematangan Buah",
        "dataset tingkat kematangan pisang",
        "dataset tingkat kematangan buah",
        "Dataset",
        "dataset"
    ]

    for nama in kandidat_nama:
        jalur = os.path.join(BASE_DIR, nama)
        if os.path.isdir(jalur):
            jalur_dalam = os.path.join(jalur, nama)
            if os.path.isdir(jalur_dalam):
                return jalur_dalam
            return jalur

    for item in os.listdir(BASE_DIR):
        jalur = os.path.join(BASE_DIR, item)
        if os.path.isdir(jalur) and "dataset" in item.lower():
            return jalur

    return None

DATASET_DIR = cari_folder_dataset()

# =========================
# KONFIGURASI MODEL
# TIDAK DIUBAH
# =========================
IMG_SIZE = (128, 128)
JUMLAH_TETANGGA_K = 5

BATAS_AMAN_PESTISIDA = 2.0
BATAS_WASPADA_PESTISIDA = 5.0

BATAS_MENTAH = 35.0
BATAS_SEDANG = 70.0

# =========================
# FUNGSI ANALISIS CITRA
# TIDAK DIUBAH
# =========================
def proses_gambar_array(img_bgr):
    img_bgr = cv2.resize(img_bgr, IMG_SIZE)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    # 1. Masking Objek Pisang
    lower_buah = np.array([5, 25, 30])
    upper_buah = np.array([100, 255, 255])
    mask_buah = cv2.inRange(img_hsv, lower_buah, upper_buah)
    kernel = np.ones((7, 7), np.uint8)
    mask_buah = cv2.morphologyEx(
        mask_buah, cv2.MORPH_CLOSE, kernel
    )

    if cv2.countNonZero(mask_buah) == 0:
        mask_buah = np.ones(
            (IMG_SIZE[1], IMG_SIZE[0]), dtype=np.uint8
        ) * 255

    # 2. Deteksi Indikasi Residu Permukaan
    lower_residu = np.array([0, 0, 140])
    upper_residu = np.array([180, 65, 245])
    mask_residu = cv2.bitwise_and(
        cv2.inRange(img_hsv, lower_residu, upper_residu),
        mask_buah
    )

    total_buah = cv2.countNonZero(mask_buah)
    total_residu = cv2.countNonZero(mask_residu)

    persen_residu = (
        total_residu / total_buah * 100
        if total_buah > 0 else 0.0
    )

    # 3. Skor Kematangan
    piksel_buah = img_rgb[mask_buah > 0]
    mean_r = np.mean(piksel_buah[:, 0])
    mean_g = np.mean(piksel_buah[:, 1])

    indeks_rg = (mean_r - mean_g) / (mean_r + mean_g + 1e-6)

    skor_kematangan = float(
        np.clip(((indeks_rg + 0.15) / 0.35) * 100, 0, 100)
    )

    # 4. Ekstraksi Fitur Histogram
    hist_h = cv2.calcHist(
        [img_hsv], [0], mask_buah, [18], [0, 180]
    ).flatten()

    hist_s = cv2.calcHist(
        [img_hsv], [1], mask_buah, [8], [0, 256]
    ).flatten()

    hist_r = cv2.calcHist(
        [img_rgb], [0], mask_buah, [16], [0, 256]
    ).flatten()

    hist_g = cv2.calcHist(
        [img_rgb], [1], mask_buah, [16], [0, 256]
    ).flatten()

    hist_b = cv2.calcHist(
        [img_rgb], [2], mask_buah, [16], [0, 256]
    ).flatten()

    fitur = np.concatenate([
        hist_h, hist_s, hist_r, hist_g, hist_b
    ])

    fitur = fitur / (np.linalg.norm(fitur) + 1e-6)

    return (
        fitur,
        img_rgb,
        mask_buah,
        mask_residu,
        persen_residu,
        skor_kematangan
    )

# =========================
# TRAINING MODEL KNN
# TIDAK DIUBAH
# =========================
@st.cache_resource
def latih_model(folder_dataset):
    X_train, y_train = [], []

    nama_kelas = sorted([
        d for d in os.listdir(folder_dataset)
        if os.path.isdir(os.path.join(folder_dataset, d))
    ])

    for label_idx, kelas in enumerate(nama_kelas):
        folder_kelas = os.path.join(folder_dataset, kelas)

        for nama_file in os.listdir(folder_kelas):
            if nama_file.lower().endswith(
                (".jpg", ".jpeg", ".png", ".webp")
            ):
                img = cv2.imread(
                    os.path.join(folder_kelas, nama_file)
                )

                if img is not None:
                    fitur, _, _, _, _, _ = proses_gambar_array(img)
                    X_train.append(fitur)
                    y_train.append(label_idx)

    if len(X_train) == 0:
        return None, []

    X_train = np.array(X_train)
    y_train = np.array(y_train)

    k_aktif = min(JUMLAH_TETANGGA_K, len(X_train))

    model = KNeighborsClassifier(
        n_neighbors=k_aktif,
        weights="distance",
        metric="euclidean"
    )

    model.fit(X_train, y_train)

    return model, nama_kelas

# =========================
# DESAIN FRUTIGER AERO
# =========================
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');

:root {
    --emerald: #0a9170;
    --emerald-dark: #065f4a;
    --turquoise: #0e9fb0;
    --aqua: #5fd4e8;
    --blue: #1d6fd1;
    --ink: #0d3b3a;
    --ink-soft: #2c5a58;
    --glass: rgba(255,255,255,0.78);
    --glass-edge: rgba(255,255,255,0.95);
}

/* ---------- Latar ---------- */
.stApp {
    background:
        radial-gradient(circle at 8% 4%,  rgba(52,211,153,0.55) 0%, transparent 32%),
        radial-gradient(circle at 92% 8%, rgba(56,189,248,0.55) 0%, transparent 34%),
        radial-gradient(circle at 80% 70%, rgba(45,212,191,0.38) 0%, transparent 38%),
        radial-gradient(circle at 12% 85%, rgba(125,211,252,0.45) 0%, transparent 36%),
        linear-gradient(160deg, #dcf7ec 0%, #d3f1f6 45%, #cde6fb 100%);
    background-attachment: fixed;
    font-family: 'DM Sans', sans-serif;
}
header[data-testid="stHeader"] { background: transparent; }
footer { visibility: hidden; }

.block-container {
    max-width: 1180px;
    padding-top: 1.6rem;
    padding-bottom: 3rem;
}

/* ---------- Teks (selalu gelap pada kaca terang) ---------- */
.stApp h1, .stApp h2, .stApp h3, .stApp h4 {
    font-family: 'Manrope', sans-serif !important;
    color: var(--emerald-dark) !important;
    letter-spacing: -0.01em;
}
.stApp h2 { font-size: 1.55rem; margin-top: 0.4rem; }
.stApp h3 { font-size: 1.2rem; }
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stWidgetLabel"] p,
label, .stCaption, [data-testid="stCaptionContainer"] {
    color: var(--ink) !important;
}
[data-testid="stCaptionContainer"] { color: var(--ink-soft) !important; }
hr { border-color: rgba(10,145,112,0.25) !important; }

/* ---------- Hero ---------- */
.hero {
    position: relative; overflow: hidden;
    background: linear-gradient(120deg, #057a5f 0%, #08809a 55%, #1a5fb4 100%);
    border: 1px solid rgba(255,255,255,0.7);
    border-radius: 30px;
    padding: 34px 36px;
    box-shadow: 0 16px 40px rgba(6,95,74,0.28), inset 0 2px 0 rgba(255,255,255,0.35);
    margin-bottom: 22px;
}
.hero::before {            /* kilap kaca di bagian atas */
    content: ""; position: absolute; left: 0; right: 0; top: 0; height: 52%;
    background: linear-gradient(180deg, rgba(255,255,255,0.20), rgba(255,255,255,0.02));
    border-radius: 30px 30px 60% 60% / 30px 30px 40px 40px;
    pointer-events: none;
}
.hero::after {             /* gelembung */
    content: ""; position: absolute; right: -40px; top: -50px; width: 220px; height: 220px;
    border-radius: 50%;
    background: radial-gradient(circle at 30% 30%, rgba(255,255,255,0.55), rgba(255,255,255,0.08) 60%, transparent 70%);
    pointer-events: none;
}
.hero, .hero * { color: #ffffff !important; position: relative; z-index: 1; }
.hero-tag {
    display: inline-block; padding: 6px 14px; border-radius: 30px;
    background: rgba(255,255,255,0.22); border: 1px solid rgba(255,255,255,0.55);
    font-size: 12px; font-weight: 700; letter-spacing: 1.4px;
}
.hero-title {
    font-family: 'Manrope', sans-serif; font-size: 42px; font-weight: 800;
    margin-top: 12px; line-height: 1.15; text-shadow: 0 2px 8px rgba(0,60,50,0.35);
}
.hero-desc { font-size: 16px; margin-top: 10px; line-height: 1.55; max-width: 720px; }

/* ---------- Kartu kaca ---------- */
.glass-card {
    background: linear-gradient(180deg, rgba(255,255,255,0.92), rgba(255,255,255,0.68));
    border: 1px solid var(--glass-edge);
    border-radius: 22px;
    padding: 20px 22px;
    box-shadow: 0 10px 28px rgba(6,95,74,0.12), inset 0 1px 0 #fff;
    backdrop-filter: blur(10px);
    margin-bottom: 14px;
}
.glass-card, .glass-card * { color: var(--ink); }
.glass-card h3 { margin: 0 0 4px 0 !important; }
.section-label {
    color: var(--emerald) !important; font-weight: 800; font-size: 12px;
    letter-spacing: 1.4px; text-transform: uppercase; margin-bottom: 4px;
}
.tips li { margin-bottom: 4px; }
.tips ul { margin: 6px 0 0 0; padding-left: 20px; }

/* ---------- Kartu hasil ---------- */
.grid-hasil {
    display: grid; gap: 14px; margin: 6px 0 8px 0;
    grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
}
.kartu {
    position: relative; overflow: hidden;
    background: linear-gradient(180deg, rgba(255,255,255,0.95), rgba(236,252,246,0.78));
    border: 1px solid #fff; border-radius: 22px; padding: 18px 20px 20px 20px;
    box-shadow: 0 10px 26px rgba(6,95,74,0.13), inset 0 1px 0 #fff;
    border-top: 5px solid var(--accent, #0a9170);
}
.kartu::after {
    content: ""; position: absolute; left: 0; right: 0; top: 0; height: 45%;
    background: linear-gradient(180deg, rgba(255,255,255,0.55), rgba(255,255,255,0));
    pointer-events: none;
}
.kartu-judul { font-size: 13px; font-weight: 700; color: var(--ink-soft) !important; letter-spacing: .3px; }
.kartu-nilai {
    font-family: 'Manrope', sans-serif; font-size: 32px; font-weight: 800;
    color: var(--ink) !important; line-height: 1.15; margin: 6px 0 4px 0;
}
.kartu-sub { font-size: 13.5px; color: var(--ink-soft) !important; line-height: 1.4; }
.bar { height: 10px; border-radius: 10px; background: rgba(13,59,58,0.12); margin-top: 12px; overflow: hidden; }
.bar > div { height: 100%; border-radius: 10px;
    background: linear-gradient(90deg, var(--accent, #0a9170), #5fd4e8); }
.lencana {
    display: inline-block; margin-top: 8px; padding: 4px 12px; border-radius: 20px;
    font-size: 12.5px; font-weight: 800; letter-spacing: .3px;
}
.lencana.aman    { background: #c9f4de; color: #04573b !important; border: 1px solid #7fd8ae; }
.lencana.waspada { background: #ffeeba; color: #6b4500 !important; border: 1px solid #f2cf63; }
.lencana.bahaya  { background: #ffd6d2; color: #7a1410 !important; border: 1px solid #f19a93; }

/* ---------- Kartu info RGB ---------- */
.info-card {
    background: linear-gradient(180deg, rgba(255,255,255,0.95), rgba(230,248,252,0.75));
    border: 1px solid #fff; border-radius: 20px; padding: 16px 18px; height: 100%;
    box-shadow: 0 8px 22px rgba(6,95,74,0.10); color: var(--ink);
}
.info-card * { color: var(--ink); }
.info-card .kanal { font-family: 'Manrope', sans-serif; font-size: 20px; font-weight: 800; }
.info-card small { color: var(--ink-soft) !important; }

/* ---------- Komponen Streamlit ---------- */
div[data-testid="stFileUploaderDropzone"], div[data-testid="stCameraInput"] {
    background: rgba(255,255,255,0.8) !important;
    border: 2px dashed #3dbf9a !important; border-radius: 20px !important;
}
div[data-testid="stFileUploaderDropzone"] *, div[data-testid="stCameraInput"] label p { color: var(--ink) !important; }
div[data-testid="stFileUploaderDropzone"] small { color: var(--ink-soft) !important; }

.stButton > button, div[data-testid="stFileUploaderDropzone"] button,
div[data-testid="stCameraInput"] button, .stDownloadButton > button {
    background: linear-gradient(180deg, #19b58f 0%, #0a8a8f 55%, #0a6fb0 100%) !important;
    color: #ffffff !important; border: 1px solid rgba(255,255,255,0.7) !important;
    border-radius: 14px !important; font-weight: 700 !important;
    box-shadow: 0 6px 14px rgba(6,95,74,0.28), inset 0 1px 0 rgba(255,255,255,0.5) !important;
    text-shadow: 0 1px 2px rgba(0,50,60,0.35);
}
.stButton > button *, div[data-testid="stFileUploaderDropzone"] button *,
div[data-testid="stCameraInput"] button * { color: #ffffff !important; }
.stButton > button:hover, div[data-testid="stFileUploaderDropzone"] button:hover,
div[data-testid="stCameraInput"] button:hover { filter: brightness(1.08); }

/* radio dibuat seperti tombol pil */
div[data-testid="stRadio"] [role="radiogroup"] { gap: 10px; flex-wrap: wrap; }
div[data-testid="stRadio"] [role="radiogroup"] label {
    background: rgba(255,255,255,0.85); border: 1px solid #9bdcc6; border-radius: 30px;
    padding: 8px 16px; box-shadow: 0 3px 8px rgba(6,95,74,0.08);
}
div[data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(180deg, #19b58f, #0a8a8f); border-color: #fff;
}
div[data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) p { color: #fff !important; font-weight: 700; }

div[data-testid="stExpander"] {
    background: rgba(255,255,255,0.8); border: 1px solid #fff !important; border-radius: 18px;
    box-shadow: 0 6px 18px rgba(6,95,74,0.08);
}
div[data-testid="stExpander"] summary, div[data-testid="stExpander"] summary * { color: var(--emerald-dark) !important; font-weight: 700; }

div[data-testid="stAlert"] { border-radius: 16px; border: 1px solid rgba(255,255,255,0.9); }
div[data-testid="stAlert"] * { color: #0d3b3a !important; }

div[data-testid="stImage"] img { border-radius: 18px; box-shadow: 0 8px 22px rgba(6,95,74,0.18); border: 3px solid rgba(255,255,255,0.9); }
div[data-testid="stPlotlyChart"] {
    background: linear-gradient(180deg, rgba(255,255,255,0.92), rgba(255,255,255,0.72));
    border: 1px solid #fff; border-radius: 22px; padding: 8px 8px 0 8px;
    box-shadow: 0 10px 26px rgba(6,95,74,0.12);
}

.footer { text-align: center; padding: 22px; color: var(--ink-soft) !important; font-size: 13px; line-height: 1.7; }
.footer * { color: var(--ink-soft) !important; }

/* ---------- Layar kecil (HP) ---------- */
@media (max-width: 640px) {
    .block-container { padding-left: 0.9rem; padding-right: 0.9rem; padding-top: 1rem; }
    .hero { padding: 24px 20px; border-radius: 24px; }
    .hero-title { font-size: 30px; }
    .hero-desc { font-size: 14.5px; }
    .kartu-nilai { font-size: 27px; }
    .stApp h2 { font-size: 1.3rem; }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def _h(s):
    """Rapatkan HTML satu baris agar Markdown tidak menganggapnya blok kode."""
    return " ".join(l.strip() for l in s.strip().splitlines() if l.strip())


def kartu_hasil(judul, nilai, sub, accent, persen=None, lencana=None):
    bar = ""
    if persen is not None:
        bar = f'<div class="bar"><div style="width:{max(0, min(100, persen)):.1f}%"></div></div>'
    badge = ""
    if lencana:
        kelas, teks = lencana
        badge = f'<div class="lencana {kelas}">{teks}</div>'
    return _h(f"""
    <div class="kartu" style="--accent:{accent}">
        <div class="kartu-judul">{judul}</div>
        <div class="kartu-nilai">{nilai}</div>
        <div class="kartu-sub">{sub}</div>
        {badge}
        {bar}
    </div>""")


# =========================
# HEADER
# =========================
st.markdown(_h("""
<div class="hero">
    <div class="hero-tag">FRUIT SPECTRUM ANALYSIS</div>
    <div class="hero-title">🍃 SpectraTani</div>
    <div class="hero-desc">
        Analisis warna RGB dan klasifikasi tingkat kematangan buah
        berbasis pengolahan citra digital dan Machine Learning.
        Foto apel atau pisang, lalu lihat hasilnya dalam hitungan detik.
    </div>
</div>
"""), unsafe_allow_html=True)

# =========================
# VALIDASI DATASET
# =========================
if DATASET_DIR is None or not os.path.exists(DATASET_DIR):
    st.error("Folder dataset tidak ditemukan.")
    st.info(
        f"Lokasi pencarian: {BASE_DIR}\n\n"
        f"Pastikan folder dataset berada satu lokasi dengan file aplikasi."
    )
    st.stop()

model_knn, nama_kelas = latih_model(DATASET_DIR)

if model_knn is None or len(nama_kelas) == 0:
    st.error("Dataset kosong atau tidak memiliki folder kategori.")
    st.stop()

# =========================
# INFORMASI DATASET
# =========================
st.markdown(_h("""
<div class="glass-card">
    <div class="section-label">DATASET ANALISIS</div>
    <h3>🍎 Apel &nbsp;&nbsp; 🍌 Pisang</h3>
    <p style="margin:0;">
    Model dilatih dari foto buah yang dikelompokkan menjadi tiga tingkat
    kematangan: matang, sedang, dan mentah. Model mengenali
    <b>tingkat kematangan</b>, bukan jenis buahnya.
    </p>
</div>
"""), unsafe_allow_html=True)

# =========================
# PANDUAN
# =========================
with st.expander("📖 Panduan penggunaan dan batas analisis"):
    st.markdown(f"""
**Batas indeks kematangan (dari warna RGB):**
- Mentah: 0% – {BATAS_MENTAH:.0f}%
- Sedang: {BATAS_MENTAH+1:.0f}% – {BATAS_SEDANG:.0f}%
- Matang: {BATAS_SEDANG+1:.0f}% – 100%

**Batas indikasi residu visual:**
- Aman: kurang dari {BATAS_AMAN_PESTISIDA}%
- Waspada: {BATAS_AMAN_PESTISIDA}% – {BATAS_WASPADA_PESTISIDA}%
- Tidak aman: lebih dari {BATAS_WASPADA_PESTISIDA}%

**Catatan penting:** indikasi residu hanyalah penyaringan visual
berdasarkan warna citra (area permukaan yang tampak pucat/keputihan).
Ini **bukan** pengukuran kimia kandungan pestisida dan bukan hasil uji
laboratorium. Persentase kelayakan adalah perhitungan sederhana dari
warna foto, bukan jaminan buah aman dikonsumsi.
""")

# =========================
# INPUT GAMBAR
# =========================
st.markdown("## 📷 Mulai Analisis")

col_input1, col_input2 = st.columns([1, 1], gap="large")

with col_input1:
    metode_input = st.radio(
        "Pilih sumber gambar:",
        ["📁 Upload dari Galeri", "📷 Ambil Foto Kamera"],
        horizontal=True
    )

    file_gambar = None
    if metode_input == "📷 Ambil Foto Kamera":
        st.caption("Izinkan akses kamera pada browser saat diminta.")
        file_gambar = st.camera_input("Ambil foto buah menggunakan kamera")
    else:
        file_gambar = st.file_uploader(
            "Pilih foto apel atau pisang (JPG, JPEG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"]
        )

with col_input2:
    st.markdown(_h("""
    <div class="glass-card tips">
        <div class="section-label">TIPS FOTO YANG BAIK</div>
        <ul>
            <li>Gunakan cahaya terang dan merata, sebaiknya cahaya alami.</li>
            <li>Buah memenuhi sebagian besar bingkai foto.</li>
            <li>Latar belakang polos, hindari bayangan dan pantulan silau.</li>
            <li>Foto dari jarak dekat dan pastikan gambar tidak buram.</li>
            <li>Hindari filter warna karena mengubah hasil analisis.</li>
        </ul>
    </div>
    """), unsafe_allow_html=True)

if file_gambar is None:
    st.markdown(_h("""
    <div class="glass-card" style="text-align:center; padding:36px;">
        <div style="font-size:52px;">🍎 🍌</div>
        <h3>Siap Menganalisis Buah?</h3>
        <p style="margin:0;">
            Unggah foto atau ambil foto dengan kamera untuk memulai
            analisis RGB dan klasifikasi tingkat kematangan.
        </p>
    </div>
    """), unsafe_allow_html=True)
    st.stop()

# Setiap gambar baru dibaca ulang dari byte terbarunya
data_bytes = file_gambar.getvalue()
img_id = hashlib.md5(data_bytes).hexdigest()[:12]
file_bytes = np.frombuffer(data_bytes, dtype=np.uint8)
img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

if img_bgr is None:
    st.error(
        "Gambar tidak dapat dibaca. Pastikan file berupa foto JPG, JPEG, "
        "PNG, atau WEBP yang tidak rusak, lalu unggah ulang atau ambil foto lagi."
    )
    st.stop()

with col_input2:
    tinggi, lebar = img_bgr.shape[:2]
    skala_pratinjau = min(1.0, 700 / max(tinggi, lebar))
    pratinjau = cv2.cvtColor(
        cv2.resize(img_bgr, None, fx=skala_pratinjau, fy=skala_pratinjau,
                   interpolation=cv2.INTER_AREA),
        cv2.COLOR_BGR2RGB
    )
    st.image(pratinjau, caption=f"Pratinjau foto ({lebar}×{tinggi} piksel)", width="stretch")

(
    fitur,
    img_rgb,
    mask_buah,
    mask_residu,
    persen_residu,
    skor_kematangan
) = proses_gambar_array(img_bgr)

# =========================
# PREDIKSI KNN
# TIDAK DIUBAH
# =========================
pred_idx = model_knn.predict(fitur.reshape(1, -1))[0]

confidence = (
    model_knn.predict_proba(fitur.reshape(1, -1))[0][pred_idx]
    * 100
)

hasil_knn = nama_kelas[pred_idx]

# =========================
# EVALUASI KEMATANGAN
# TIDAK DIUBAH
# =========================
if skor_kematangan <= BATAS_MENTAH:
    ket_matang = f"Mentah (0–{BATAS_MENTAH:.0f}%)"
elif skor_kematangan <= BATAS_SEDANG:
    ket_matang = (
        f"Sedang ({BATAS_MENTAH+1:.0f}–{BATAS_SEDANG:.0f}%)"
    )
else:
    ket_matang = f"Matang (>{BATAS_SEDANG:.0f}%)"

# =========================
# EVALUASI RESIDU
# TIDAK DIUBAH
# =========================
if persen_residu < BATAS_AMAN_PESTISIDA:
    status_pestisida = f"AMAN (< {BATAS_AMAN_PESTISIDA}%)"
    faktor_aman = 100.0

elif persen_residu <= BATAS_WASPADA_PESTISIDA:
    status_pestisida = (
        f"WASPADA ({BATAS_AMAN_PESTISIDA}–"
        f"{BATAS_WASPADA_PESTISIDA}%)"
    )
    faktor_aman = max(0.0, 100.0 - (persen_residu * 6))

else:
    status_pestisida = (
        f"TIDAK AMAN (> {BATAS_WASPADA_PESTISIDA}%)"
    )
    faktor_aman = max(0.0, 100.0 - (persen_residu * 10))

# =========================
# KELAYAKAN KONSUMSI
# TIDAK DIUBAH
# =========================
if skor_kematangan <= BATAS_MENTAH:
    faktor_kematangan = (
        40.0 + (skor_kematangan / BATAS_MENTAH) * 30.0
    )
else:
    faktor_kematangan = (
        70.0
        + ((skor_kematangan - BATAS_MENTAH)
           / (100.0 - BATAS_MENTAH)) * 30.0
    )

persen_layak = float(
    np.clip(
        (faktor_kematangan * 0.5) + (faktor_aman * 0.5),
        0,
        100
    )
)

# =========================
# 1-4. RINGKASAN HASIL
# =========================
st.markdown("---")
st.markdown("## ✨ Hasil Analisis")

if persen_residu < BATAS_AMAN_PESTISIDA:
    badge_residu = ("aman", "✔ " + status_pestisida)
elif persen_residu <= BATAS_WASPADA_PESTISIDA:
    badge_residu = ("waspada", "⚠ " + status_pestisida)
else:
    badge_residu = ("bahaya", "✖ " + status_pestisida)

st.markdown(
    '<div class="grid-hasil">'
    + kartu_hasil(
        "🌱 Kategori Kematangan (KNN)", hasil_knn,
        f"Keyakinan model: {confidence:.0f}%", "#0a9170")
    + kartu_hasil(
        "🍌 Skor Kematangan Warna", f"{skor_kematangan:.1f}%",
        f"Kategori indeks warna: {ket_matang}", "#d99a0b", persen=skor_kematangan)
    + kartu_hasil(
        "🧪 Indikasi Residu Visual", f"{persen_residu:.2f}%",
        "Area permukaan yang tampak pucat/keputihan", "#e0623f", lencana=badge_residu)
    + kartu_hasil(
        "🍃 Persentase Kelayakan", f"{persen_layak:.1f}%",
        "Gabungan skor kematangan dan indikasi residu visual", "#1d6fd1", persen=persen_layak)
    + "</div>",
    unsafe_allow_html=True
)

st.caption(
    "Nilai keyakinan KNN adalah keluaran model, bukan jaminan akurasi. "
    "Indikasi residu merupakan penyaringan visual berdasarkan warna citra, "
    "bukan pengukuran kimia kandungan pestisida."
)

# =========================
# 5. FOTO DAN PETA INDIKASI WARNA
# =========================
st.markdown("---")
st.markdown("## 🖼️ Visualisasi Citra")

SKALA = 4  # citra analisis 128×128 diperbesar 4× hanya untuk tampilan
UKURAN_TAMPIL = (IMG_SIZE[0] * SKALA, IMG_SIZE[1] * SKALA)

foto_besar = cv2.resize(img_rgb, UKURAN_TAMPIL, interpolation=cv2.INTER_CUBIC)

overlay = cv2.bitwise_and(img_rgb, img_rgb, mask=mask_buah)
overlay[mask_residu > 0] = [255, 0, 0]
overlay_besar = cv2.resize(overlay, UKURAN_TAMPIL, interpolation=cv2.INTER_NEAREST)

col_foto, col_residu = st.columns(2, gap="medium")
with col_foto:
    st.markdown("### Foto yang Dianalisis")
    st.image(foto_besar, caption="Citra RGB (diubah ke 128×128 piksel untuk analisis)",
             width="stretch")
with col_residu:
    st.markdown("### Pemetaan Indikasi Warna")
    st.image(overlay_besar,
             caption=f"Area merah: indikasi visual residu ({persen_residu:.2f}%). "
                     "Area gelap di luar objek tidak ikut dihitung.",
             width="stretch")

# =========================
# 6. HISTOGRAM RGB INTERAKTIF
# =========================
st.markdown("---")
st.markdown("## 📊 Analisis Spektrum RGB")
st.info(
    "Ketuk atau klik satu titik pada garis **merah**, **hijau**, atau **biru**. "
    "Aplikasi akan menandai piksel pada foto yang memiliki intensitas kanal tersebut."
)

# Urutan trace TETAP: 0 = Red, 1 = Green, 2 = Blue (sama dengan indeks kanal RGB)
warna_list = [
    ("Red", "#E02B35", 0),
    ("Green", "#12A150", 1),
    ("Blue", "#1F6FE0", 2),
]
nama_id = {"Red": "Merah", "Green": "Hijau", "Blue": "Biru"}

hist_kanal = {}
for nama_w, kode_w, idx_c in warna_list:
    hist_kanal[idx_c] = cv2.calcHist(
        [img_rgb], [idx_c], mask_buah, [256], [0, 256]
    ).flatten()

fig_spec = go.Figure()
for nama_w, kode_w, idx_c in warna_list:
    fig_spec.add_trace(
        go.Scatter(
            x=list(range(256)),
            y=hist_kanal[idx_c],
            mode="lines+markers",
            name=f"{nama_w} ({nama_id[nama_w]})",
            line=dict(color=kode_w, width=2.5),
            marker=dict(size=5, color=kode_w),
            selected=dict(marker=dict(size=15, color=kode_w, opacity=1)),
            unselected=dict(marker=dict(opacity=1)),
            hovertemplate=(
                f"<b>{nama_w}</b><br>"
                "Intensitas: %{x}<br>"
                "Jumlah piksel: %{y:.0f}<extra></extra>"
            ),
        )
    )

fig_spec.update_layout(
    template="plotly_white",
    height=420,
    xaxis_title="Intensitas warna (0–255)",
    yaxis_title="Jumlah piksel",
    plot_bgcolor="rgba(255,255,255,0.0)",
    paper_bgcolor="rgba(255,255,255,0.0)",
    font=dict(family="DM Sans, sans-serif", color="#0d3b3a", size=13),
    margin=dict(l=10, r=10, t=10, b=10),
    hovermode="closest",
    hoverdistance=40,
    clickmode="event+select",
    dragmode=False,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
    xaxis=dict(gridcolor="rgba(13,59,58,0.12)", range=[-3, 258], fixedrange=True),
    yaxis=dict(gridcolor="rgba(13,59,58,0.12)", fixedrange=True, rangemode="tozero"),
)

event_grafik = st.plotly_chart(
    fig_spec,
    key=f"grafik_rgb_{img_id}",   # kunci unik per gambar: pilihan direset saat gambar diganti
    on_select="rerun",
    selection_mode="points",
    width="stretch",
    config=dict(displaylogo=False, displayModeBar=False, scrollZoom=False),
)

# Pilihan lewat klik grafik
kanal_pilih = None       # indeks kanal 0/1/2
intensitas_pilih = None  # 0..255

try:
    titik_diklik = event_grafik["selection"]["points"]
except Exception:
    titik_diklik = []

if titik_diklik:
    t = titik_diklik[0]
    kanal_pilih = int(t["curve_number"])
    intensitas_pilih = int(round(float(t["x"])))

# Pilihan manual (cadangan jika sulit mengetuk titik di layar HP)
with st.expander("🎚️ Pilih kanal dan intensitas secara manual"):
    pakai_manual = st.toggle(
        "Gunakan pilihan manual (mengabaikan klik pada grafik)",
        key=f"manual_{img_id}"
    )
    nama_manual = st.radio(
        "Kanal warna", [w[0] for w in warna_list],
        horizontal=True, key=f"kanal_manual_{img_id}"
    )
    idx_manual = [w[0] for w in warna_list].index(nama_manual)
    nilai_manual = st.slider(
        "Intensitas (0–255)", 0, 255,
        int(np.argmax(hist_kanal[idx_manual])),
        key=f"int_manual_{img_id}_{idx_manual}"
    )
    if pakai_manual:
        kanal_pilih = idx_manual
        intensitas_pilih = int(nilai_manual)

# =========================
# 7. FOTO DENGAN PENANDA PIKSEL
# =========================
st.markdown("### 🔎 Titik Piksel pada Citra")

img_tampil = foto_besar.copy()
keterangan_foto = "Foto sebelum pemilihan kanal RGB"
kartu_penjelasan = None

if kanal_pilih is not None:
    nama_w, kode_w, idx_c = warna_list[kanal_pilih]
    nama_k = nama_id[nama_w]

    # Warna penanda mengikuti kanal yang dipilih
    dot_rgb = (
        (255, 0, 0) if idx_c == 0
        else (0, 230, 0) if idx_c == 1
        else (0, 110, 255)
    )

    # Cari piksel pada objek buah dengan intensitas kanal sesuai (toleransi ±3)
    kondisi = (
        np.abs(
            img_rgb[:, :, idx_c].astype(np.int16) - intensitas_pilih
        ) <= 3
    ) & (mask_buah > 0)

    ys, xs = np.where(kondisi)
    jumlah_total = len(xs)

    # Sampling merata dan konsisten (bukan acak) bila terlalu banyak
    if jumlah_total > 300:
        indeks_pilih = np.linspace(0, jumlah_total - 1, 300, dtype=int)
        xs = xs[indeks_pilih]
        ys = ys[indeks_pilih]

    # Gambar penanda pada koordinat piksel asli (dipetakan ke citra yang diperbesar)
    for x, y in zip(xs, ys):
        pusat = (int(x) * SKALA + SKALA // 2, int(y) * SKALA + SKALA // 2)
        cv2.circle(img_tampil, pusat, 6, (255, 255, 255), -1)
        cv2.circle(img_tampil, pusat, 4, dot_rgb, -1)

    keterangan_foto = (
        f"Penanda {nama_w} | intensitas {intensitas_pilih} "
        f"| {jumlah_total} piksel ditemukan "
        f"({len(xs)} ditampilkan)"
    )

    rata_kanal = float(img_rgb[mask_buah > 0][:, idx_c].mean())
    puncak_kanal = int(np.argmax(hist_kanal[idx_c]))

    if jumlah_total == 0:
        kartu_penjelasan = _h(f"""
        <div class="info-card">
            <div class="kanal">Kanal {nama_w} ({nama_k}) · intensitas {intensitas_pilih}</div>
            <p>Tidak ada piksel pada objek yang intensitas {nama_k.lower()}nya sekitar
            {intensitas_pilih}, sehingga tidak ada penanda. Coba pilih titik lain pada
            garis yang lebih tinggi.</p>
        </div>""")
    else:
        persen_area = jumlah_total / max(1, int(cv2.countNonZero(mask_buah))) * 100
        kartu_penjelasan = _h(f"""
        <div class="info-card">
            <div class="kanal" style="color:{kode_w} !important;">● Kanal {nama_w} ({nama_k})</div>
            <p>Titik-titik berwarna menandai piksel pada foto yang intensitas
            {nama_k.lower()}nya sekitar <b>{intensitas_pilih}</b> (toleransi ±3).
            Semakin tinggi garis pada nilai itu, semakin banyak piksel yang memilikinya.</p>
            <p><b>Intensitas dipilih:</b> {intensitas_pilih} / 255<br>
            <b>Piksel ditemukan:</b> {jumlah_total} ({persen_area:.1f}% area buah)<br>
            <b>Rata-rata kanal ini:</b> {rata_kanal:.0f}<br>
            <b>Puncak grafik kanal ini:</b> intensitas {puncak_kanal}</p>
            <small>Jika piksel lebih dari 300, penanda diambil merata dari
            koordinat piksel yang benar-benar ditemukan.</small>
        </div>""")

col_marker, col_info = st.columns([3, 2], gap="medium")
with col_marker:
    st.image(img_tampil, caption=keterangan_foto, width="stretch")
with col_info:
    if kartu_penjelasan:
        st.success(f"Kanal {nama_w} dipilih pada intensitas {intensitas_pilih}.")
        st.markdown(kartu_penjelasan, unsafe_allow_html=True)
    else:
        st.info(
            "Belum ada titik yang dipilih. Ketuk satu titik pada garis merah, "
            "hijau, atau biru di grafik untuk menampilkan penanda piksel pada foto."
        )

# =========================
# 8. PENJELASAN KANAL RGB
# =========================
st.markdown("### 🌈 Memahami Tiga Kanal RGB")

penjelasan_kanal = {
    0: "Kanal merah menunjukkan seberapa kuat komponen merah pada foto. "
       "Buah yang matang cenderung punya merah/kuning lebih dominan.",
    1: "Kanal hijau menunjukkan seberapa kuat komponen hijau. "
       "Buah mentah biasanya memiliki hijau yang lebih tinggi.",
    2: "Kanal biru menunjukkan seberapa kuat komponen biru. "
       "Pada buah kuning atau merah, biru umumnya rendah.",
}

piksel_objek = img_rgb[mask_buah > 0]
rgb_cols = st.columns(3, gap="medium")
for kolom, (nama_w, kode_w, idx_c) in zip(rgb_cols, warna_list):
    with kolom:
        rata = float(piksel_objek[:, idx_c].mean())
        puncak = int(np.argmax(hist_kanal[idx_c]))
        st.markdown(_h(f"""
        <div class="info-card" style="border-top:5px solid {kode_w};">
            <div class="kanal" style="color:{kode_w} !important;">● {nama_w.upper()}</div>
            <p>{penjelasan_kanal[idx_c]}</p>
            <small>Rata-rata pada foto ini: <b>{rata:.0f}</b> · Puncak grafik: <b>{puncak}</b></small>
        </div>"""), unsafe_allow_html=True)

# =========================
# 9. RINGKASAN VISUAL
# =========================
st.markdown("---")
st.markdown("## 📈 Ringkasan Indikator")

fig_ringkasan = go.Figure()
fig_ringkasan.add_trace(
    go.Bar(
        x=["Skor Kematangan", "Indikasi Residu", "Kelayakan"],
        y=[skor_kematangan, persen_residu, persen_layak],
        text=[
            f"{skor_kematangan:.1f}%",
            f"{persen_residu:.1f}%",
            f"{persen_layak:.1f}%",
        ],
        textposition="outside",
        textfont=dict(color="#0d3b3a", size=14),
        marker=dict(
            color=["#E0A413", "#E0623F", "#0A9170"],
            line=dict(color="rgba(255,255,255,0.9)", width=2),
        ),
        hovertemplate="%{x}: %{y:.1f}%<extra></extra>",
    )
)
fig_ringkasan.update_layout(
    template="plotly_white",
    height=360,
    yaxis_title="Persentase (%)",
    yaxis=dict(range=[0, 115], gridcolor="rgba(13,59,58,0.12)", fixedrange=True),
    xaxis=dict(fixedrange=True),
    plot_bgcolor="rgba(255,255,255,0.0)",
    paper_bgcolor="rgba(255,255,255,0.0)",
    font=dict(family="DM Sans, sans-serif", color="#0d3b3a", size=13),
    margin=dict(l=10, r=10, t=20, b=10),
    bargap=0.35,
)
st.plotly_chart(
    fig_ringkasan, width="stretch",
    config=dict(displaylogo=False, displayModeBar=False),
    key=f"ringkasan_{img_id}",
)

# =========================
# FOOTER
# =========================
st.markdown(_h("""
<div class="footer">
    🍃 SPECTRATANI — FRUIT SPECTRUM ANALYSIS<br>
    Pengolahan Citra Digital dan Machine Learning<br>
    Proyek Fisika Modern
</div>
"""), unsafe_allow_html=True)
