"""
CREDITWISE | Dashboard Prediksi Risiko Kredit
Aplikasi inferensi untuk model Naive Bayes (South German Credit).

Jalankan:
    python -m streamlit run app.py

Pastikan model_terpilih.joblib dan metadata.json berada di folder yang sama.
"""

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# ---------------------------------------------------------------------
# KONFIGURASI HALAMAN
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="CreditWise | Credit Risk Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------
# DESAIN / CSS
# ---------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
    :root {
      --bg:#0b1220; --surface:#111c2e; --surface-2:#16243a; --surface-3:#1b2c45;
      --border:#263750; --text:#e8eef7; --muted:#91a2b9; --muted-2:#6f829d;
      --blue:#5b9cff; --cyan:#42d6c5; --green:#38c99a; --red:#fb7185;
    }
    html, body, [class*="css"] {font-family:'DM Sans',sans-serif; color:var(--text);}
    .stApp {background:radial-gradient(ellipse at 78% 0%, #142742 0%, #0b1220 48%); color:var(--text);}
    [data-testid="stHeader"] {background:rgba(11,18,32,.82);}
    [data-testid="stToolbar"] {right:1rem;}
    [data-testid="stSidebar"] {background:#0e192a; border-right:1px solid #22334b;}
    [data-testid="stSidebar"] > div:first-child {padding-top:1.4rem;}
    [data-testid="stSidebar"] * {color:#dce7f5;}

    /* --- Menu navigasi (radio) di sidebar: paksa penuh lebar & seragam --- */
    [data-testid="stSidebar"] [data-testid="stRadio"] [data-testid="stWidgetLabel"] {
        display: none !important;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] > div[role="radiogroup"] {
        display: flex !important;
        flex-direction: column !important;
        align-items: stretch !important;
        gap: 10px !important;
        width: 100% !important;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] > div[role="radiogroup"] > label,
    [data-testid="stSidebar"] [data-testid="stRadio"] > div[role="radiogroup"] > div {
        width: 100% !important;
        max-width: 100% !important;
        flex: 0 0 100% !important;
        box-sizing: border-box !important;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] > div[role="radiogroup"] > label {
        background: #142238 !important;
        border: 1px solid #263750 !important;
        padding: 12px 16px !important;
        border-radius: 12px !important;
        margin: 0 !important;
        min-height: 48px !important;
        display: flex !important;
        align-items: center !important;
        justify-content: flex-start !important;
        gap: 12px !important;
        cursor: pointer !important;
        transition: .18s !important;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] > div[role="radiogroup"] > label:hover {
        background: #1b304c !important;
        border-color: #42638b !important;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) {
        background: #19365a !important;
        border-color: #4d8bd7 !important;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] > div[role="radiogroup"] > label > div:last-child {
        flex: 1 1 auto !important;
        min-width: 0 !important;
        margin: 0 !important;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] > div[role="radiogroup"] > label p {
        font-size: 14px !important;
        font-weight: 600 !important;
        line-height: 1.3 !important;
        margin: 0 !important;
        color: #f1f6ff !important;
    }

    [data-testid="stSidebar"] hr {border-color:#263750;}

    .brand-mark {display:flex;align-items:center;gap:12px;padding:5px 0 28px;}
    .brand-icon {width:42px;height:42px;display:flex;align-items:center;justify-content:center;border-radius:13px;background:linear-gradient(145deg,#42d6c5,#3984f6);color:#071522;font-size:23px;font-weight:900;box-shadow:0 8px 28px #1e8d9c44;}
    .brand-name {font-family:'Manrope',sans-serif;color:#f4f8ff;font-size:19px;line-height:1.1;font-weight:800;letter-spacing:-.6px;}
    .brand-caption {color:#8196b2;font-size:9px;letter-spacing:1.55px;margin-top:5px;text-transform:uppercase;}
    .sidebar-label {color:#7890ae;text-transform:uppercase;font-size:10px;letter-spacing:1.6px;font-weight:700;margin:8px 0 11px;}
    .sidebar-foot {color:#8295af;font-size:11px;line-height:1.8;padding:14px 0 4px;}
    .page-eyebrow {color:var(--cyan);font-size:10px;text-transform:uppercase;letter-spacing:2px;font-weight:700;margin-bottom:9px;}
    .page-title {font-family:'Manrope',sans-serif;color:#f1f6ff;font-size:clamp(28px,3vw,38px);font-weight:800;letter-spacing:-1.25px;line-height:1.15;margin:0;}
    .page-subtitle {color:var(--muted);font-size:13px;line-height:1.65;margin-top:10px;margin-bottom:26px;max-width:780px;}
    .section-heading {font-family:'Manrope',sans-serif;color:#eaf2ff;font-size:16px;font-weight:700;letter-spacing:-.25px;margin:0 0 5px;}
    .section-caption {color:var(--muted);font-size:12px;line-height:1.55;margin-bottom:16px;}

    /* --- Panel ---------------------------------------------------
       Dipakai lewat st.container(border=True), BUKAN lagi lewat
       st.markdown('<div class="panel">') yang dibuka-tutup manual.
       Streamlit membungkus setiap container berbingkai dengan
       elemen ber-testid stVerticalBlockBorderWrapper; selector di
       bawah menata ulang bingkai bawaan itu supaya tampilannya sama
       seperti kelas .panel yang didesain semula. */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background:linear-gradient(145deg,#142238,#111c2e)!important;
        border:1px solid var(--border)!important;
        border-radius:16px!important;
        box-shadow:0 12px 32px #02081735;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] > div {padding:5px 6px;}
    /* Kelas .panel tetap disediakan untuk kompatibilitas, tidak dipakai lagi di app ini. */
    .panel {background:linear-gradient(145deg,#142238,#111c2e);border:1px solid var(--border);border-radius:16px;padding:21px 22px;box-shadow:0 12px 32px #02081735;margin-bottom:16px;}

    .metric-card {background:linear-gradient(145deg,#172943,#111c2e);border:1px solid #2a405e;border-radius:15px;padding:18px 19px;min-height:112px;box-shadow:0 10px 28px #02081730;position:relative;overflow:hidden;}
    .metric-card:before {content:'';position:absolute;top:0;left:0;width:3px;height:100%;background:linear-gradient(180deg,var(--cyan),var(--blue));}
    .metric-label {color:#91a5bf;font-size:10px;font-weight:700;text-transform:uppercase;letter-spacing:1.15px;}
    .metric-value {color:#f1f6ff;font-family:'Manrope',sans-serif;font-size:25px;font-weight:800;margin-top:9px;line-height:1.1;}
    .metric-note {color:#7f94b0;font-size:11px;margin-top:7px;}
    div[data-testid="stForm"] {background:#111c2e;border:1px solid var(--border);border-radius:16px;padding:22px 24px;}
    .stButton > button, div[data-testid="stFormSubmitButton"] > button, div[data-testid="stDownloadButton"] > button {background:linear-gradient(110deg,#2878dc,#3c9bdc);color:#fff;border:1px solid #438fe0;border-radius:10px;font-weight:700;min-height:43px;padding:0 20px;transition:.18s;}
    .stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover, div[data-testid="stDownloadButton"] > button:hover {background:linear-gradient(110deg,#3589ed,#45b4e8);border-color:#69b8f5;color:#fff;transform:translateY(-1px);}
    .stTextInput input,.stNumberInput input,.stSelectbox div[data-baseweb="select"] > div,.stTextArea textarea {background:#0d1828!important;color:#e7effb!important;border-color:#30445f!important;border-radius:9px!important;}
    [data-baseweb="popover"] [role="listbox"] {background:#15243a;}
    [data-baseweb="menu"] {background:#15243a;}
    [data-testid="stDataFrame"] {border:1px solid var(--border);border-radius:12px;overflow:hidden;}
    [data-testid="stAlert"] {border-radius:12px;background:#17263b;border:1px solid #30445f;color:#e5edf8;}
    [data-testid="stMetric"] {background:#142238;border:1px solid var(--border);padding:14px;border-radius:12px;}
    [data-testid="stMetricLabel"] {color:#91a5bf;}
    [data-testid="stMetricValue"] {color:#f1f6ff;}
    .result-good {background:linear-gradient(120deg,#10352f,#142a35);border:1px solid #236c5b;border-radius:16px;padding:22px 24px;}
    .result-bad {background:linear-gradient(120deg,#3a202d,#2b2031);border:1px solid #874357;border-radius:16px;padding:22px 24px;}
    .result-label {font-size:10px;font-weight:800;letter-spacing:1.5px;text-transform:uppercase;margin-bottom:8px;}
    .result-value {font-family:'Manrope',sans-serif;font-size:27px;font-weight:800;line-height:1.2;}
    .result-description {font-size:13px;margin-top:8px;line-height:1.65;}
    .footer-note {color:#657b97;font-size:10px;text-align:center;padding:30px 0 12px;letter-spacing:.5px;}
    hr {border-color:#263750!important;}
    p, li {color:#c5d2e3;}
    [data-testid="stCaptionContainer"] {color:#8194ad;}
    #MainMenu {visibility:hidden;} footer {visibility:hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------
# PEMUATAN MODEL
# ---------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent


@st.cache_resource
def muat_artefak():
    model_path = BASE_DIR / "model_terpilih.joblib"
    metadata_path = BASE_DIR / "metadata.json"

    if not model_path.exists():
        raise FileNotFoundError("File model_terpilih.joblib tidak ditemukan.")
    if not metadata_path.exists():
        raise FileNotFoundError("File metadata.json tidak ditemukan.")

    model = joblib.load(model_path)
    with open(metadata_path, encoding="utf-8") as file:
        meta = json.load(file)
    return model, meta


try:
    model, meta = muat_artefak()
except Exception as exc:
    st.error(f"Gagal memuat model atau metadata: {exc}")
    st.stop()


label_kelas = meta.get("label_kelas", {})
label_kode = meta.get("label_kode", {})


# ---------------------------------------------------------------------
# UTILITAS
# ---------------------------------------------------------------------
NAMA_FITUR = {
    "duration": "Durasi Kredit (bulan)",
    "amount": "Jumlah Kredit (DM)",
    "age": "Usia Pemohon (tahun)",
    "status": "Status Rekening Giro",
    "credit_history": "Riwayat Kredit",
    "savings": "Tabungan",
    "employment_duration": "Lama Bekerja",
    "installment_rate": "Beban Angsuran",
    "present_residence": "Lama Tinggal Saat Ini",
    "property": "Kepemilikan Aset",
    "number_credits": "Jumlah Kredit Berjalan",
    "job": "Status Pekerjaan",
    "people_liable": "Jumlah Tanggungan",
    "telephone": "Kepemilikan Telepon",
    "foreign_worker": "Status Pekerja Asing",
    "purpose": "Tujuan Pengajuan Kredit",
    "personal_status_sex": "Status Personal",
    "other_debtors": "Debitur / Penjamin Lain",
    "other_installment_plans": "Rencana Angsuran Lain",
    "housing": "Status Tempat Tinggal",
}

DESKRIPSI_FITUR = {
    "duration": "Jangka waktu pengembalian pinjaman.",
    "amount": "Total nominal kredit yang diajukan.",
    "age": "Usia pemohon saat pengajuan.",
    "installment_rate": "Proporsi angsuran terhadap pendapatan.",
    "present_residence": "Lama pemohon menempati tempat tinggal saat ini.",
}


def label_fitur(kolom):
    return NAMA_FITUR.get(kolom, kolom.replace("_", " ").title())


def pilihan_berkode(kolom, nilai_sah):
    """Menampilkan deskripsi kategori, tetapi mengembalikan kode aslinya."""
    peta = label_kode.get(kolom, {})
    urutan = sorted(nilai_sah, key=lambda value: int(value))
    opsi = [f"{peta.get(str(value), str(value))}  ·  Kode {value}" for value in urutan]
    terpilih = st.selectbox(label_fitur(kolom), opsi, key=f"field_{kolom}")
    return urutan[opsi.index(terpilih)]


def render_field(kolom):
    if kolom in label_kode:
        bawah, atas = meta["rentang_numerik"][kolom]
        return pilihan_berkode(kolom, range(int(bawah), int(atas) + 1))

    bawah, atas = meta["rentang_numerik"][kolom]
    bulat = float(bawah).is_integer() and float(atas).is_integer()
    if bulat:
        return st.number_input(
            label_fitur(kolom),
            min_value=int(bawah),
            max_value=int(atas),
            value=int((bawah + atas) // 2),
            step=1,
            help=DESKRIPSI_FITUR.get(kolom),
            key=f"field_{kolom}",
        )

    return st.number_input(
        label_fitur(kolom),
        min_value=float(bawah),
        max_value=float(atas),
        value=float((bawah + atas) / 2),
        step=0.01,
        format="%.3f",
        help=DESKRIPSI_FITUR.get(kolom),
        key=f"field_{kolom}",
    )


def buat_input_prediksi(data):
    """Samakan urutan dan tipe data fitur dengan proses training."""
    siap = data[meta["kolom_input"]].copy()
    for kolom in meta["fitur_kategorik"]:
        siap[kolom] = siap[kolom].astype(str)
    return siap


def metric_card(label, value, note=""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_header(eyebrow, title, subtitle):
    st.markdown(
        f"""
        <div class="page-eyebrow">{eyebrow}</div>
        <div class="page-title">{title}</div>
        <div class="page-subtitle">{subtitle}</div>
        """,
        unsafe_allow_html=True,
    )


def section_title(judul, keterangan=None):
    """Judul + keterangan kecil di dalam sebuah panel/container."""
    st.markdown(f'<div class="section-heading">{judul}</div>', unsafe_allow_html=True)
    if keterangan:
        st.markdown(f'<div class="section-caption">{keterangan}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------
# NAVIGASI
# ---------------------------------------------------------------------
def pindah_halaman(nama_halaman):
    """Ubah halaman melalui callback sebelum widget navigasi dirender ulang."""
    st.session_state["Navigasi"] = nama_halaman


# ---------------------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="brand-mark">
            <div class="brand-icon">◈</div>
            <div>
                <div class="brand-name">CreditWise</div>
                <div class="brand-caption">Credit Risk Intelligence</div>
            </div>
        </div>
        <div class="sidebar-label">Workspace</div>
        """,
        unsafe_allow_html=True,
    )

    halaman = st.radio(
        "Navigasi",
        ["Dashboard", "Prediksi Individu", "Prediksi Massal", "Tentang Model"],
        label_visibility="collapsed",
        key="Navigasi",
    )

    st.divider()
    st.markdown(
        f"""
        <div class="sidebar-label">Model aktif</div>
        <div style="font-weight:700;font-size:13px;">{meta.get('nama_model', 'Naive Bayes')}</div>
        <div style="color:#9fb0ca;font-size:11px;margin-top:5px;">
            Scikit-learn {meta.get('versi_sklearn', '-')}
        </div>
        <div class="sidebar-foot">
            Credit risk assessment platform<br>
            Internal analytics workspace
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------
# DASHBOARD
# ---------------------------------------------------------------------
if halaman == "Dashboard":
    page_header(
        "OVERVIEW / CREDIT ANALYTICS",
        "Dashboard Risiko Kredit",
        "Ringkasan model dan akses cepat ke analisis risiko kredit pemohon.",
    )

    metrik = meta.get("metrik_uji", {})
    akurasi = metrik.get("accuracy")
    macro_f1 = metrik.get("macro_f1")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Model aktif", "Naive Bayes", "Varian 3")
    with c2:
        metric_card(
            "Akurasi pengujian",
            f"{akurasi * 100:.1f}%" if akurasi is not None else "—",
            "Berdasarkan data uji",
        )
    with c3:
        metric_card(
            "Macro F1-score",
            f"{macro_f1:.4f}" if macro_f1 is not None else "—",
            "Keseimbangan performa kelas",
        )
    with c4:
        metric_card("Jumlah fitur", str(len(meta["kolom_input"])), "Variabel input model")

    st.markdown("<br>", unsafe_allow_html=True)
    left, right = st.columns([1.35, 1])

    with left:
        # Seluruh judul + isi panel ditulis DI DALAM satu blok `with`
        # yang sama, supaya benar-benar terbungkus satu container,
        # bukan jadi tiga blok lepas seperti sebelumnya.
        with st.container(border=True):
            section_title("Tentang CreditWise")
            st.markdown(
                """
                Platform analisis yang membantu memperkirakan tingkat risiko kredit
                berdasarkan karakteristik dan riwayat pemohon. Sistem menggunakan
                model **Naive Bayes** yang telah dilatih pada dataset
                **South German Credit**.
                """
            )

        with st.container(border=True):
            section_title("Alur analisis")
            st.markdown(
                """
                1. Masukkan informasi dan karakteristik pemohon.
                2. Sistem memproses data menggunakan pipeline model.
                3. Model menghasilkan klasifikasi risiko dan nilai peluang kelas.
                4. Tinjau hasil sebagai bahan analisis pendukung.
                """
            )

    with right:
        with st.container(border=True):
            section_title("Informasi model")
            st.write("**Nama model**")
            st.write(meta.get("nama_model", "—"))
            st.write("**Tanggal model dibuat**")
            st.write(meta.get("tanggal_dibuat", "—"))
            st.write("**Versi scikit-learn saat training**")
            st.write(meta.get("versi_sklearn", "—"))
            st.write("**Jumlah fitur numerik**")
            st.write(len(meta.get("fitur_numerik", [])))
            st.write("**Jumlah fitur kategorikal**")
            st.write(len(meta.get("fitur_kategorik", [])))

    st.markdown("<br>", unsafe_allow_html=True)
    section_title("Mulai analisis", "Pilih alur kerja sesuai kebutuhan pemrosesan data.")
    q1, q2 = st.columns(2)
    with q1:
        with st.container(border=True):
            st.markdown("**Prediksi satu pemohon**")
            st.caption("Isi profil finansial dan karakteristik pemohon untuk mendapatkan hasil klasifikasi.")
            st.button(
                "Buka prediksi individu →",
                use_container_width=True,
                key="go_individu",
                on_click=pindah_halaman,
                args=("Prediksi Individu",),
            )
    with q2:
        with st.container(border=True):
            st.markdown("**Pemrosesan dataset CSV**")
            st.caption("Unggah banyak data sekaligus, tinjau ringkasan hasil, lalu ekspor kembali.")
            st.button(
                "Buka prediksi massal →",
                use_container_width=True,
                key="go_massal",
                on_click=pindah_halaman,
                args=("Prediksi Massal",),
            )


# ---------------------------------------------------------------------
# PREDIKSI INDIVIDU
# ---------------------------------------------------------------------
elif halaman == "Prediksi Individu":
    page_header(
        "ANALYSIS / SINGLE APPLICANT",
        "Prediksi Individu",
        "Lengkapi profil pemohon untuk mendapatkan estimasi klasifikasi risiko kredit.",
    )

    with st.form("form_prediksi_individu"):
        section_title("01 · Informasi finansial", "Informasi pinjaman dan kondisi keuangan pemohon.")

        finansial = ["duration", "amount", "status", "savings", "installment_rate"]
        cols = st.columns(2)
        isian = {}
        for index, kolom in enumerate(finansial):
            with cols[index % 2]:
                isian[kolom] = render_field(kolom)

        st.markdown("---")
        section_title("02 · Riwayat dan profil", "Riwayat kredit, usia, pekerjaan, dan kondisi personal.")

        profil = [
            "age", "credit_history", "employment_duration", "present_residence",
            "property", "number_credits", "job", "people_liable",
        ]
        cols = st.columns(2)
        for index, kolom in enumerate(profil):
            with cols[index % 2]:
                isian[kolom] = render_field(kolom)

        st.markdown("---")
        section_title("03 · Informasi tambahan", "Tujuan kredit, tempat tinggal, dan informasi pendukung lainnya.")

        tambahan = [
            "telephone", "foreign_worker", "purpose", "personal_status_sex",
            "other_debtors", "other_installment_plans", "housing",
        ]
        cols = st.columns(2)
        for index, kolom in enumerate(tambahan):
            with cols[index % 2]:
                if kolom in meta["fitur_numerik"]:
                    isian[kolom] = render_field(kolom)
                elif kolom in label_kode:
                    isian[kolom] = pilihan_berkode(kolom, meta["nilai_kategorik"][kolom])
                else:
                    isian[kolom] = st.selectbox(
                        label_fitur(kolom),
                        meta["nilai_kategorik"][kolom],
                        format_func=lambda value, k=kolom: (
                            f"{label_kode.get(k, {}).get(str(value), str(value))} · Kode {value}"
                        ),
                        key=f"field_{kolom}",
                    )

        st.markdown("---")
        dikirim = st.form_submit_button("Jalankan Analisis Risiko", use_container_width=True)

    if dikirim:
        baris = pd.DataFrame([isian])[meta["kolom_input"]]
        siap = buat_input_prediksi(baris)
        hasil = model.predict(siap)[0]
        label_hasil = label_kelas.get(str(hasil), str(hasil))

        st.markdown("<br>", unsafe_allow_html=True)
        section_title("Hasil analisis", "Output klasifikasi berdasarkan model yang aktif.")

        if label_hasil == "good":
            st.markdown(
                """
                <div class="result-good">
                    <div class="result-label" style="color:#5ee0b4;">LOWER RISK INDICATOR</div>
                    <div class="result-value" style="color:#b9f5df;">Good · Risiko Lebih Rendah</div>
                    <div class="result-description" style="color:#b9f5df;">
                        Model mengklasifikasikan pemohon ke kelas good. Hasil ini
                        mengindikasikan profil yang relatif lebih rendah risikonya
                        menurut pola yang dipelajari model.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="result-bad">
                    <div class="result-label" style="color:#fda4af;">HIGHER RISK INDICATOR</div>
                    <div class="result-value" style="color:#fecdd3;">Bad · Risiko Lebih Tinggi</div>
                    <div class="result-description" style="color:#fecdd3;">
                        Model mengklasifikasikan pemohon ke kelas bad. Profil ini
                        perlu ditinjau lebih lanjut karena model mengidentifikasinya
                        sebagai kelompok berisiko lebih tinggi.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if hasattr(model, "predict_proba"):
            peluang = model.predict_proba(siap)[0]
            nama_kelas = [label_kelas.get(str(kelas), str(kelas)) for kelas in model.classes_]
            hasil_peluang = pd.DataFrame(
                {"Kelas": nama_kelas, "Peluang model": peluang}
            ).set_index("Kelas")

            a, b = st.columns([1.1, 1])
            with a:
                with st.container(border=True):
                    section_title("Distribusi peluang kelas")
                    st.bar_chart(hasil_peluang, use_container_width=True)
                    st.caption(
                        "Nilai peluang merupakan keluaran internal model Naive Bayes, "
                        "bukan probabilitas risiko aktual."
                    )

            with b:
                with st.container(border=True):
                    section_title("Rincian prediksi")
                    for kelas, nilai in zip(nama_kelas, peluang):
                        st.write(f"**{kelas.upper()}**")
                        st.progress(float(nilai))
                        st.caption(f"{nilai * 100:.2f}%")

        with st.expander("Lihat data input yang diproses"):
            st.dataframe(baris, use_container_width=True, hide_index=True)

        st.warning(
            "Catatan: hasil ini merupakan estimasi statistik dan bukan kepastian. "
            "Jangan gunakan prediksi model sebagai satu-satunya dasar keputusan "
            "pemberian atau penolakan kredit."
        )


# ---------------------------------------------------------------------
# PREDIKSI MASSAL
# ---------------------------------------------------------------------
elif halaman == "Prediksi Massal":
    page_header(
        "BATCH PROCESSING / CSV",
        "Prediksi Massal",
        "Unggah dataset CSV untuk menghasilkan prediksi risiko bagi banyak pemohon sekaligus.",
    )

    c1, c2 = st.columns([1.35, 1])
    with c1:
        with st.container(border=True):
            section_title("Unggah dataset")
            st.markdown(
                "File harus berformat CSV dan memiliki seluruh kolom fitur yang digunakan "
                "saat model dilatih."
            )
            berkas = st.file_uploader(
                "Pilih file CSV", type=["csv"],
                help="Pastikan header kolom sesuai dengan dataset training.",
            )
    with c2:
        with st.container(border=True):
            section_title("Persyaratan data")
            st.write(f"**{len(meta['kolom_input'])} fitur input** diperlukan.")
            st.write(f"• {len(meta['fitur_numerik'])} fitur numerik")
            st.write(f"• {len(meta['fitur_kategorik'])} fitur kategorikal")
            st.caption("Kolom tambahan seperti y_aktual atau y_prediksi_colab tetap diperbolehkan.")

    if berkas is not None:
        try:
            data = pd.read_csv(berkas)
        except Exception as exc:
            st.error(f"File CSV tidak dapat dibaca: {exc}")
            st.stop()

        kurang = [kolom for kolom in meta["kolom_input"] if kolom not in data.columns]
        if kurang:
            st.error("Kolom wajib berikut tidak ditemukan: " + ", ".join(kurang))
        elif data.empty:
            st.warning("File CSV tidak memiliki baris data.")
        else:
            siap = buat_input_prediksi(data)
            data_hasil = data.copy()
            data_hasil["y_prediksi_aplikasi"] = model.predict(siap)

            st.markdown("<br>", unsafe_allow_html=True)
            section_title("Ringkasan pemrosesan")

            total = len(data_hasil)
            prediksi = data_hasil["y_prediksi_aplikasi"].astype(str)
            label_bad = next((str(k) for k, v in label_kelas.items() if str(v).lower() == "bad"), "0")
            kelas_bad = int((prediksi == label_bad).sum())
            kelas_good = total - kelas_bad

            m1, m2, m3 = st.columns(3)
            with m1:
                metric_card("Total data diproses", f"{total:,}", "Baris berhasil diprediksi")
            with m2:
                metric_card("Kelas good", f"{kelas_good:,}", "Klasifikasi risiko lebih rendah")
            with m3:
                metric_card("Kelas bad", f"{kelas_bad:,}", "Klasifikasi risiko lebih tinggi")

            if "y_prediksi_colab" in data_hasil.columns:
                cocok = (
                    data_hasil["y_prediksi_colab"].astype(str)
                    == data_hasil["y_prediksi_aplikasi"].astype(str)
                )
                jumlah_cocok = int(cocok.sum())
                persentase = jumlah_cocok / total * 100 if total else 0
                if cocok.all():
                    st.success(f"Validasi berhasil: seluruh prediksi cocok dengan hasil Colab ({jumlah_cocok}/{total}).")
                else:
                    st.warning(
                        f"Validasi sebagian: {jumlah_cocok} dari {total} prediksi cocok "
                        f"({persentase:.1f}%). Periksa kembali data dan versi model."
                    )

            st.markdown("<br>", unsafe_allow_html=True)
            section_title("Hasil prediksi dataset")
            st.dataframe(data_hasil, use_container_width=True, hide_index=True)

            csv = data_hasil.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "Unduh hasil prediksi CSV",
                data=csv,
                file_name="hasil_prediksi_risiko_kredit.csv",
                mime="text/csv",
                use_container_width=True,
            )


# ---------------------------------------------------------------------
# TENTANG MODEL
# ---------------------------------------------------------------------
elif halaman == "Tentang Model":
    page_header(
        "DOCUMENTATION / MODEL DETAILS",
        "Tentang Model",
        "Informasi teknis, performa pengujian, dan batasan penggunaan model.",
    )

    with st.container(border=True):
        section_title("Model yang digunakan")
        st.write(f"**{meta.get('nama_model', '—')}**")
        st.write(
            "Model mempelajari pola dari dataset South German Credit untuk "
            "mengklasifikasikan pemohon ke dalam kelas risiko bad atau good."
        )

    metrik = meta.get("metrik_uji", {})
    a, b = st.columns(2)
    with a:
        metric_card(
            "Accuracy",
            f"{metrik['accuracy'] * 100:.2f}%" if "accuracy" in metrik else "—",
            "Proporsi prediksi benar pada data uji",
        )
    with b:
        metric_card(
            "Macro F1-score",
            f"{metrik['macro_f1']:.4f}" if "macro_f1" in metrik else "—",
            "Rata-rata F1-score antar kelas",
        )

    st.markdown("<br>", unsafe_allow_html=True)
    with st.expander("Daftar fitur numerik"):
        st.write([label_fitur(k) for k in meta.get("fitur_numerik", [])])
    with st.expander("Daftar fitur kategorikal"):
        st.write([label_fitur(k) for k in meta.get("fitur_kategorik", [])])
    with st.expander("Batasan dan penggunaan yang bertanggung jawab"):
        st.warning(
            "Keluaran model adalah dugaan statistik, bukan kepastian. Dataset "
            "pelatihan dan performa pengujian memiliki keterbatasan. Hasil tidak "
            "boleh menjadi dasar tunggal untuk keputusan finansial yang berdampak "
            "pada seseorang. Lakukan pemeriksaan tambahan dan penilaian manusia."
        )
        st.write(f"Tanggal artefak model: {meta.get('tanggal_dibuat', '—')}")
        st.write(f"Versi scikit-learn training: {meta.get('versi_sklearn', '—')}")


# ---------------------------------------------------------------------
# FOOTER
# ---------------------------------------------------------------------
st.markdown(
    """
    <div class="footer-note">
        CREDITWISE · CREDIT RISK INTELLIGENCE &nbsp; | &nbsp;
        Powered by Machine Learning
    </div>
    """,
    unsafe_allow_html=True,
)