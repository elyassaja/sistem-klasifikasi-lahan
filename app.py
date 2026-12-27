"""
Sistem Klasifikasi Kesesuaian Lahan untuk Rekomendasi Jenis Tanaman
Menggunakan Algoritma Random Forest

Dashboard skripsi S1 Informatika — Universitas AMIKOM Yogyakarta.
Jalankan dengan: streamlit run app.py
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
DATA_PATH = BASE_DIR / "data" / "Crop_recommendation.csv"

# ----------------------------------------------------------------------
# Warna & tipografi
# ----------------------------------------------------------------------
C = {
    "bg": "#F4F7F2",
    "ink": "#1D2B22",
    "muted": "#5F6E64",
    "line": "#D6E0D2",
    "padi": "#2F6B3A",
    "padi_dark": "#1F4D2B",
    "padi_soft": "#E3EEDD",
    "tanah": "#7A5236",
    "tanah_soft": "#F2E8DF",
    "hujan": "#2F6585",
    "hujan_soft": "#E2EDF3",
    "warn": "#A2671C",
    "warn_soft": "#FBF0DC",
}
FONT = "Plus Jakarta Sans"

CROP_TRANSLATION = {
    "rice": "Padi", "maize": "Jagung", "chickpea": "Kacang Arab",
    "kidneybeans": "Kacang Merah", "pigeonpeas": "Kacang Gude",
    "mothbeans": "Kacang Moth", "mungbean": "Kacang Hijau",
    "blackgram": "Kacang Hitam", "lentil": "Kacang Lentil",
    "pomegranate": "Delima", "banana": "Pisang", "mango": "Mangga",
    "grapes": "Anggur", "watermelon": "Semangka", "muskmelon": "Melon",
    "apple": "Apel", "orange": "Jeruk", "papaya": "Pepaya",
    "coconut": "Kelapa", "cotton": "Kapas", "jute": "Goni", "coffee": "Kopi",
}

# Parameter: (label, satuan, min, max, step, kelompok)
PARAMS = {
    "N": ("Nitrogen (N)", "mg/kg", 0.0, 140.0, 1.0, "tanah"),
    "P": ("Fosfor (P)", "mg/kg", 5.0, 145.0, 1.0, "tanah"),
    "K": ("Kalium (K)", "mg/kg", 5.0, 205.0, 1.0, "tanah"),
    "ph": ("pH tanah", "", 3.5, 10.0, 0.1, "tanah"),
    "temperature": ("Suhu udara", "°C", 8.0, 44.0, 0.1, "iklim"),
    "humidity": ("Kelembapan udara", "%", 14.0, 100.0, 0.1, "iklim"),
    "rainfall": ("Curah hujan", "mm", 0.0, 300.0, 0.1, "iklim"),
}
FEATURE_ORDER = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

# Data lima titik lahan Kelompok Tani BPM (BPP Kec. Borobudur, 4 Juni 2026)
# Curah hujan: rata-rata bulanan Juli 2025–Juni 2026, Stasiun Klimatologi DI Yogyakarta
LAHAN_BPM = {
    "Titik 1 (sawah utara)": dict(N=84, P=47, K=41, temperature=25.2, humidity=82.0, ph=5.7, rainfall=213.4),
    "Titik 2 (sawah tengah)": dict(N=78, P=51, K=38, temperature=25.6, humidity=80.5, ph=5.9, rainfall=213.4),
    "Titik 3 (tegalan timur)": dict(N=66, P=54, K=34, temperature=27.3, humidity=73.5, ph=6.2, rainfall=213.4),
    "Titik 4 (lahan kebun selatan)": dict(N=82, P=62, K=54, temperature=26.1, humidity=77.0, ph=6.0, rainfall=213.4),
    "Titik 5 (tegalan barat)": dict(N=38, P=48, K=46, temperature=27.6, humidity=71.8, ph=6.4, rainfall=213.4),
}
CONTOH_TANAMAN = ["rice", "maize", "coffee", "banana", "papaya", "mango"]

st.set_page_config(
    page_title="Klasifikasi Kesesuaian Lahan",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ----------------------------------------------------------------------
# Gaya
# ----------------------------------------------------------------------
CONTOUR_SVG = (
    "data:image/svg+xml;utf8,"
    "<svg xmlns='http://www.w3.org/2000/svg' width='900' height='220' viewBox='0 0 900 220'>"
    "<g fill='none' stroke='%23ffffff' stroke-opacity='0.13' stroke-width='1.2'>"
    "<path d='M0 170 C120 120 220 150 330 105 S540 40 650 90 S820 150 900 110'/>"
    "<path d='M0 190 C130 145 230 172 340 128 S545 66 655 112 S825 170 900 135'/>"
    "<path d='M0 210 C140 168 240 195 350 152 S550 92 660 136 S830 190 900 160'/>"
    "<path d='M60 150 C160 100 250 125 345 82 S530 18 640 66 S800 120 900 84'/>"
    "<path d='M150 132 C230 88 300 104 370 64 S520 -4 630 42 S780 96 900 60'/>"
    "<path d='M260 118 C320 84 370 90 410 50 S520 -18 610 22 S760 74 900 38'/>"
    "</g></svg>"
)

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stApp, .stMarkdown, button, input, select, textarea {{
  font-family: '{FONT}', system-ui, -apple-system, 'Segoe UI', sans-serif;
}}
.stApp {{ background: {C['bg']}; color: {C['ink']}; }}
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {{ visibility: hidden; height: 0; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1240px; }}

/* Navigasi atas */
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"] {{ display: none !important; }}
.topbar {{ display: flex; align-items: baseline; gap: .8rem; flex-wrap: wrap; margin-bottom: .6rem; }}
.topbar .brand {{ font-weight: 800; font-size: 1.1rem; color: {C['padi_dark']}; }}
.topbar .brand-sub {{ font-size: .85rem; color: {C['muted']}; }}
div[data-testid="stRadio"]:has(input[name*="nav"]) , .st-key-nav {{ margin-bottom: 1rem; }}
.st-key-nav [role="radiogroup"] {{ gap: .35rem; flex-wrap: wrap; }}
.st-key-nav [role="radiogroup"] label {{
  background: #fff; border: 1px solid {C['line']}; border-radius: 999px; padding: .45rem .95rem; margin: 0;
}}
.st-key-nav [role="radiogroup"] label div:not(:has(p)) {{ display: none; }}
.st-key-nav [role="radiogroup"] label p {{ font-weight: 600; font-size: .92rem; color: {C['ink']}; }}
.st-key-nav [role="radiogroup"] label:has(input:checked) {{ background: {C['padi_dark']}; border-color: {C['padi_dark']}; }}
.st-key-nav [role="radiogroup"] label:has(input:checked) p {{ color: #fff; }}
.foot {{ text-align: center; font-size: .8rem; color: {C['muted']}; margin-top: 2rem; }}

/* Hero */
.hero {{
  background: {C['padi_dark']} url("{CONTOUR_SVG}") no-repeat right bottom / cover;
  border-radius: 18px; padding: 1.9rem 2.1rem 1.7rem; color: #fff; margin-bottom: 1.4rem;
}}
.hero h1 {{ font-size: 1.85rem; font-weight: 800; letter-spacing: -.02em; margin: 0 0 .4rem; color: #fff; line-height: 1.2; }}
.hero p {{ margin: 0; color: #CFE0C9; font-size: 1rem; max-width: 62ch; line-height: 1.6; }}
.hero .facts {{ display: flex; gap: 1.6rem; margin-top: 1.1rem; flex-wrap: wrap; }}
.hero .fact b {{ display: block; font-size: 1.15rem; font-weight: 700; color: #fff; }}
.hero .fact span {{ font-size: .8rem; color: #B9CDB3; }}

/* Kartu */
.card-title {{ font-weight: 700; font-size: 1.05rem; color: {C['ink']}; margin: 0 0 .2rem; }}
.card-sub {{ font-size: .86rem; color: {C['muted']}; margin: 0 0 .9rem; line-height: 1.5; }}
[data-testid="stVerticalBlockBorderWrapper"]:has(.card-title),
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .card-title) {{
  background: #fff; border-color: {C['line']} !important; border-radius: 16px !important;
}}

.group-chip {{ display: inline-flex; align-items: center; gap: .45rem; font-size: .82rem; font-weight: 700;
  padding: .28rem .7rem; border-radius: 999px; margin: .4rem 0 .5rem; }}
.group-chip.tanah {{ background: {C['tanah_soft']}; color: {C['tanah']}; }}
.group-chip.iklim {{ background: {C['hujan_soft']}; color: {C['hujan']}; }}

/* Input */
[data-testid="stNumberInput"] [data-baseweb="input"], [data-baseweb="select"] > div {{ background: #fff !important; border: 1px solid {C['line']} !important; border-radius: 10px !important; }}
[data-testid="stNumberInput"] input {{ background: #fff !important; font-variant-numeric: tabular-nums; font-weight: 600; }}
[data-testid="stNumberInput"] label p {{ font-weight: 600; font-size: .88rem; color: {C['ink']}; }}
.stButton > button[kind="primary"], .stFormSubmitButton > button {{
  background: {C['padi']}; border: 0; border-radius: 12px; font-weight: 700; padding: .7rem 1rem; font-size: 1rem;
}}
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button:hover {{ background: {C['padi_dark']}; }}
.stButton > button:focus-visible, input:focus-visible {{ outline: 3px solid #9CC79A !important; outline-offset: 2px; }}

/* Hasil */
.result-crop {{ font-size: 2.6rem; font-weight: 800; letter-spacing: -.03em; color: {C['padi_dark']}; line-height: 1.05; margin: .1rem 0 .5rem; }}
.result-label {{ font-size: .86rem; color: {C['muted']}; font-weight: 600; }}
.conf {{ display: flex; align-items: center; gap: .9rem; margin: .4rem 0 .3rem; }}
.conf-num {{ font-size: 1.6rem; font-weight: 800; font-variant-numeric: tabular-nums; }}
.badge {{ font-size: .8rem; font-weight: 700; padding: .25rem .65rem; border-radius: 999px; }}
.badge.tinggi {{ background: {C['padi_soft']}; color: {C['padi_dark']}; }}
.badge.sedang {{ background: {C['hujan_soft']}; color: {C['hujan']}; }}
.badge.rendah {{ background: {C['warn_soft']}; color: {C['warn']}; }}
.conf-note {{ font-size: .88rem; color: {C['muted']}; line-height: 1.55; margin-bottom: 1rem; }}

.rank {{ display: grid; grid-template-columns: 1.6rem 1fr 3.6rem; align-items: center; gap: .6rem; margin: .45rem 0; }}
.rank .no {{ font-weight: 700; color: {C['muted']}; font-size: .9rem; }}
.rank .name {{ font-weight: 600; font-size: .95rem; }}
.rank .bar {{ height: 8px; background: {C['padi_soft']}; border-radius: 99px; margin-top: .3rem; overflow: hidden; }}
.rank .bar i {{ display: block; height: 100%; background: {C['padi']}; border-radius: 99px; }}
.rank .pct {{ text-align: right; font-weight: 700; font-variant-numeric: tabular-nums; }}

.fit-table {{ width: 100%; border-collapse: collapse; font-size: .88rem; margin-top: .3rem; }}
.fit-table th {{ text-align: left; color: {C['muted']}; font-weight: 600; padding: .45rem .4rem; border-bottom: 1px solid {C['line']}; }}
.fit-table td {{ padding: .5rem .4rem; border-bottom: 1px solid #EEF2EC; font-variant-numeric: tabular-nums; }}
.ok {{ color: {C['padi']}; font-weight: 700; }}
.out {{ color: {C['warn']}; font-weight: 700; }}

.empty {{ text-align: center; padding: 2.6rem 1rem; color: {C['muted']}; }}
.empty b {{ display: block; color: {C['ink']}; font-size: 1.05rem; margin-bottom: .35rem; }}
.note {{ background: {C['warn_soft']}; color: #6B4512; border-radius: 12px; padding: .7rem .9rem; font-size: .86rem; line-height: 1.5; margin-top: .6rem; }}

/* Statistik kecil */
.stat {{ background: #fff; border: 1px solid {C['line']}; border-radius: 14px; padding: 1rem 1.1rem; }}
.stat b {{ display: block; font-size: 1.6rem; font-weight: 800; color: {C['padi_dark']}; font-variant-numeric: tabular-nums; }}
.stat span {{ font-size: .85rem; color: {C['muted']}; }}

.stTabs [data-baseweb="tab-list"] {{ gap: .3rem; }}
.stTabs [data-baseweb="tab"] {{ font-weight: 600; }}
h2, h3 {{ letter-spacing: -.01em; }}

.mobile-only {{ display: none; }}

/* HP dan layar kecil */
@media (max-width: 640px) {{
  .block-container {{ padding: 1rem .8rem 2rem; }}
  .hero {{ padding: 1.3rem 1.2rem 1.2rem; border-radius: 14px; }}
  .hero h1 {{ font-size: 1.4rem; }}
  .hero p {{ font-size: .92rem; }}
  .hero .facts {{ gap: 1rem; }}
  .hero .fact b {{ font-size: 1rem; }}
  .result-crop {{ font-size: 2rem; }}
  .conf-num {{ font-size: 1.3rem; }}
  .fit-table {{ font-size: .8rem; }}
  .fit-table th, .fit-table td {{ padding: .4rem .25rem; }}
  .st-key-nav [role="radiogroup"] {{ flex-wrap: nowrap; overflow-x: auto; padding-bottom: .3rem; }}
  .st-key-nav [role="radiogroup"] label {{ white-space: nowrap; padding: .4rem .8rem; }}
  .stat b {{ font-size: 1.3rem; }}
  [data-testid="stNumberInput"] input {{ font-size: 16px; }}
  .mobile-only {{ display: block; text-align: center; font-weight: 600; color: {C['padi']}; margin-top: .6rem; }}
}}
</style>
"""


def plot_style(fig, height=360):
    fig.update_layout(
        height=height, font=dict(family=f"{FONT}, Segoe UI, Arial, sans-serif", color=C["ink"], size=13),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=20, t=20, b=10),
        hoverlabel=dict(font_family=FONT),
    )
    fig.update_xaxes(gridcolor="#E4EBE1", zeroline=False)
    fig.update_yaxes(gridcolor="#E4EBE1", zeroline=False)
    return fig


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------
@st.cache_resource
def load_models():
    models = {}
    for key in ["random_forest", "naive_bayes", "decision_tree"]:
        path = MODELS_DIR / f"{key}.pkl"
        if path.exists():
            with open(path, "rb") as f:
                models[key] = pickle.load(f)
    return models


@st.cache_data
def load_metrics():
    with open(OUTPUTS_DIR / "metrics.json") as f:
        return json.load(f)


@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH)


@st.cache_data
def crop_ranges(df):
    """Kisaran umum (persentil 5–95) setiap parameter per tanaman."""
    q = df.groupby("label")[FEATURE_ORDER].quantile([0.05, 0.95])
    med = df.groupby("label")[FEATURE_ORDER].median()
    return q, med


def translate_crop(name: str) -> str:
    return CROP_TRANSLATION.get(name, name.capitalize())


def fmt(v, step):
    return f"{v:.0f}" if step >= 1 else f"{v:.1f}".replace(".", ",")


def page_header(title, text, facts=None):
    facts_html = ""
    if facts:
        facts_html = '<div class="facts">' + "".join(
            f'<div class="fact"><b>{v}</b><span>{k}</span></div>' for k, v in facts
        ) + "</div>"
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{text}</p>{facts_html}</div>', unsafe_allow_html=True)


# ----------------------------------------------------------------------
# Halaman
# ----------------------------------------------------------------------
def main():
    st.markdown(CSS, unsafe_allow_html=True)
    models = load_models()
    data = load_metrics()
    metrics, metadata = data["metrics"], data["metadata"]
    df = load_dataset()

    # Navigasi atas (menggantikan sidebar, nyaman di laptop maupun HP)
    st.markdown('<div class="topbar"><div class="brand">🌾 Sistem Klasifikasi Lahan</div>'
                '<div class="brand-sub">Kelompok Tani Berkah Petani Mandiri, Borobudur</div></div>',
                unsafe_allow_html=True)
    page = st.radio("Menu", ["Prediksi tanaman", "Dataset", "Perbandingan model", "Tentang sistem"],
                    horizontal=True, label_visibility="collapsed", key="nav")

    if page == "Prediksi tanaman":
        render_prediction_page(models, metrics, metadata, df)
    elif page == "Dataset":
        render_dataset_page(df, metadata)
    elif page == "Perbandingan model":
        render_comparison_page(metrics, metadata)
    else:
        render_about_page(metrics, metadata)

    st.markdown('<div class="foot">Skripsi S1 Informatika, Universitas AMIKOM Yogyakarta. Elyas Subastiyan, 2026.</div>',
                unsafe_allow_html=True)


def apply_preset():
    choice = st.session_state.get("preset")
    if not choice or choice == "—":
        return
    if choice in LAHAN_BPM:
        vals = LAHAN_BPM[choice]
    else:
        crop = [c for c in CONTOH_TANAMAN if f"Contoh {translate_crop(c).lower()}" == choice][0]
        vals = st.session_state["_medians"].loc[crop].to_dict()
    for k, v in vals.items():
        step = PARAMS[k][4]
        st.session_state[f"in_{k}"] = float(round(v)) if step >= 1 else float(round(v, 1))
    st.session_state.pop("result", None)


def render_prediction_page(models, metrics, metadata, df):
    rf = metrics["random_forest"]
    page_header(
        "Rekomendasi jenis tanaman",
        "Masukkan hasil uji tanah dan data iklim lahan. Sistem memperkirakan tanaman yang paling sesuai "
        "menggunakan model Random Forest.",
        facts=[("akurasi pada data uji", f"{rf['accuracy']:.2f}%".replace(".", ",")),
               ("jenis tanaman", "22"), ("parameter lahan", "7")],
    )
    q, med = crop_ranges(df)
    st.session_state["_medians"] = med

    for k, (_, _, lo, hi, step, _) in PARAMS.items():
        st.session_state.setdefault(f"in_{k}", float(LAHAN_BPM["Titik 1 (sawah utara)"][k]))

    col_form, col_result = st.columns([1, 1.15], gap="large")

    with col_form:
        with st.container(border=True):
            st.markdown('<p class="card-title">Data lahan</p>'
                        '<p class="card-sub">Pilih data yang sudah ada untuk mengisi otomatis, atau ketik nilainya sendiri.</p>',
                        unsafe_allow_html=True)
            options = ["—"] + list(LAHAN_BPM) + [f"Contoh {translate_crop(c).lower()}" for c in CONTOH_TANAMAN]
            st.selectbox("Isi otomatis dari", options, key="preset", on_change=apply_preset)

            st.markdown('<span class="group-chip tanah">● Kondisi tanah</span>', unsafe_allow_html=True)
            for i, k in enumerate(["N", "P", "K", "ph"]):
                if i % 2 == 0:
                    a, b = st.columns(2)
                label, unit, lo, hi, step, _ = PARAMS[k]
                with (a if i % 2 == 0 else b):
                    st.number_input(f"{label}{f' ({unit})' if unit else ''}", min_value=lo, max_value=hi,
                                    step=step, key=f"in_{k}", format="%.0f" if step >= 1 else "%.1f",
                                    help=f"Rentang {fmt(lo, step)}–{fmt(hi, step)}")

            st.markdown('<span class="group-chip iklim">● Iklim</span>', unsafe_allow_html=True)
            for i, k in enumerate(["temperature", "humidity", "rainfall"]):
                if i % 2 == 0:
                    a, b = st.columns(2)
                label, unit, lo, hi, step, _ = PARAMS[k]
                hint = "Rata-rata curah hujan bulanan" if k == "rainfall" else f"Rentang {fmt(lo, step)}–{fmt(hi, step)}"
                with (a if i % 2 == 0 else b):
                    st.number_input(f"{label} ({unit})", min_value=lo, max_value=hi, step=step,
                                    key=f"in_{k}", format="%.1f", help=hint)

            if st.button("Tampilkan rekomendasi", type="primary", use_container_width=True):
                vals = {k: st.session_state[f"in_{k}"] for k in FEATURE_ORDER}
                X = pd.DataFrame([[vals[k] for k in metadata["feature_names"]]], columns=metadata["feature_names"])
                model = models["random_forest"]
                proba = model.predict_proba(X)[0]
                order = np.argsort(proba)[::-1][:3]
                st.session_state["result"] = dict(vals=vals, top=[(model.classes_[i], float(proba[i])) for i in order])
            if st.session_state.get("result"):
                st.markdown('<div class="mobile-only">Hasil rekomendasi ada di bawah ↓</div>', unsafe_allow_html=True)

    with col_result:
        with st.container(border=True):
            st.markdown('<p class="card-title">Hasil rekomendasi</p>', unsafe_allow_html=True)
            res = st.session_state.get("result")
            if not res:
                st.markdown('<div class="empty"><b>Belum ada hasil</b>Isi data lahan di sebelah kiri, lalu pilih '
                            '<i>Tampilkan rekomendasi</i>.</div>', unsafe_allow_html=True)
            else:
                render_result(res, q)

    with st.container(border=True):
        st.markdown('<p class="card-title">Parameter yang paling menentukan hasil</p>'
                    '<p class="card-sub">Feature importance model Random Forest. Semakin panjang batang, semakin besar '
                    'pengaruh parameter terhadap rekomendasi.</p>', unsafe_allow_html=True)
        fi = pd.DataFrame(metadata["feature_importance"]).sort_values("importance")
        group_color = {k: (C["tanah"] if PARAMS[k][5] == "tanah" else C["hujan"]) for k in PARAMS}
        fig = go.Figure(go.Bar(
            x=fi["importance"], y=[PARAMS[f][0] for f in fi["feature"]], orientation="h",
            marker_color=[group_color[f] for f in fi["feature"]],
            text=[f"{v:.1f}%".replace(".", ",") for v in fi["importance"]], textposition="outside",
            hovertemplate="%{y}: %{x:.2f}%<extra></extra>",
        ))
        fig.update_xaxes(title="Tingkat kepentingan (%)", range=[0, fi["importance"].max() * 1.18])
        st.plotly_chart(plot_style(fig, 320), use_container_width=True, config={"displayModeBar": False})
        st.markdown(f'<span class="group-chip tanah">● Parameter tanah</span>&nbsp; '
                    f'<span class="group-chip iklim">● Parameter iklim</span>', unsafe_allow_html=True)


def render_result(res, q):
    crop, p = res["top"][0]
    pct = p * 100
    if pct >= 70:
        level, note = "tinggi", "Model sangat yakin. Kondisi lahan sangat mirip dengan data tanaman ini."
    elif pct >= 40:
        level, note = "sedang", "Model cukup yakin, tetapi beberapa tanaman lain juga mungkin sesuai."
    else:
        level, note = "rendah", ("Kondisi lahan mirip dengan beberapa tanaman sekaligus. Pertimbangkan juga tanaman "
                                 "lain di daftar dan pengalaman petani setempat.")

    st.markdown(
        f'<div class="result-label">Tanaman yang paling sesuai</div>'
        f'<div class="result-crop">{translate_crop(crop)}</div>'
        f'<div class="conf"><span class="conf-num">{pct:.1f}%</span>'
        f'<span class="badge {level}">Keyakinan {level}</span></div>'
        f'<div class="conf-note">{note}</div>'.replace(f"{pct:.1f}%", f"{pct:.1f}%".replace(".", ",")),
        unsafe_allow_html=True,
    )

    rows = "".join(
        f'<div class="rank"><span class="no">{i}</span><div><div class="name">{translate_crop(c)}</div>'
        f'<div class="bar"><i style="width:{max(v*100, 1):.1f}%"></i></div></div>'
        f'<span class="pct">{v*100:.1f}%</span></div>'.replace(f"{v*100:.1f}%</span>", f"{v*100:.1f}%</span>".replace(".", ","))
        for i, (c, v) in enumerate(res["top"], 1)
    )
    st.markdown(f'<p class="card-title" style="margin-top:.4rem">Tiga tanaman teratas</p>{rows}', unsafe_allow_html=True)

    lo, hi = q.loc[(crop, 0.05)], q.loc[(crop, 0.95)]
    body, n_out = "", 0
    for k in ["N", "P", "K", "ph", "temperature", "humidity", "rainfall"]:
        label, unit, _, _, step, _ = PARAMS[k]
        v = res["vals"][k]
        inside = lo[k] <= v <= hi[k]
        n_out += not inside
        status = '<span class="ok">✓ Sesuai</span>' if inside else (
            '<span class="out">↓ Di bawah</span>' if v < lo[k] else '<span class="out">↑ Di atas</span>')
        body += (f"<tr><td>{label}</td><td>{fmt(v, step)} {unit}</td>"
                 f"<td>{fmt(lo[k], step)}–{fmt(hi[k], step)} {unit}</td><td>{status}</td></tr>")
    st.markdown(
        f'<p class="card-title" style="margin-top:1.1rem">Kecocokan dengan kisaran {translate_crop(crop).lower()}</p>'
        f'<p class="card-sub" style="margin-bottom:.2rem">Kisaran umum = persentil 5–95 tanaman ini pada dataset. '
        f'{"Semua parameter berada dalam kisaran." if n_out == 0 else f"{n_out} parameter berada di luar kisaran."}</p>'
        f'<div style="overflow-x:auto"><table class="fit-table"><tr><th>Parameter</th><th>Lahan Anda</th><th>Kisaran umum</th><th>Status</th></tr>'
        f'{body}</table></div>',
        unsafe_allow_html=True,
    )
    if res["vals"]["rainfall"] < 20.21:
        st.markdown('<div class="note">Curah hujan di bawah 20,2 mm berada di luar rentang data latih. '
                    'Gunakan rata-rata curah hujan bulanan selama setahun agar hasil lebih mewakili kondisi lahan.</div>',
                    unsafe_allow_html=True)


def render_dataset_page(df, metadata):
    page_header("Dataset pelatihan",
                "Model dilatih dengan Crop Recommendation Dataset dari Kaggle, berisi kondisi tanah dan iklim "
                "untuk 22 jenis tanaman.")
    cols = st.columns(4)
    stats = [(f"{metadata['n_samples']:,}".replace(",", "."), "baris data"),
             (metadata["n_classes"], "jenis tanaman"),
             (len(metadata["feature_names"]), "parameter lahan"),
             (f"{int((1-metadata['test_size'])*100)} : {int(metadata['test_size']*100)}", "data latih : data uji")]
    for col, (v, t) in zip(cols, stats):
        col.markdown(f'<div class="stat"><b>{v}</b><span>{t}</span></div>', unsafe_allow_html=True)
    st.write("")

    with st.container(border=True):
        st.markdown('<p class="card-title">Isi dataset</p>', unsafe_allow_html=True)
        tab1, tab2, tab3 = st.tabs(["Sebaran parameter", "Jumlah data per tanaman", "Pratinjau data"])
        with tab1:
            feat = st.selectbox("Parameter", FEATURE_ORDER, format_func=lambda k: PARAMS[k][0])
            d2 = df.assign(Tanaman=df["label"].map(translate_crop))
            order = d2.groupby("Tanaman")[feat].median().sort_values().index.tolist()
            fig = px.box(d2, x=feat, y="Tanaman", category_orders={"Tanaman": order},
                         color_discrete_sequence=[C["tanah"] if PARAMS[feat][5] == "tanah" else C["hujan"]])
            fig.update_xaxes(title=f"{PARAMS[feat][0]} {('(' + PARAMS[feat][1] + ')') if PARAMS[feat][1] else ''}")
            fig.update_yaxes(title="")
            st.plotly_chart(plot_style(fig, 640), use_container_width=True, config={"displayModeBar": False})
        with tab2:
            cc = df["label"].map(translate_crop).value_counts().sort_index()
            fig = go.Figure(go.Bar(x=cc.index, y=cc.values, marker_color=C["padi"]))
            fig.update_yaxes(title="Jumlah data")
            st.plotly_chart(plot_style(fig, 380), use_container_width=True, config={"displayModeBar": False})
            st.caption("Setiap tanaman memiliki 100 data, sehingga dataset seimbang.")
        with tab3:
            show = df.copy()
            show["label"] = show["label"].map(translate_crop)
            show.columns = ["N", "P", "K", "Suhu (°C)", "Kelembapan (%)", "pH", "Curah hujan (mm)", "Tanaman"]
            st.dataframe(show, use_container_width=True, height=420, hide_index=True)


def render_comparison_page(metrics, metadata):
    page_header("Perbandingan model",
                "Random Forest dibandingkan dengan Naive Bayes dan Decision Tree pada 440 data uji yang sama.")
    names = {"random_forest": "Random Forest", "naive_bayes": "Naive Bayes", "decision_tree": "Decision Tree"}
    colors = {"random_forest": C["padi"], "naive_bayes": C["hujan"], "decision_tree": C["tanah"]}

    cols = st.columns(3)
    for col, (k, m) in zip(cols, metrics.items()):
        col.markdown(
            f'<div class="stat" style="border-top:4px solid {colors[k]}"><span>{names[k]}</span>'
            f'<b>{m["accuracy"]:.2f}%</b><span>accuracy data uji · validasi silang {m["cv_mean_accuracy"]:.2f} ± '
            f'{m["cv_std_accuracy"]:.2f}</span></div>'.replace(".", ",").replace(" · ", "<br>"),
            unsafe_allow_html=True)
    st.write("")

    with st.container(border=True):
        st.markdown('<p class="card-title">Metrik evaluasi</p>', unsafe_allow_html=True)
        rows = []
        for k, m in metrics.items():
            for lab, key in [("Accuracy", "accuracy"), ("Precision", "precision"), ("Recall", "recall"), ("F1-score", "f1_score")]:
                rows.append(dict(Model=names[k], Metrik=lab, Nilai=m[key]))
        mdf = pd.DataFrame(rows)
        fig = px.bar(mdf, x="Metrik", y="Nilai", color="Model", barmode="group", text="Nilai",
                     color_discrete_map={names[k]: colors[k] for k in names})
        fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
        fig.update_yaxes(range=[96, 100.4], title="Nilai (%)")
        fig.update_layout(legend=dict(orientation="h", y=1.12, x=0, title=""))
        st.plotly_chart(plot_style(fig, 400), use_container_width=True, config={"displayModeBar": False})

    with st.container(border=True):
        st.markdown('<p class="card-title">Confusion matrix</p><p class="card-sub">Baris adalah tanaman sebenarnya, kolom '
                    'adalah hasil prediksi. Angka di luar diagonal menunjukkan kesalahan klasifikasi.</p>',
                    unsafe_allow_html=True)
        choice = st.selectbox("Model", list(metrics.keys()), format_func=lambda k: names[k])
        cm = np.array(metrics[choice]["confusion_matrix"])
        labels = [translate_crop(c) for c in metadata["class_labels"]]
        fig = go.Figure(go.Heatmap(
            z=cm, x=labels, y=labels, colorscale=[[0, "#FFFFFF"], [0.05, C["padi_soft"]], [1, C["padi_dark"]]],
            showscale=False, text=np.where(cm > 0, cm, ""), texttemplate="%{text}",
            hovertemplate="Sebenarnya: %{y}<br>Prediksi: %{x}<br>Jumlah: %{z}<extra></extra>",
        ))
        fig.update_xaxes(title="Prediksi", tickangle=-45)
        fig.update_yaxes(title="Sebenarnya", autorange="reversed")
        st.plotly_chart(plot_style(fig, 680), use_container_width=True, config={"displayModeBar": False})


def render_about_page(metrics, metadata):
    page_header("Tentang sistem",
                "Alat bantu bagi Kelompok Tani Berkah Petani Mandiri, Dusun Kamal, Desa Giritengah, Kecamatan "
                "Borobudur, untuk menilai kesesuaian lahan sebelum memilih tanaman.")
    a, b = st.columns(2, gap="large")
    with a:
        with st.container(border=True):
            st.markdown('<p class="card-title">Cara kerja</p>', unsafe_allow_html=True)
            st.markdown(
                "1. Data 2.200 sampel dari 22 jenis tanaman dibagi menjadi data latih dan data uji (80:20).\n"
                "2. Model Random Forest dengan 200 pohon dilatih pada data latih.\n"
                "3. Kinerja diuji dengan accuracy, precision, recall, dan F1-score, lalu dibandingkan dengan "
                "Naive Bayes dan Decision Tree.\n"
                "4. Saat digunakan, model menghitung peluang setiap tanaman dari tujuh parameter lahan dan "
                "menampilkan tiga tanaman dengan peluang tertinggi."
            )
    with b:
        with st.container(border=True):
            st.markdown('<p class="card-title">Hal yang perlu diperhatikan</p>', unsafe_allow_html=True)
            st.markdown(
                "- Rekomendasi hanya mencakup 22 tanaman pada dataset. Tanaman seperti cabai dan sawi belum termasuk.\n"
                "- Gunakan rata-rata curah hujan bulanan selama setahun, bukan curah hujan satu bulan.\n"
                "- Hasil sistem adalah bahan pertimbangan. Keputusan tetap mempertimbangkan pengalaman petani "
                "dan penyuluh setempat."
            )
    with st.container(border=True):
        st.markdown('<p class="card-title">Sumber data</p>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        src = [
            (c1, "tanah", "Dataset pelatihan", "Crop Recommendation Dataset (Kaggle), 2.200 data dari 22 jenis tanaman."),
            (c2, "tanah", "Data lahan", "BPP Kecamatan Borobudur, lima titik lahan Kelompok Tani BPM, 4 Juni 2026."),
            (c3, "iklim", "Curah hujan", "BMKG, Stasiun Klimatologi DI Yogyakarta, rata-rata bulanan Juli 2025 sampai Juni 2026."),
        ]
        for col, grp, title, text in src:
            col.markdown(f'<span class="group-chip {grp}">● {title}</span><p class="card-sub">{text}</p>',
                         unsafe_allow_html=True)


if __name__ == "__main__":
    main()
