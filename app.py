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
    "bg": "#F4F6F8",
    "ink": "#212529",
    "muted": "#6C757D",
    "line": "#DEE2E6",
    "panel_head": "#F8F9FA",
    "primary": "#2E7D32",
    "primary_dark": "#1B5E20",
    "tanah": "#8D6E63",
    "hujan": "#1E88E5",
}
FONT_STACK = "'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"
FONT = "Segoe UI, Roboto, Helvetica Neue, Arial, sans-serif"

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
CSS = f"""
<style>
html, body, [class*="css"], .stApp, .stMarkdown, button, input, select, textarea {{
  font-family: {FONT_STACK};
}}
.stApp {{ background: {C['bg']}; color: {C['ink']}; }}
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {{ visibility: hidden; height: 0; }}
header[data-testid="stHeader"] {{ display: none; }}
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"] {{ display: none !important; }}
.block-container {{ padding-top: 0; padding-bottom: 2rem; max-width: 1200px; }}

/* Navbar */
.navbar {{ background: {C['primary']}; color: #fff; padding: .75rem 0; display: flex;
  box-shadow: 0 0 0 100vmax {C['primary']}; clip-path: inset(0 -100vmax);
  align-items: center; justify-content: space-between; gap: 1rem; }}
.navbar .title {{ font-weight: 700; font-size: 1.05rem; letter-spacing: .01em; }}
.navbar .inst {{ font-size: .82rem; opacity: .85; }}
.st-key-nav {{ background: #fff; margin-bottom: 1.2rem; box-shadow: 0 0 0 100vmax #fff, 0 1px 0 100vmax {C['line']};
  clip-path: inset(0 -100vmax -1px); }}
.st-key-nav [role="radiogroup"] {{ gap: 0; flex-wrap: wrap; }}
.st-key-nav [role="radiogroup"] label {{ padding: .7rem 1rem; margin: 0; border-bottom: 3px solid transparent; border-radius: 0; }}
.st-key-nav [role="radiogroup"] label div:not(:has(p)) {{ display: none; }}
.st-key-nav [role="radiogroup"] label p {{ font-size: .93rem; color: {C['muted']}; font-weight: 500; }}
.st-key-nav [role="radiogroup"] label:hover p {{ color: {C['primary']}; }}
.st-key-nav [role="radiogroup"] label:has(input:checked) {{ border-bottom-color: {C['primary']}; }}
.st-key-nav [role="radiogroup"] label:has(input:checked) p {{ color: {C['primary']}; font-weight: 600; }}

/* Judul halaman */
.crumb {{ font-size: .82rem; color: {C['muted']}; margin-bottom: .2rem; }}
.page-title {{ font-size: 1.45rem; font-weight: 700; margin: 0 0 .25rem; color: {C['ink']}; }}
.page-desc {{ font-size: .92rem; color: {C['muted']}; margin: 0 0 1.1rem; max-width: 75ch; }}

/* Panel */
[data-testid="stVerticalBlockBorderWrapper"]:has(.card-title),
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .card-title) {{
  background: #fff; border-color: {C['line']} !important; border-radius: 6px !important;
  box-shadow: 0 1px 2px rgba(16,24,40,.04);
}}
.card-title {{ font-weight: 600; font-size: .98rem; color: {C['ink']}; background: {C['panel_head']};
  border-bottom: 1px solid {C['line']}; margin: -15px 0 .9rem -15px !important; width: calc(100% + 30px);
  padding: .7rem 15px; border-radius: 6px 6px 0 0; }}
.card-sub {{ font-size: .86rem; color: {C['muted']}; margin: 0 0 .8rem; line-height: 1.5; }}
.legend {{ font-size: .84rem; font-weight: 600; color: {C['ink']}; border-bottom: 1px solid {C['line']};
  padding-bottom: .3rem; margin: .7rem 0 .4rem; }}

/* Input */
[data-testid="stNumberInput"] input {{ font-variant-numeric: tabular-nums; }}
[data-testid="stNumberInput"] label p, [data-testid="stSelectbox"] label p {{ font-size: .86rem; color: {C['ink']}; }}
.stButton > button {{ border-radius: 4px; font-weight: 500; }}
.stButton > button[kind="primary"] {{ background: {C['primary']}; border-color: {C['primary']}; }}
.stButton > button[kind="primary"]:hover {{ background: {C['primary_dark']}; border-color: {C['primary_dark']}; }}

/* Hasil */
.alert {{ border: 1px solid; border-radius: 4px; padding: .8rem 1rem; margin-bottom: .9rem; font-size: .92rem; line-height: 1.5; }}
.alert.success {{ background: #EAF4EC; border-color: #BFDCC6; color: #1E4D2B; }}
.alert.info {{ background: #EAF1F8; border-color: #BCD3EA; color: #1F3F5E; }}
.alert.warning {{ background: #FFF6E0; border-color: #F0D9A0; color: #6B4A0E; }}
.alert b.crop {{ font-size: 1.25rem; }}
.badge {{ display: inline-block; font-size: .75rem; font-weight: 600; padding: .15rem .45rem; border-radius: 3px; color: #fff; vertical-align: middle; }}
.badge.tinggi {{ background: {C['primary']}; }}
.badge.sedang {{ background: #2F6E9E; }}
.badge.rendah {{ background: #B7791F; }}

.tbl {{ width: 100%; border-collapse: collapse; font-size: .87rem; margin: .2rem 0 .9rem; }}
.tbl th {{ text-align: left; background: {C['panel_head']}; color: {C['ink']}; font-weight: 600; padding: .5rem .55rem; border: 1px solid {C['line']}; }}
.tbl td {{ padding: .5rem .55rem; border: 1px solid {C['line']}; font-variant-numeric: tabular-nums; vertical-align: middle; }}
.tbl td.num {{ text-align: right; }}
.progress {{ height: 8px; background: #E9ECEF; border-radius: 4px; overflow: hidden; min-width: 80px; }}
.progress i {{ display: block; height: 100%; background: {C['primary']}; }}
.ok {{ color: {C['primary']}; font-weight: 600; }}
.out {{ color: #B7791F; font-weight: 600; }}
.subhead {{ font-weight: 600; font-size: .9rem; margin: .4rem 0 .3rem; }}
.empty {{ color: {C['muted']}; font-size: .9rem; padding: 1.4rem .2rem; }}

/* Kotak statistik */
.stat {{ background: #fff; border: 1px solid {C['line']}; border-left: 4px solid {C['primary']}; border-radius: 4px; padding: .8rem 1rem; }}
.stat span {{ display: block; font-size: .8rem; color: {C['muted']}; }}
.stat b {{ display: block; font-size: 1.35rem; font-weight: 700; color: {C['ink']}; font-variant-numeric: tabular-nums; }}
.src {{ font-size: .88rem; line-height: 1.55; }}
.src b {{ display: block; }}

.foot {{ border-top: 1px solid {C['line']}; margin-top: 2rem; padding-top: .9rem; font-size: .8rem; color: {C['muted']}; text-align: center; }}
.mobile-only {{ display: none; }}

@media (max-width: 640px) {{
  .block-container {{ padding: 0 .8rem 1.5rem; }}
  .navbar {{ flex-direction: column; align-items: flex-start; gap: .1rem; }}
  .st-key-nav [role="radiogroup"] {{ flex-wrap: nowrap; overflow-x: auto; }}
  .st-key-nav [role="radiogroup"] label {{ white-space: nowrap; padding: .6rem .75rem; }}
  .page-title {{ font-size: 1.2rem; }}
  .tbl {{ font-size: .8rem; }}
  .tbl th, .tbl td {{ padding: .4rem .35rem; }}
  [data-testid="stNumberInput"] input {{ font-size: 16px; }}
  .mobile-only {{ display: block; text-align: center; font-size: .88rem; color: {C['primary']}; margin-top: .5rem; }}
}}
</style>
"""


def plot_style(fig, height=360):
    fig.update_layout(
        height=height, font=dict(family=FONT, color=C["ink"], size=12),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=20, t=20, b=10),
        hoverlabel=dict(font_family=FONT),
    )
    fig.update_xaxes(gridcolor="#E9ECEF", zeroline=False)
    fig.update_yaxes(gridcolor="#E9ECEF", zeroline=False)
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


def page_header(crumb, title, text):
    st.markdown(f'<div class="crumb">Beranda / {crumb}</div><div class="page-title">{title}</div>'
                f'<p class="page-desc">{text}</p>', unsafe_allow_html=True)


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
    st.markdown('<div class="navbar"><div class="title">Sistem Klasifikasi Kesesuaian Lahan</div>'
                '<div class="inst">Kelompok Tani Berkah Petani Mandiri, Kecamatan Borobudur</div></div>',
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

    st.markdown('<div class="foot">Sistem Klasifikasi Kesesuaian Lahan untuk Rekomendasi Jenis Tanaman. '
                'Skripsi S1 Informatika, Universitas AMIKOM Yogyakarta, 2026.</div>',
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


def reset_form():
    for k in FEATURE_ORDER:
        st.session_state[f"in_{k}"] = float(LAHAN_BPM["Titik 1 (sawah utara)"][k])
    st.session_state["preset"] = "—"
    st.session_state.pop("result", None)


def render_prediction_page(models, metrics, metadata, df):
    page_header("Prediksi Tanaman", "Prediksi jenis tanaman",
                "Isi data hasil uji tanah dan data iklim lahan, lalu tekan Prediksi. Sistem menampilkan jenis "
                "tanaman yang paling sesuai menurut model Random Forest beserta probabilitasnya.")
    q, med = crop_ranges(df)
    st.session_state["_medians"] = med
    for k in FEATURE_ORDER:
        st.session_state.setdefault(f"in_{k}", float(LAHAN_BPM["Titik 1 (sawah utara)"][k]))

    col_form, col_result = st.columns([1, 1.2], gap="medium")

    with col_form:
        with st.container(border=True):
            st.markdown('<p class="card-title">Form input data lahan</p>', unsafe_allow_html=True)
            options = ["—"] + list(LAHAN_BPM) + [f"Contoh {translate_crop(c).lower()}" for c in CONTOH_TANAMAN]
            st.selectbox("Gunakan data tersimpan (opsional)", options, key="preset", on_change=apply_preset)

            st.markdown('<div class="legend">Data tanah</div>', unsafe_allow_html=True)
            for i, k in enumerate(["N", "P", "K", "ph"]):
                if i % 2 == 0:
                    a, b = st.columns(2)
                label, unit, lo, hi, step, _ = PARAMS[k]
                with (a if i % 2 == 0 else b):
                    st.number_input(f"{label}{f' ({unit})' if unit else ''}", min_value=lo, max_value=hi,
                                    step=step, key=f"in_{k}", format="%.0f" if step >= 1 else "%.1f",
                                    help=f"Rentang {fmt(lo, step)}–{fmt(hi, step)}")

            st.markdown('<div class="legend">Data iklim</div>', unsafe_allow_html=True)
            for i, k in enumerate(["temperature", "humidity", "rainfall"]):
                if i % 2 == 0:
                    a, b = st.columns(2)
                label, unit, lo, hi, step, _ = PARAMS[k]
                hint = "Rata-rata curah hujan bulanan" if k == "rainfall" else f"Rentang {fmt(lo, step)}–{fmt(hi, step)}"
                with (a if i % 2 == 0 else b):
                    st.number_input(f"{label} ({unit})", min_value=lo, max_value=hi, step=step,
                                    key=f"in_{k}", format="%.1f", help=hint)

            b1, b2 = st.columns([2, 1])
            run = b1.button("Prediksi", type="primary", use_container_width=True)
            b2.button("Reset", use_container_width=True, on_click=reset_form)
            if run:
                vals = {k: st.session_state[f"in_{k}"] for k in FEATURE_ORDER}
                X = pd.DataFrame([[vals[k] for k in metadata["feature_names"]]], columns=metadata["feature_names"])
                model = models["random_forest"]
                proba = model.predict_proba(X)[0]
                order = np.argsort(proba)[::-1][:3]
                st.session_state["result"] = dict(vals=vals, top=[(model.classes_[i], float(proba[i])) for i in order])
            if st.session_state.get("result"):
                st.markdown('<div class="mobile-only">Hasil prediksi ada di bawah ↓</div>', unsafe_allow_html=True)

    with col_result:
        with st.container(border=True):
            st.markdown('<p class="card-title">Hasil prediksi</p>', unsafe_allow_html=True)
            res = st.session_state.get("result")
            if not res:
                st.markdown('<div class="empty">Belum ada hasil. Isi form data lahan, lalu tekan <b>Prediksi</b>.</div>',
                            unsafe_allow_html=True)
            else:
                render_result(res, q)

    with st.container(border=True):
        st.markdown('<p class="card-title">Feature importance</p>'
                    '<p class="card-sub">Besarnya pengaruh setiap parameter terhadap hasil prediksi model Random Forest.</p>',
                    unsafe_allow_html=True)
        fi = pd.DataFrame(metadata["feature_importance"]).sort_values("importance")
        fig = go.Figure(go.Bar(
            x=fi["importance"], y=[PARAMS[f][0] for f in fi["feature"]], orientation="h",
            marker_color=C["primary"],
            text=[f"{v:.2f}%".replace(".", ",") for v in fi["importance"]], textposition="outside",
            hovertemplate="%{y}: %{x:.2f}%<extra></extra>", cliponaxis=False,
        ))
        fig.update_xaxes(title="Tingkat kepentingan (%)", range=[0, fi["importance"].max() * 1.3])
        st.plotly_chart(plot_style(fig, 300), use_container_width=True, config={"displayModeBar": False})


def pct(v):
    return f"{v * 100:.1f}%".replace(".", ",")


def render_result(res, q):
    crop, p = res["top"][0]
    if p >= 0.70:
        level, note = "tinggi", "Kondisi lahan sangat mirip dengan data tanaman ini."
    elif p >= 0.40:
        level, note = "sedang", "Beberapa tanaman lain juga memiliki peluang yang cukup besar."
    else:
        level, note = "rendah", ("Peluang tersebar pada beberapa tanaman. Pertimbangkan juga tanaman lain pada tabel "
                                 "dan pengalaman petani setempat.")
    box = "success" if level == "tinggi" else ("info" if level == "sedang" else "warning")
    st.markdown(
        f'<div class="alert {box}">Rekomendasi tanaman: <b class="crop">{translate_crop(crop)}</b><br>'
        f'Probabilitas {pct(p)} &nbsp;<span class="badge {level}">Keyakinan {level}</span><br>{note}</div>',
        unsafe_allow_html=True)

    rows = "".join(
        f'<tr><td>{i}</td><td>{translate_crop(c)}</td><td class="num">{pct(v)}</td>'
        f'<td><div class="progress"><i style="width:{max(v*100, 1):.1f}%"></i></div></td></tr>'
        for i, (c, v) in enumerate(res["top"], 1))
    st.markdown('<div class="subhead">Tiga tanaman dengan probabilitas tertinggi</div>'
                '<div style="overflow-x:auto"><table class="tbl"><tr><th style="width:2.5rem">No</th><th>Tanaman</th>'
                f'<th style="width:6rem">Probabilitas</th><th></th></tr>{rows}</table></div>', unsafe_allow_html=True)

    lo, hi = q.loc[(crop, 0.05)], q.loc[(crop, 0.95)]
    body = ""
    for k in ["N", "P", "K", "ph", "temperature", "humidity", "rainfall"]:
        label, unit, _, _, step, _ = PARAMS[k]
        v = res["vals"][k]
        status = ('<span class="ok">Sesuai</span>' if lo[k] <= v <= hi[k] else
                  '<span class="out">Di bawah kisaran</span>' if v < lo[k] else '<span class="out">Di atas kisaran</span>')
        body += (f"<tr><td>{label}</td><td class='num'>{fmt(v, step)} {unit}</td>"
                 f"<td class='num'>{fmt(lo[k], step)}–{fmt(hi[k], step)} {unit}</td><td>{status}</td></tr>")
    st.markdown(f'<div class="subhead">Perbandingan data lahan dengan kisaran umum {translate_crop(crop).lower()}</div>'
                '<div style="overflow-x:auto"><table class="tbl"><tr><th>Parameter</th><th>Data lahan</th>'
                f'<th>Kisaran umum*</th><th>Status</th></tr>{body}</table></div>'
                '<p class="card-sub">*Persentil 5 sampai 95 tanaman tersebut pada dataset pelatihan.</p>',
                unsafe_allow_html=True)
    if res["vals"]["rainfall"] < 20.21:
        st.markdown('<div class="alert warning">Curah hujan di bawah 20,2 mm berada di luar rentang data latih. '
                    'Gunakan rata-rata curah hujan bulanan selama setahun.</div>', unsafe_allow_html=True)


def render_dataset_page(df, metadata):
    page_header("Dataset", "Dataset pelatihan",
                "Model dilatih dengan Crop Recommendation Dataset dari Kaggle, berisi kondisi tanah dan iklim "
                "untuk 22 jenis tanaman.")
    cols = st.columns(4)
    stats = [(f"{metadata['n_samples']:,}".replace(",", "."), "baris data"),
             (metadata["n_classes"], "jenis tanaman"),
             (len(metadata["feature_names"]), "parameter lahan"),
             (f"{int((1-metadata['test_size'])*100)} : {int(metadata['test_size']*100)}", "data latih : data uji")]
    for col, (v, t) in zip(cols, stats):
        col.markdown(f'<div class="stat"><span>{t}</span><b>{v}</b></div>', unsafe_allow_html=True)
    st.write("")

    with st.container(border=True):
        st.markdown('<p class="card-title">Isi dataset</p>', unsafe_allow_html=True)
        tab1, tab2, tab3 = st.tabs(["Sebaran parameter", "Jumlah data per tanaman", "Pratinjau data"])
        with tab1:
            feat = st.selectbox("Parameter", FEATURE_ORDER, format_func=lambda k: PARAMS[k][0])
            d2 = df.assign(Tanaman=df["label"].map(translate_crop))
            order = d2.groupby("Tanaman")[feat].median().sort_values().index.tolist()
            fig = px.box(d2, x=feat, y="Tanaman", category_orders={"Tanaman": order},
                         color_discrete_sequence=[C["primary"]])
            fig.update_xaxes(title=f"{PARAMS[feat][0]} {('(' + PARAMS[feat][1] + ')') if PARAMS[feat][1] else ''}")
            fig.update_yaxes(title="")
            st.plotly_chart(plot_style(fig, 640), use_container_width=True, config={"displayModeBar": False})
        with tab2:
            cc = df["label"].map(translate_crop).value_counts().sort_index()
            fig = go.Figure(go.Bar(x=cc.index, y=cc.values, marker_color=C["primary"]))
            fig.update_yaxes(title="Jumlah data")
            st.plotly_chart(plot_style(fig, 380), use_container_width=True, config={"displayModeBar": False})
            st.caption("Setiap tanaman memiliki 100 data, sehingga dataset seimbang.")
        with tab3:
            show = df.copy()
            show["label"] = show["label"].map(translate_crop)
            show.columns = ["N", "P", "K", "Suhu (°C)", "Kelembapan (%)", "pH", "Curah hujan (mm)", "Tanaman"]
            st.dataframe(show, use_container_width=True, height=420, hide_index=True)


def render_comparison_page(metrics, metadata):
    page_header("Perbandingan Model", "Perbandingan model",
                "Random Forest dibandingkan dengan Naive Bayes dan Decision Tree pada 440 data uji yang sama.")
    names = {"random_forest": "Random Forest", "naive_bayes": "Naive Bayes", "decision_tree": "Decision Tree"}
    colors = {"random_forest": C["primary"], "naive_bayes": "#1E88E5", "decision_tree": "#8D6E63"}

    cols = st.columns(3)
    for col, (k, m) in zip(cols, metrics.items()):
        col.markdown(
            f'<div class="stat" style="border-left-color:{colors[k]}"><span>{names[k]}, accuracy data uji</span>'
            f'<b>{m["accuracy"]:.2f}%</b><span>Validasi silang {m["cv_mean_accuracy"]:.2f} ± '
            f'{m["cv_std_accuracy"]:.2f}%</span></div>'.replace(".", ","),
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
            z=cm, x=labels, y=labels, colorscale=[[0, "#FFFFFF"], [0.05, "#DCEDDC"], [1, C["primary_dark"]]],
            showscale=False, text=np.where(cm > 0, cm, ""), texttemplate="%{text}",
            hovertemplate="Sebenarnya: %{y}<br>Prediksi: %{x}<br>Jumlah: %{z}<extra></extra>",
        ))
        fig.update_xaxes(title="Prediksi", tickangle=-45)
        fig.update_yaxes(title="Sebenarnya", autorange="reversed")
        st.plotly_chart(plot_style(fig, 680), use_container_width=True, config={"displayModeBar": False})


def render_about_page(metrics, metadata):
    page_header("Tentang Sistem", "Tentang sistem",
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
            col.markdown(f'<div class="src"><b>{title}</b>{text}</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
