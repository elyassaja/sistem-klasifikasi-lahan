"""
Sistem Klasifikasi Kesesuaian Lahan untuk Rekomendasi Jenis Tanaman
Menggunakan Algoritma Random Forest

Versi dashboard menggunakan Dash (Plotly Dash) — alternatif dari app.py (Streamlit).
Fungsinya setara: halaman Prediksi, Dataset, Perbandingan Model, dan Tentang.

Jalankan dengan: python app_dash.py
Lalu buka: http://127.0.0.1:8050
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, dcc, html, Input, Output, State, dash_table
import dash_bootstrap_components as dbc

BASE_DIR = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
DATA_PATH = BASE_DIR / "data" / "Crop_recommendation.csv"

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


def translate_crop(name: str) -> str:
    return CROP_TRANSLATION.get(name, name.capitalize())


# ----------------------------------------------------------------------
# Load data & model sekali di awal (bukan tiap callback, biar cepat)
# ----------------------------------------------------------------------
with open(OUTPUTS_DIR / "metrics.json") as f:
    _data = json.load(f)
METRICS = _data["metrics"]
METADATA = _data["metadata"]

MODELS = {}
for key in ["random_forest", "naive_bayes", "decision_tree"]:
    path = MODELS_DIR / f"{key}.pkl"
    if path.exists():
        with open(path, "rb") as f:
            MODELS[key] = pickle.load(f)

DF = pd.read_csv(DATA_PATH)

FEATURE_NAMES = METADATA["feature_names"]
FEATURE_LABELS = METADATA["feature_labels_id"]

# Range slider dibuat mengikuti rentang nilai asli di dataset
SLIDER_RANGES = {
    feat: (float(DF[feat].min()), float(DF[feat].max()), float(DF[feat].mean()))
    for feat in FEATURE_NAMES
}
# Curah hujan musim kemarau bisa di bawah minimum dataset (20,2 mm)
SLIDER_RANGES["rainfall"] = (0.0, SLIDER_RANGES["rainfall"][1], SLIDER_RANGES["rainfall"][2])

# ----------------------------------------------------------------------
# App setup
# ----------------------------------------------------------------------
app = Dash(
    __name__,
    external_stylesheets=[dbc.themes.FLATLY],
    title="Klasifikasi Kesesuaian Lahan",
)
server = app.server  # untuk deployment (gunicorn dll)


def feature_importance_figure():
    fi_df = pd.DataFrame(METADATA["feature_importance"])
    fig = px.bar(
        fi_df, x="importance", y="label", orientation="h",
        color="importance", color_continuous_scale="Greens",
        labels={"importance": "Tingkat Kepentingan (%)", "label": ""},
    )
    fig.update_layout(showlegend=False, height=350, coloraxis_showscale=False,
                       margin=dict(l=10, r=10, t=30, b=10))
    fig.update_traces(texttemplate="%{x:.1f}%", textposition="outside")
    return fig


def make_slider(feat):
    lo, hi, default = SLIDER_RANGES[feat]
    return html.Div([
        html.Label(FEATURE_LABELS[feat], className="fw-bold small"),
        dcc.Slider(
            id=f"slider-{feat}",
            min=round(lo, 1), max=round(hi, 1), value=round(default, 1),
            step=0.1,
            marks={round(lo, 1): str(round(lo, 1)), round(hi, 1): str(round(hi, 1))},
            tooltip={"placement": "top", "always_visible": False},
        ),
    ], className="mb-4")


# ----------------------------------------------------------------------
# Layout tiap tab
# ----------------------------------------------------------------------
def layout_prediksi():
    return dbc.Row([
        dbc.Col([
            html.H4("📝 Parameter Lahan"),
            html.Div([make_slider(f) for f in FEATURE_NAMES]),
            dbc.Button("🔍 Prediksi Tanaman", id="btn-predict", color="success",
                       className="w-100", size="lg"),
        ], md=5),

        dbc.Col([
            html.H4("🎯 Hasil Prediksi"),
            html.Div(id="hasil-prediksi",
                      children=dbc.Alert(
                          "Atur parameter di sebelah kiri, lalu klik "
                          "'Prediksi Tanaman' untuk melihat hasil.",
                          color="info")),
            html.Hr(),
            html.H5("📈 Faktor Paling Berpengaruh (Feature Importance)"),
            html.P("Berdasarkan analisis model Random Forest.",
                   className="text-muted small"),
            dcc.Graph(figure=feature_importance_figure()),
        ], md=7),
    ])


def layout_dataset():
    class_counts = DF["label"].value_counts().reset_index()
    class_counts.columns = ["Tanaman", "Jumlah"]
    class_counts["Tanaman"] = class_counts["Tanaman"].apply(translate_crop)
    fig_dist = px.bar(class_counts, x="Jumlah", y="Tanaman", orientation="h",
                       color="Jumlah", color_continuous_scale="Greens")
    fig_dist.update_layout(height=600, coloraxis_showscale=False)

    stat_cards = dbc.Row([
        dbc.Col(stat_card("Total Data", f"{METADATA['n_samples']:,}"), md=3),
        dbc.Col(stat_card("Jumlah Kelas", METADATA["n_classes"]), md=3),
        dbc.Col(stat_card("Jumlah Parameter", len(FEATURE_NAMES)), md=3),
        dbc.Col(stat_card("Data Uji", f"{int(METADATA['test_size']*100)}%"), md=3),
    ], className="mb-4 g-3")

    return html.Div([
        stat_cards,
        dcc.Tabs([
            dcc.Tab(label="🔍 Pratinjau Data", children=[
                html.Br(),
                dash_table.DataTable(
                    data=DF.head(20).to_dict("records"),
                    columns=[{"name": c, "id": c} for c in DF.columns],
                    style_table={"overflowX": "auto"},
                    style_cell={"textAlign": "center", "padding": "6px"},
                    style_header={"fontWeight": "bold", "backgroundColor": "#eef7ee"},
                ),
            ]),
            dcc.Tab(label="📊 Distribusi Kelas", children=[
                html.Br(),
                dcc.Graph(figure=fig_dist),
            ]),
            dcc.Tab(label="📈 Statistik Deskriptif", children=[
                html.Br(),
                dash_table.DataTable(
                    data=DF.describe().T.reset_index().round(2).to_dict("records"),
                    columns=[{"name": c, "id": c} for c in
                             DF.describe().T.reset_index().columns],
                    style_table={"overflowX": "auto"},
                    style_cell={"textAlign": "center", "padding": "6px"},
                ),
                html.Br(),
                html.Label("Pilih parameter untuk lihat distribusinya:", className="fw-bold"),
                dcc.Dropdown(
                    id="dropdown-histogram",
                    options=[{"label": FEATURE_LABELS[f], "value": f} for f in FEATURE_NAMES],
                    value=FEATURE_NAMES[0], clearable=False,
                ),
                dcc.Graph(id="histogram-feature"),
            ]),
        ]),
    ])


def stat_card(title, value):
    return dbc.Card(dbc.CardBody([
        html.H3(str(value), className="mb-0 text-success"),
        html.P(title, className="text-muted mb-0 small"),
    ]), className="text-center shadow-sm")


def layout_perbandingan():
    comp_df = pd.DataFrame([
        {
            "Model": m["display_name"],
            "Accuracy (%)": m["accuracy"],
            "Precision (%)": m["precision"],
            "Recall (%)": m["recall"],
            "F1-Score (%)": m["f1_score"],
            "CV Accuracy (%)": m["cv_mean_accuracy"],
        }
        for m in METRICS.values()
    ])

    melt_df = comp_df.melt(id_vars="Model", var_name="Metrik", value_name="Nilai")
    melt_df = melt_df[melt_df["Metrik"] != "CV Accuracy (%)"]
    fig_comp = px.bar(melt_df, x="Metrik", y="Nilai", color="Model", barmode="group",
                       color_discrete_sequence=["#2E7D32", "#81C784", "#A5D6A7"])
    fig_comp.update_layout(height=420, yaxis_range=[90, 100])

    return html.Div([
        html.H4("📋 Tabel Metrik Evaluasi"),
        dash_table.DataTable(
            data=comp_df.to_dict("records"),
            columns=[{"name": c, "id": c} for c in comp_df.columns],
            style_cell={"textAlign": "center", "padding": "8px"},
            style_header={"fontWeight": "bold", "backgroundColor": "#eef7ee"},
            style_data_conditional=[{
                "if": {"column_id": c},
                "backgroundColor": "#e8f5e9",
            } for c in ["Accuracy (%)", "Precision (%)", "Recall (%)", "F1-Score (%)"]],
        ),
        html.Br(),
        html.H4("📊 Grafik Perbandingan"),
        dcc.Graph(figure=fig_comp),
        html.Hr(),
        html.H4("🔥 Confusion Matrix"),
        dcc.Dropdown(
            id="dropdown-model-cm",
            options=[{"label": m["display_name"], "value": k} for k, m in METRICS.items()],
            value="random_forest", clearable=False,
            style={"maxWidth": "400px"},
        ),
        dcc.Graph(id="confusion-matrix-graph"),
    ])


def layout_tentang():
    feature_list = html.Ul([html.Li(FEATURE_LABELS[f]) for f in FEATURE_NAMES])
    return dbc.Card(dbc.CardBody([
        html.H3("Sistem Klasifikasi Kesesuaian Lahan untuk Rekomendasi Jenis Tanaman"),
        html.H5("Menggunakan Algoritma Random Forest", className="text-muted"),
        html.Hr(),
        html.P(
            "Sistem ini dikembangkan sebagai bagian dari penelitian skripsi S1 "
            "Informatika, yang bertujuan membantu petani maupun penyuluh pertanian "
            "dalam menentukan jenis tanaman yang paling sesuai berdasarkan kondisi lahan."
        ),
        html.H5("Parameter yang digunakan:"),
        feature_list,
        html.H5("Metodologi:"),
        html.Ol([
            html.Li(f"Pengumpulan data ({METADATA['n_samples']:,} sampel, "
                    f"{METADATA['n_classes']} jenis tanaman)"),
            html.Li("Praproses data & pembagian data latih/uji"),
            html.Li("Pelatihan model menggunakan algoritma Random Forest"),
            html.Li("Evaluasi menggunakan metrik Accuracy, Precision, Recall, F1-Score"),
            html.Li("Perbandingan dengan algoritma Naive Bayes dan Decision Tree (C4.5)"),
            html.Li("Analisis Feature Importance"),
        ]),
        html.Hr(),
        html.P("Dataset: Crop Recommendation Dataset (Kaggle)", className="text-muted small"),
    ]), className="shadow-sm")


# ----------------------------------------------------------------------
# Layout utama
# ----------------------------------------------------------------------
app.layout = dbc.Container([
    dbc.NavbarSimple(
        brand="🌾 Sistem Klasifikasi Kesesuaian Lahan",
        brand_style={"fontWeight": "bold"},
        color="success", dark=True, className="mb-4",
    ),
    dcc.Tabs(id="main-tabs", value="tab-prediksi", children=[
        dcc.Tab(label="🔮 Prediksi", value="tab-prediksi"),
        dcc.Tab(label="📊 Dataset", value="tab-dataset"),
        dcc.Tab(label="⚖️ Perbandingan Model", value="tab-perbandingan"),
        dcc.Tab(label="ℹ️ Tentang", value="tab-tentang"),
    ]),
    html.Div(id="tab-content", className="mt-4"),
], fluid=True, className="px-4 pb-5")


# ----------------------------------------------------------------------
# Callbacks
# ----------------------------------------------------------------------
@app.callback(Output("tab-content", "children"), Input("main-tabs", "value"))
def render_tab(tab):
    if tab == "tab-prediksi":
        return layout_prediksi()
    elif tab == "tab-dataset":
        return layout_dataset()
    elif tab == "tab-perbandingan":
        return layout_perbandingan()
    return layout_tentang()


@app.callback(
    Output("hasil-prediksi", "children"),
    Input("btn-predict", "n_clicks"),
    [State(f"slider-{f}", "value") for f in FEATURE_NAMES],
    prevent_initial_call=True,
)
def predict_crop(n_clicks, *values):
    input_df = pd.DataFrame([values], columns=FEATURE_NAMES)

    rf_model = MODELS["random_forest"]
    pred = rf_model.predict(input_df)[0]
    proba = rf_model.predict_proba(input_df)[0]
    classes = rf_model.classes_

    top_idx = np.argsort(proba)[::-1][:3]
    top_crops = [(classes[i], proba[i]) for i in top_idx]

    bars = []
    for i, (crop, p) in enumerate(top_crops, 1):
        bars.append(html.Div([
            html.Span(f"{i}. {translate_crop(crop)} — {p*100:.1f}%",
                       className="small fw-bold"),
            dbc.Progress(value=p * 100, color="success", className="mb-2", style={"height": "10px"}),
        ]))

    return html.Div([
        dbc.Alert([
            html.H4(f"🌱 Rekomendasi Utama: {translate_crop(pred)}", className="alert-heading mb-1"),
            html.P(f"Tingkat keyakinan model: {top_crops[0][1]*100:.1f}%", className="mb-0"),
        ], color="success"),
        html.H6("Top 3 Kemungkinan Tanaman:", className="mt-3"),
        html.Div(bars),
    ])


@app.callback(Output("histogram-feature", "figure"), Input("dropdown-histogram", "value"))
def update_histogram(feature):
    fig = px.histogram(DF, x=feature, nbins=40, color_discrete_sequence=["#2E7D32"])
    fig.update_layout(height=350, margin=dict(l=10, r=10, t=30, b=10))
    return fig


@app.callback(Output("confusion-matrix-graph", "figure"), Input("dropdown-model-cm", "value"))
def update_confusion_matrix(model_key):
    cm = np.array(METRICS[model_key]["confusion_matrix"])
    labels = [translate_crop(c) for c in METADATA["class_labels"]]

    fig = go.Figure(data=go.Heatmap(
        z=cm, x=labels, y=labels, colorscale="Greens",
        hovertemplate="Aktual: %{y}<br>Prediksi: %{x}<br>Jumlah: %{z}<extra></extra>",
    ))
    fig.update_layout(height=650, xaxis_title="Prediksi", yaxis_title="Aktual")
    return fig


if __name__ == "__main__":
    app.run(debug=True, port=8050)
