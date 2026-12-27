"""
Training pipeline untuk Sistem Klasifikasi Kesesuaian Lahan
untuk Rekomendasi Jenis Tanaman menggunakan Algoritma Random Forest.

Membandingkan 3 algoritma: Random Forest, Naive Bayes, Decision Tree (C4.5).
Menyimpan model terlatih (.pkl) dan metrik evaluasi (metrics.json) yang
akan dipakai oleh dashboard (app.py).
"""

import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # render tanpa GUI, aman dijalankan dari terminal
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "data" / "Crop_recommendation.csv"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
MODELS_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)

FEATURE_NAMES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
FEATURE_LABELS_ID = {
    "N": "Nitrogen (N)",
    "P": "Fosfor (P)",
    "K": "Kalium (K)",
    "temperature": "Suhu Udara (°C)",
    "humidity": "Kelembapan (%)",
    "ph": "Tingkat Keasaman (pH)",
    "rainfall": "Curah Hujan (mm)",
}

RANDOM_STATE = 42
TEST_SIZE = 0.2

# --- Konfigurasi MLflow ---
# Semua hasil tracking disimpan lokal di folder mlruns/ (dibuat otomatis).
# Lihat dashboard MLflow dengan menjalankan: mlflow ui
MLFLOW_EXPERIMENT_NAME = "Klasifikasi Kesesuaian Lahan - Rekomendasi Tanaman"
mlflow.set_tracking_uri(f"file:{BASE_DIR / 'mlruns'}")
mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)


def load_data():
    df = pd.read_csv(DATA_PATH)
    return df


def plot_confusion_matrix(cm, labels, title, save_path):
    """Buat gambar confusion matrix untuk dilampirkan sebagai artifact MLflow."""
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=False, cmap="Greens", xticklabels=labels,
                yticklabels=labels, ax=ax, cbar=True)
    ax.set_title(title)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    plt.xticks(rotation=90, fontsize=7)
    plt.yticks(rotation=0, fontsize=7)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def train_and_evaluate():
    df = load_data()
    X = df[FEATURE_NAMES]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    models = {
        "random_forest": RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "naive_bayes": GaussianNB(),
        "decision_tree": DecisionTreeClassifier(
            criterion="entropy", random_state=RANDOM_STATE  # C4.5-like (entropy-based)
        ),
    }

    display_names = {
        "random_forest": "Random Forest",
        "naive_bayes": "Naive Bayes",
        "decision_tree": "Decision Tree (C4.5)",
    }

    results = {}
    all_metrics = {}
    class_labels_sorted = sorted(y.unique())

    # Parent run: menaungi ke-3 model supaya gampang dibandingkan di MLflow UI
    with mlflow.start_run(run_name="perbandingan_3_algoritma") as parent_run:
        mlflow.log_param("dataset", "Crop_recommendation.csv")
        mlflow.log_param("n_samples", len(df))
        mlflow.log_param("n_classes", len(class_labels_sorted))
        mlflow.log_param("test_size", TEST_SIZE)
        mlflow.log_param("random_state", RANDOM_STATE)
        mlflow.log_param("features", ", ".join(FEATURE_NAMES))

        for key, model in models.items():
            # Nested run: satu run terpisah per algoritma, tetap tercatat
            # di bawah parent run yang sama supaya mudah dibandingkan
            with mlflow.start_run(run_name=display_names[key], nested=True):
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)

                acc = accuracy_score(y_test, y_pred)
                prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
                rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
                f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

                cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")  # hanya data latih

                cm = confusion_matrix(y_test, y_pred, labels=class_labels_sorted)
                report = classification_report(
                    y_test, y_pred, output_dict=True, zero_division=0
                )

                all_metrics[key] = {
                    "display_name": display_names[key],
                    "accuracy": round(acc * 100, 2),
                    "precision": round(prec * 100, 2),
                    "recall": round(rec * 100, 2),
                    "f1_score": round(f1 * 100, 2),
                    "cv_mean_accuracy": round(cv_scores.mean() * 100, 2),
                    "cv_std_accuracy": round(cv_scores.std() * 100, 2),
                    "confusion_matrix": cm.tolist(),
                    "classification_report": report,
                }

                # --- Logging ke MLflow ---
                mlflow.set_tag("algorithm", display_names[key])
                mlflow.log_params(model.get_params())
                mlflow.log_metrics({
                    "accuracy": acc,
                    "precision": prec,
                    "recall": rec,
                    "f1_score": f1,
                    "cv_mean_accuracy": cv_scores.mean(),
                    "cv_std_accuracy": cv_scores.std(),
                })

                # simpan gambar confusion matrix sebagai artifact
                cm_path = OUTPUTS_DIR / f"confusion_matrix_{key}.png"
                plot_confusion_matrix(
                    cm, class_labels_sorted,
                    f"Confusion Matrix - {display_names[key]}", cm_path,
                )
                mlflow.log_artifact(str(cm_path), artifact_path="confusion_matrix")

                # simpan model ke MLflow (tercatat versi & bisa di-load ulang)
                mlflow.sklearn.log_model(model, artifact_path="model")

                # simpan model juga sebagai .pkl biasa (dipakai dashboard Streamlit)
                with open(MODELS_DIR / f"{key}.pkl", "wb") as f:
                    pickle.dump(model, f)

                results[key] = model

                print(f"[{display_names[key]}] "
                      f"Accuracy={acc*100:.2f}%  Precision={prec*100:.2f}%  "
                      f"Recall={rec*100:.2f}%  F1={f1*100:.2f}%  "
                      f"CV(5-fold)={cv_scores.mean()*100:.2f}% (+/-{cv_scores.std()*100:.2f}%)")

        # ringkasan perbandingan juga dicatat di parent run
        best_key = max(all_metrics, key=lambda k: all_metrics[k]["accuracy"])
        mlflow.log_metric("best_accuracy", all_metrics[best_key]["accuracy"])
        mlflow.set_tag("best_model", display_names[best_key])

    # Feature importance (dari Random Forest, model utama)
    rf_model = results["random_forest"]
    importances = rf_model.feature_importances_
    feature_importance = sorted(
        [
            {"feature": FEATURE_NAMES[i],
             "label": FEATURE_LABELS_ID[FEATURE_NAMES[i]],
             "importance": round(float(importances[i]) * 100, 2)}
            for i in range(len(FEATURE_NAMES))
        ],
        key=lambda x: x["importance"],
        reverse=True,
    )

    # class labels & label encoder info
    class_labels = sorted(y.unique().tolist())

    metadata = {
        "feature_names": FEATURE_NAMES,
        "feature_labels_id": FEATURE_LABELS_ID,
        "class_labels": class_labels,
        "n_samples": len(df),
        "n_classes": len(class_labels),
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "feature_importance": feature_importance,
        "primary_model": "random_forest",
        "mlflow_experiment": MLFLOW_EXPERIMENT_NAME,
        "mlflow_parent_run_id": parent_run.info.run_id,
    }

    with open(OUTPUTS_DIR / "metrics.json", "w") as f:
        json.dump({"metrics": all_metrics, "metadata": metadata}, f, indent=2)

    print("\n=== Training selesai ===")
    print(f"Model tersimpan di: {MODELS_DIR}")
    print(f"Metrik tersimpan di: {OUTPUTS_DIR / 'metrics.json'}")
    print(f"\nTop 3 parameter paling berpengaruh (feature importance):")
    for fi in feature_importance[:3]:
        print(f"  - {fi['label']}: {fi['importance']}%")
    print(f"\n📊 MLflow tracking tersimpan di: {BASE_DIR / 'mlruns'}")
    print(f"   Buka dashboard-nya dengan menjalankan: mlflow ui")
    print(f"   Lalu akses http://localhost:5000 di browser")

    return all_metrics, metadata


if __name__ == "__main__":
    train_and_evaluate()
