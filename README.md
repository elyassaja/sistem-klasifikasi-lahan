# Sistem Klasifikasi Kesesuaian Lahan untuk Rekomendasi Jenis Tanaman
### Menggunakan Algoritma Random Forest

Proyek skripsi S1 Informatika — Universitas Amikom Yogyakarta.

## 📁 Struktur Proyek

```
project/
├── data/
│   └── Crop_recommendation.csv   # Dataset (2200 baris, 22 jenis tanaman)
├── models/                       # Model terlatih (.pkl) — hasil training
├── outputs/
│   └── metrics.json              # Hasil evaluasi & feature importance
├── train_model.py                # Script training model (+ MLflow tracking)
├── app.py                        # Dashboard versi Streamlit
├── app_dash.py                   # Dashboard versi Dash (alternatif)
├── requirements.txt              # Dependency untuk app.py (Streamlit)
├── requirements-dash.txt         # Dependency untuk app_dash.py (Dash)
└── README.md
```

Dua dashboard ini **terpisah dan independen** — silakan pilih salah satu, atau
jalankan keduanya untuk perbandingan (misalnya sebagai lampiran skripsi kalau
dospem tertarik melihat implementasi di lebih dari satu framework).

## 🚀 Cara Menjalankan

### 1. Install dependency
```bash
pip install -r requirements-train.txt
```

### 2. (Opsional) Latih ulang model
Model sudah dilatih dan tersimpan di folder `models/`. Kalau mau melatih ulang
(misalnya setelah mengganti dataset atau parameter), jalankan:
```bash
python train_model.py
```
Ini akan menghasilkan ulang file di `models/*.pkl` dan `outputs/metrics.json`.

### 3. Jalankan dashboard

**Versi Streamlit** (rekomendasi utama):
```bash
streamlit run app.py
```
Browser akan otomatis terbuka di `http://localhost:8501`.

**Versi Dash** (alternatif):
```bash
pip install -r requirements-dash.txt
python app_dash.py
```
Lalu buka manual di browser: `http://127.0.0.1:8050`

> ⚠️ Catatan jujur: `app_dash.py` ditulis mengikuti API resmi Dash, tapi belum
> sempat dites end-to-end karena environment saya tidak bisa mengakses internet
> untuk instalasi Dash. Kalau pas dijalankan ada error, kirim pesan errornya ke
> saya dan saya bantu perbaiki. `app.py` (Streamlit) sudah lebih matang karena
> sempat diuji strukturnya lebih dulu.

## 🆚 Streamlit vs Dash — bedanya di proyek ini

| Aspek | `app.py` (Streamlit) | `app_dash.py` (Dash) |
|---|---|---|
| Navigasi | Sidebar radio button | Tab horizontal di atas |
| Baris kode | Lebih ringkas | Lebih panjang (butuh definisi callback eksplisit) |
| Styling | Bawaan Streamlit | Bootstrap (dash-bootstrap-components) |
| Cara update tampilan | Otomatis re-run script | Callback `Input`/`Output` eksplisit |
| Cocok untuk | Prototipe cepat, dashboard sederhana | Dashboard lebih kompleks/production |

Fungsinya **sama persis**: 4 halaman (Prediksi, Dataset, Perbandingan Model,
Tentang), memakai model dan data yang identik.

## 📊 Isi Dashboard

1. **🔮 Prediksi** — Form input 7 parameter lahan (N, P, K, suhu, kelembaban,
   pH, curah hujan), hasil rekomendasi tanaman beserta tingkat keyakinan,
   top-3 alternatif, dan grafik feature importance.
2. **📊 Dataset** — Pratinjau data, distribusi kelas tanaman, statistik deskriptif
   per parameter.
3. **⚖️ Perbandingan Model** — Tabel & grafik perbandingan Accuracy, Precision,
   Recall, F1-Score antara Random Forest, Naive Bayes, dan Decision Tree (C4.5),
   plus confusion matrix interaktif per model.
4. **ℹ️ Tentang** — Ringkasan metodologi penelitian.

## 📈 Hasil Evaluasi (dari dataset asli)

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| Random Forest | 99.55% | 99.57% | 99.55% | 99.55% |
| Naive Bayes | 99.55% | 99.59% | 99.55% | 99.54% |
| Decision Tree (C4.5) | 98.86% | 98.94% | 98.86% | 98.85% |

**Parameter paling berpengaruh (feature importance Random Forest):**
1. Curah Hujan — 21.96%
2. Kelembaban — 21.71%
3. Kalium (K) — 18.08%

> Catatan: pada dataset ini ketiga algoritma sama-sama mencapai akurasi sangat
> tinggi (>98%) karena data cukup terpisah antar kelas. Nilai lebih penelitian
> ada pada analisis feature importance dan confusion matrix (tanaman mana yang
> sering tertukar prediksinya), bukan semata-mata angka akurasi.

## 🧪 Experiment Tracking dengan MLflow

Setiap kali `train_model.py` dijalankan, seluruh proses training tercatat
otomatis lewat MLflow: parameter model, metrik evaluasi (accuracy, precision,
recall, F1-score, cross-validation), gambar confusion matrix, dan model itu
sendiri — semuanya tersimpan lokal di folder `mlruns/` (dibuat otomatis, tidak
perlu server terpisah).

Struktur run-nya:
- **1 parent run** (`perbandingan_3_algoritma`) — menyimpan info dataset & ringkasan
- **3 nested run** di bawahnya, satu per algoritma (Random Forest, Naive Bayes,
  Decision Tree) — masing-masing dengan parameter & metriknya sendiri

**Cara membuka dashboard MLflow:**
```bash
mlflow ui
```
Lalu buka `http://localhost:5000` di browser. Di sana kamu bisa:
- Membandingkan metrik antar run dalam bentuk tabel/grafik
- Melihat confusion matrix tiap model
- Melihat riwayat training kalau kamu re-run berkali-kali (misal setelah ganti
  parameter atau dataset) — semua run lama tetap tersimpan, tidak tertimpa
- Download ulang model dari run mana pun jika perlu

**Untuk laporan BAB III (Metode Penelitian):** kamu bisa cerita bahwa proses
eksperimen dilacak menggunakan MLflow untuk memastikan reproducibility — ini
nilai tambah yang menunjukkan pemahaman soal praktik MLOps, meski untuk skripsi
S1 penggunaannya cukup pada level dasar (tracking, bukan deployment).

> ⚠️ Catatan jujur: kode MLflow ini ditulis mengikuti API resminya, tapi belum
> sempat dites end-to-end karena environment saya tidak bisa mengakses
> internet untuk instalasi. Kalau pas dijalankan di laptopmu ada error, kirim
> pesan errornya ke saya dan saya bantu perbaiki.

## 🔧 Mengganti Dataset

Kalau nanti ingin memakai dataset lain (atau menambah data primer dari objek
penelitian), pastikan formatnya sama: kolom `N, P, K, temperature, humidity,
ph, rainfall, label`. Ganti file `data/Crop_recommendation.csv`, lalu jalankan
ulang `python train_model.py`.

## 📚 Untuk Laporan Skripsi (BAB IV)

Semua angka evaluasi (accuracy, precision, recall, F1-score, confusion matrix,
feature importance) tersimpan rapi di `outputs/metrics.json` — tinggal diambil
untuk ditulis di BAB IV, atau di-screenshot langsung dari dashboard saat demo
sidang.
