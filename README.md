# Sistem Klasifikasi Kesesuaian Lahan untuk Rekomendasi Jenis Tanaman

Aplikasi web untuk merekomendasikan jenis tanaman berdasarkan tujuh parameter lahan, yaitu Nitrogen (N), Fosfor (P), Kalium (K), pH tanah, suhu udara, kelembapan udara, dan curah hujan. Model yang dipakai adalah Random Forest. Aplikasi ini dibuat untuk skripsi S1 Informatika Universitas AMIKOM Yogyakarta dengan studi kasus Kelompok Tani Berkah Petani Mandiri, Kecamatan Borobudur.

Aplikasi online: https://klasifikasi-lahan-bpm.streamlit.app/

## Isi aplikasi

| Halaman | Isi |
|---|---|
| Prediksi tanaman | Formulir data tanah dan data iklim, rekomendasi tanaman beserta probabilitasnya, tiga tanaman teratas, perbandingan data lahan dengan kisaran umum, dan grafik feature importance |
| Dataset | Ringkasan dataset, jumlah data per tanaman, pratinjau data, dan sebaran setiap parameter |
| Perbandingan model | Accuracy, precision, recall, dan F1-score Random Forest, Naive Bayes, dan Decision Tree, serta confusion matrix setiap model |
| Tentang sistem | Cara kerja sistem, batasan, dan sumber data |

## Struktur folder

```
data/Crop_recommendation.csv   dataset (2.200 baris, 22 jenis tanaman)
models/                        model terlatih (.pkl)
outputs/metrics.json           hasil evaluasi dan feature importance
train_model.py                 pelatihan dan evaluasi model
app.py                         aplikasi Streamlit
.streamlit/config.toml         tema aplikasi
requirements.txt               paket untuk menjalankan aplikasi
requirements-train.txt         paket untuk melatih ulang model
```

## Menjalankan di komputer sendiri

```bash
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi terbuka di `http://localhost:8501`.

Untuk melatih ulang model:

```bash
pip install -r requirements-train.txt
python train_model.py
```

Perintah ini menulis ulang `models/*.pkl` dan `outputs/metrics.json`. Proses pelatihan juga dicatat dengan MLflow di folder `mlruns/`. Catatan itu dapat dilihat dengan `mlflow ui`.

## Hasil evaluasi

Dataset dibagi 80:20 secara stratified dengan random_state 42, sehingga diperoleh 440 data uji. Validasi silang 5-fold dilakukan pada data latih.

| Model | Accuracy | Precision | Recall | F1-score | Validasi silang |
|---|---|---|---|---|---|
| Random Forest | 99,55% | 99,57% | 99,55% | 99,55% | 99,43% ± 0,54 |
| Naive Bayes | 99,55% | 99,59% | 99,55% | 99,54% | 99,43% ± 0,51 |
| Decision Tree | 98,86% | 98,94% | 98,86% | 98,85% | 97,95% ± 0,77 |

Tiga parameter yang paling berpengaruh adalah curah hujan (21,96%), kelembapan udara (21,71%), dan kalium (18,08%).

## Sumber data

- Dataset Crop Recommendation (Kaggle)
- Data lahan Kelompok Tani Berkah Petani Mandiri, diukur bersama BPP Kecamatan Borobudur
- Curah hujan bulanan dari BMKG Stasiun Klimatologi DI Yogyakarta

Elyas Subastiyan (25.21.1596), S1 Informatika, Universitas AMIKOM Yogyakarta
