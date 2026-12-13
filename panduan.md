# Deteksi Email Phishing: Naive Bayes vs SVM vs Logistic Regression

Fokus project: **pengaruh feature engineering** (BoW, TF-IDF word/char, fitur handcrafted, seleksi fitur
chi2) terhadap performa tiga algoritma, plus web app Streamlit.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Dataset
Unduh **Phishing Email Dataset** dari Kaggle, simpan sebagai `data/raw/Phishing_Email.csv`
(kolom `Email Text` dan `Email Type`). Nama kolom lain yang umum juga dikenali otomatis.
Untuk uji coba kode saja: `python -m src.make_dummy_data` (data sintetis, jangan dipakai di laporan).

## Menjalankan
```bash
python -m src.train --data data/raw/Phishing_Email.csv              # ablation 5 fitur x 3 model
python -m src.train --data data/raw/Phishing_Email.csv --tune       # + GridSearchCV
python -m src.train --data data/raw/Phishing_Email.csv --sample 5000  # versi cepat
streamlit run app/app.py                                            # web app
```
Output: `models/results.csv` (tabel ablation), `models/*.joblib`, `models/mcnemar.csv`,
`reports/errors_*.csv` (bahan analisis error).

## Struktur
```
notebooks/01_eda.ipynb  EDA (jalankan dulu sebelum training; grafik tersimpan di reports/figures/)
src/preprocessing.py   load + cleaning     src/features.py   fitur handcrafted
src/pipelines.py       pipeline per skenario  src/evaluate.py  metrik, McNemar, top fitur
src/train.py           eksperimen ablation    app/app.py       web app
                                             app/style.css    styling web app
```

## Catatan metodologi
- Split train/test dilakukan **sebelum** vectorizer/scaler/seleksi fitur di-fit (semua di dalam `Pipeline`).
- Set fitur terbaik per model dipilih dari **CV pada data train**, bukan dari test set.
- `MinMaxScaler(clip=True)` dipakai agar fitur handcrafted non-negatif (syarat MultinomialNB dan chi2).
- Dataset publik sering sangat "mudah" (skor >99%), jadi analisis error dan uji cross-dataset penting.
