"""Web app Streamlit: deteksi email phishing + perbandingan model.

Jalankan dari root project:  streamlit run app/app.py
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, roc_curve

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.evaluate import top_features  # noqa: E402
from src.features import FEATURE_NAMES, extract_indicators  # noqa: E402
from src.preprocessing import clean_text  # noqa: E402

MODELS_DIR = ROOT / "models"
MODEL_NAMES = {"NB": "Naive Bayes", "SVM": "SVM (Linear)", "LR": "Logistic Regression"}
FS_NAMES = {"bow": "Bag of Words", "tfidf_word": "TF-IDF word (1-2gram)", "tfidf_char": "TF-IDF char (3-5gram)",
            "tfidf_hand": "TF-IDF + handcrafted", "tfidf_hand_select": "TF-IDF + handcrafted + seleksi (chi2)"}

EXAMPLES = {
    "Contoh phishing": "URGENT: Your account has been suspended! Verify immediately: "
                       "<a href=\"http://192.168.10.5/login\">www.paypal.com</a> and confirm your password now!",
    "Contoh email biasa": "Hi team, the project meeting is moved to 3 pm tomorrow. "
                          "Please review the attached notes before then. Thanks!",
}

st.set_page_config(
    page_title="Phishing Email Detector",
    page_icon="🎣",
    layout="wide",
    initial_sidebar_state="collapsed",
)

plt.rcParams.update({
    "figure.facecolor": "#211526",
    "axes.facecolor": "#211526",
    "axes.edgecolor": "#76576f",
    "axes.labelcolor": "#e4cddd",
    "axes.titlecolor": "#fff4f5",
    "xtick.color": "#c3adbf",
    "ytick.color": "#c3adbf",
    "text.color": "#f5edf6",
    "grid.color": "#493449",
    "axes.prop_cycle": plt.cycler(color=["#ff806e", "#c084fc", "#ffc267"]),
})

style_path = Path(__file__).with_name("style.css")
st.markdown(
    f"<style>{style_path.read_text(encoding='utf-8')}</style>",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_models():
    return {m: joblib.load(MODELS_DIR / f"{m}.joblib") for m in MODEL_NAMES if (MODELS_DIR / f"{m}.joblib").exists()}


@st.cache_data
def load_artifacts():
    res = pd.read_csv(MODELS_DIR / "results.csv") if (MODELS_DIR / "results.csv").exists() else None
    scores = joblib.load(MODELS_DIR / "scores.joblib") if (MODELS_DIR / "scores.joblib").exists() else None
    mc = pd.read_csv(MODELS_DIR / "mcnemar.csv") if (MODELS_DIR / "mcnemar.csv").exists() else None
    meta_p = MODELS_DIR / "best_feature_set.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    return res, scores, mc, meta


def predict(pipe, text: str):
    X = pd.DataFrame({"raw": [text], "clean": [clean_text(text)]})
    label = int(pipe.predict(X)[0])
    if hasattr(pipe, "predict_proba"):
        p = float(pipe.predict_proba(X)[0, 1])
    else:  # SVM: skor margin -> sigmoid (perkiraan, bukan probabilitas terkalibrasi)
        p = float(1 / (1 + np.exp(-pipe.decision_function(X)[0])))
    return label, p


models = load_models()
results, scores, mcnemar, best_fs = load_artifacts()

st.sidebar.markdown(
    """
    <div class="sidebar-brand">
      <span class="sidebar-brand-icon" aria-hidden="true">✉</span>
      <span><strong>Inbox Shield</strong><small>EMAIL SECURITY LAB</small></span>
    </div>
    """,
    unsafe_allow_html=True,
)
page = st.sidebar.radio("Menu", ["Deteksi Email", "Perbandingan Model", "Eksplorasi Fitur", "Tentang"])

if not models:
    st.error("Model belum ada. Jalankan dulu: `python -m src.train --data data/raw/<dataset>.csv`")
    st.stop()

# ------------------------------------------------------------------ Deteksi
if page == "Deteksi Email":
    st.markdown(
        f"""
        <section class="mail-hero">
          <div class="mail-hero-copy">
            <div class="eyebrow"><span class="live-dot"></span> EMAIL SECURITY • ANALISIS CERDAS</div>
            <h1>Kenali email berbahaya,<br><em>sebelum terlambat.</em></h1>
            <p>Periksa isi pesan, tautan, dan pola mencurigakan dengan model machine learning.</p>
            <div class="hero-tags">
              <span>✦ Analisis cepat</span><span>⌁ Pemeriksaan tautan</span><span>◎ {len(models)} model tersedia</span>
            </div>
          </div>
          <div class="mail-hero-art" aria-hidden="true">
            <div class="orbit orbit-one"></div><div class="orbit orbit-two"></div>
            <div class="hero-mail">
              <svg viewBox="0 0 120 96" role="img">
                <defs>
                  <linearGradient id="mailGradient" x1="0" y1="0" x2="1" y2="1">
                    <stop offset="0%" stop-color="#ffab91"/>
                    <stop offset="100%" stop-color="#c084fc"/>
                  </linearGradient>
                </defs>
                <rect x="9" y="17" width="102" height="66" rx="17" fill="url(#mailGradient)"/>
                <path d="M17 29 60 61l43-32" fill="none" stroke="#fff4f5" stroke-width="7" stroke-linecap="round" stroke-linejoin="round"/>
                <path d="m18 73 29-25m55 25L73 48" fill="none" stroke="#fff4f5" stroke-width="6" stroke-linecap="round" opacity=".8"/>
              </svg>
            </div>
            <div class="float-card inbox-card"><span class="mini-icon">✉</span><span><b>Inbox</b><small>Pesan siap diperiksa</small></span><i>01</i></div>
            <div class="float-card shield-card"><span class="shield-check">✓</span><span><b>Link check</b><small>Analisis aktif</small></span></div>
            <span class="sparkle sparkle-one">✦</span><span class="sparkle sparkle-two">✧</span>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )
    c1, c2 = st.columns([3, 1])
    with c2:
        model_key = st.selectbox("Model", list(models), format_func=MODEL_NAMES.get)
        st.caption(f"Fitur: {FS_NAMES.get(best_fs.get(model_key), '-')}")
        for name, txt in EXAMPLES.items():
            if st.button(name, width="stretch"):
                st.session_state["email_text"] = txt
    with c1:
        text = st.text_area("Tempel isi email (boleh HTML mentah)", key="email_text", height=260)

    if st.button("Analisis", type="primary") and text.strip():
        label, prob = predict(models[model_key], text)
        left, right = st.columns(2)
        with left:
            if label == 1:
                st.error(f"⚠️ **PHISHING** (skor {prob:.1%})")
            else:
                st.success(f"✅ **Aman** (skor phishing {prob:.1%})")
            if model_key == "SVM":
                st.caption("Skor SVM berasal dari sigmoid margin: perkiraan, bukan probabilitas terkalibrasi.")
            st.markdown("**Perbandingan semua model**")
            rows = []
            for k, p in models.items():
                lb, pr = predict(p, text)
                rows.append({"Model": MODEL_NAMES[k], "Prediksi": "Phishing" if lb else "Aman", "Skor": f"{pr:.1%}"})
            st.table(pd.DataFrame(rows))
        with right:
            st.markdown("**Indikator mencurigakan**")
            ind = extract_indicators(text)
            found = False
            for title, key in [("URL berbasis IP", "ip_urls"), ("URL shortener", "shortened_urls"),
                               ("URL mengandung '@'", "at_urls"), ("URL tidak aman (http)", "insecure_urls")]:
                if ind[key]:
                    found = True
                    st.warning(f"{title}: " + ", ".join(ind[key]))
            for shown, href in ind["href_mismatch"]:
                found = True
                st.warning(f"Teks link menampilkan **{shown}** tetapi mengarah ke `{href}`")
            if ind["urgency_words"]:
                found = True
                st.warning("Kata urgensi: " + ", ".join(ind["urgency_words"]))
            if ind["has_form"] or ind["has_script"]:
                found = True
                st.warning("Email mengandung <form> atau <script>")
            if ind["n_exclaim"] >= 3:
                found = True
                st.warning(f"Banyak tanda seru ({ind['n_exclaim']})")
            if not found:
                st.info("Tidak ada indikator handcrafted yang menonjol.")
            st.caption(f"{len(ind['urls'])} URL terdeteksi.")

    st.markdown(
        """
        <section class="phish-footer">
          <div class="phish-footer-copy">
            <div class="footer-kicker"><span>✦</span> KENALI POLANYA</div>
            <h2>Jangan biarkan umpan<br>masuk ke inbox.</h2>
            <p>Email phishing sering menyamar sebagai pesan biasa. Perhatikan tanda-tanda kecil sebelum mengeklik.</p>
            <div class="phish-bubbles">
              <span class="phish-bubble bubble-urgent">⚡ Nada mendesak</span>
              <span class="phish-bubble bubble-link">↗ Tautan asing</span>
              <span class="phish-bubble bubble-password">⌑ Minta kata sandi</span>
            </div>
          </div>
          <div class="phish-footer-art" role="img" aria-label="Ilustrasi email mencurigakan">
            <span class="bubble-orb orb-a"></span><span class="bubble-orb orb-b"></span>
            <span class="bubble-orb orb-c"></span><span class="bubble-orb orb-d"></span>
            <div class="phish-mail-card">
              <div class="phish-mail-top"><span class="mail-avatar">?</span><span><b>Account Support</b><small>support@unknown-mail.test</small></span><i>BARU</i></div>
              <div class="phish-mail-content">
                <strong>Verifikasi akun Anda sekarang!</strong>
                <span>Akun Anda akan dinonaktifkan. Klik untuk memulihkan akses.</span>
                <div class="fake-link">login-example.invalid <b>↗</b></div>
              </div>
              <div class="phish-flag"><span>!</span> Pesan mencurigakan</div>
            </div>
            <span class="footer-sparkle sparkle-left">✦</span>
            <span class="footer-sparkle sparkle-right">✧</span>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

# ------------------------------------------------------------------ Perbandingan
elif page == "Perbandingan Model":
    st.title("Perbandingan Model & Set Fitur")
    if results is None:
        st.warning("results.csv belum ada.")
        st.stop()
    metric = st.selectbox("Metrik", ["f1", "recall", "precision", "accuracy", "roc_auc", "pr_auc", "cv_f1"])
    res = results.copy()
    res["feature_set"] = res["feature_set"].map(FS_NAMES)
    res["model"] = res["model"].map(MODEL_NAMES)

    st.subheader(f"Tabel ablation ({metric}, test set)")
    pivot = res.pivot(index="feature_set", columns="model", values=metric)
    pivot = pivot.reindex([FS_NAMES[f] for f in FS_NAMES if FS_NAMES[f] in pivot.index])
    st.dataframe(    pivot.style.format("{:.4f}").background_gradient(cmap="OrRd", axis=None), width="stretch")
    st.bar_chart(pivot)

    st.subheader("Waktu komputasi")
    t1, t2 = st.columns(2)
    t1.caption("Waktu training (detik)")
    t1.dataframe(res.pivot(index="feature_set", columns="model", values="train_time_s").style.format("{:.2f}"))
    t2.caption("Waktu inferensi (ms/email)")
    t2.dataframe(res.pivot(index="feature_set", columns="model", values="infer_ms_per_email").style.format("{:.3f}"))

    if scores:
        st.subheader("Model terbaik per algoritma (dipilih berdasar CV)")
        cols = st.columns(len(scores))
        for col, (m, s) in zip(cols, scores.items()):
            with col:
                st.markdown(f"**{MODEL_NAMES[m]}**  \n{FS_NAMES.get(s['feature_set'])}")
                fig, ax = plt.subplots(figsize=(3.4, 3.2))
                ConfusionMatrixDisplay.from_predictions(
                    s["y_true"], s["y_pred"], display_labels=["Aman", "Phishing"], ax=ax,
                    colorbar=False, cmap="OrRd")
                st.pyplot(fig)
        g1, g2 = st.columns(2)
        fig1, ax1 = plt.subplots()
        fig2, ax2 = plt.subplots()
        for m, s in scores.items():
            fpr, tpr, _ = roc_curve(s["y_true"], s["y_score"])
            pr, rc, _ = precision_recall_curve(s["y_true"], s["y_score"])
            ax1.plot(fpr, tpr, label=MODEL_NAMES[m])
            ax2.plot(rc, pr, label=MODEL_NAMES[m])
        ax1.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax1.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="ROC Curve")
        ax2.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall Curve")
        ax1.legend()
        ax2.legend()
        g1.pyplot(fig1)
        g2.pyplot(fig2)

    if mcnemar is not None:
        st.subheader("Uji McNemar (signifikansi perbedaan antar model)")
        st.dataframe(mcnemar, width="stretch")
        st.caption("p-value < 0.05 berarti perbedaan kesalahan prediksi kedua model signifikan secara statistik.")

# ------------------------------------------------------------------ Fitur
elif page == "Eksplorasi Fitur":
    st.title("Eksplorasi Fitur")
    m = st.selectbox("Model", list(models), format_func=MODEL_NAMES.get)
    n = st.slider("Jumlah fitur teratas", 10, 40, 20)
    phish_top, safe_top = top_features(models[m], n)
    a, b = st.columns(2)
    a.subheader("Penciri PHISHING")
    a.bar_chart(phish_top.set_index("feature")["weight"])
    b.subheader("Penciri AMAN")
    b.bar_chart(safe_top.set_index("feature")["weight"].abs())
    st.caption("Bobot = koefisien model (LR/SVM) atau selisih log-probabilitas (Naive Bayes). "
               "Fitur handcrafted (mis. `n_urgency_words`) muncul bila lolos seleksi fitur.")
    st.subheader("Daftar fitur handcrafted")
    st.write(", ".join(f"`{f}`" for f in FEATURE_NAMES))

# ------------------------------------------------------------------ Tentang
else:
    st.title("Tentang Project")
    st.markdown("""
**Tujuan:** menganalisis pengaruh *feature engineering* terhadap performa Naive Bayes, SVM, dan
Logistic Regression pada deteksi email phishing.

**Metodologi singkat**
1. Cleaning (hapus duplikat, HTML, ganti URL/angka dengan token) lalu **split sebelum fitting** (anti-leakage).
2. Lima skenario fitur: BoW, TF-IDF word, TF-IDF char, TF-IDF + handcrafted, TF-IDF + handcrafted + chi2.
3. Evaluasi: Stratified 5-Fold CV (pemilihan set fitur) dan test set hold-out (pelaporan).
4. Metrik: accuracy, precision, recall, F1, ROC-AUC, PR-AUC, waktu training/inferensi, uji McNemar.

> Aplikasi ini untuk tujuan akademik. Jangan dijadikan satu-satunya filter keamanan email.
""")

st.markdown(
    """
    <footer class="project-footer">
      <p class="project-footer-title">Project Feature Engineering Kelompok 4. Deteksi Email Phishing</p>
      <p class="project-footer-members">Aisha-Jauhar-Yasa-Azzahra-Nafisa</p>
    </footer>
    """,
    unsafe_allow_html=True,
)