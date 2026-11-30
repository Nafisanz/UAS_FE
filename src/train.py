"""Eksperimen ablation: 5 set fitur x 3 model.

Jalankan dari root project:
    python -m src.train --data data/raw/Phishing_Email.csv
    python -m src.train --data data/raw/Phishing_Email.csv --tune          # + GridSearchCV
    python -m src.train --data data/raw/Phishing_Email.csv --sample 5000   # cepat untuk uji coba
"""
import argparse
import itertools
import json
import time
import warnings
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split

from .evaluate import compute_metrics, get_scores, mcnemar_test
from .pipelines import FEATURE_SETS, MODELS, PARAM_GRIDS, build_pipeline
from .preprocessing import load_dataset

warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--sample", type=int, default=0, help="subsample baris (0 = pakai semua)")
    ap.add_argument("--cv", type=int, default=5)
    ap.add_argument("--k", type=int, default=10000, help="jumlah fitur SelectKBest")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    models_dir, reports_dir = Path("models"), Path("reports")
    models_dir.mkdir(exist_ok=True)
    reports_dir.mkdir(exist_ok=True)

    df = load_dataset(args.data)
    if args.sample and args.sample < len(df):
        df = df.sample(args.sample, random_state=args.seed).reset_index(drop=True)
    print(f"Data: {len(df)} email | phishing: {df.label.mean():.1%}")

    # SPLIT DULU sebelum fitting apa pun -> tidak ada data leakage
    train_df, test_df = train_test_split(df, test_size=args.test_size,
                                         stratify=df["label"], random_state=args.seed)
    X_tr, y_tr = train_df[["raw", "clean"]], train_df["label"]
    X_te, y_te = test_df[["raw", "clean"]], test_df["label"]
    skf = StratifiedKFold(args.cv, shuffle=True, random_state=args.seed)

    rows, fitted = [], {}
    for fs, m in itertools.product(FEATURE_SETS, MODELS):
        pipe = build_pipeline(fs, m, k=args.k)
        t0 = time.perf_counter()
        if args.tune:
            gs = GridSearchCV(pipe, PARAM_GRIDS[m], cv=skf, scoring="f1", n_jobs=-1)
            gs.fit(X_tr, y_tr)
            pipe, cv_f1 = gs.best_estimator_, gs.best_score_
            best_params = gs.best_params_
        else:
            cv_f1 = cross_val_score(pipe, X_tr, y_tr, cv=skf, scoring="f1", n_jobs=-1).mean()
            pipe.fit(X_tr, y_tr)
            best_params = {}
        train_time = time.perf_counter() - t0

        t0 = time.perf_counter()
        y_pred = pipe.predict(X_te)
        infer_ms = (time.perf_counter() - t0) / len(X_te) * 1000
        y_score = get_scores(pipe, X_te)

        res = {"feature_set": fs, "model": m, "cv_f1": cv_f1,
               **compute_metrics(y_te, y_pred, y_score),
               "train_time_s": train_time, "infer_ms_per_email": infer_ms,
               "best_params": json.dumps(best_params)}
        rows.append(res)
        fitted[(fs, m)] = (pipe, y_pred, y_score)
        print(f"{fs:18s} {m:4s} cvF1={cv_f1:.4f} testF1={res['f1']:.4f} "
              f"recall={res['recall']:.4f} AUC={res['roc_auc']:.4f}")

    results = pd.DataFrame(rows)
    results.to_csv(models_dir / "results.csv", index=False)

    # Pilih set fitur terbaik per model berdasarkan CV (BUKAN test) -> hindari seleksi di test set
    scores_store, meta, best_preds = {}, {}, {}
    for m in MODELS:
        sub = results[results.model == m]
        fs = sub.loc[sub.cv_f1.idxmax(), "feature_set"]
        pipe, y_pred, y_score = fitted[(fs, m)]
        joblib.dump(pipe, models_dir / f"{m}.joblib")
        scores_store[m] = {"y_true": y_te.values, "y_pred": y_pred, "y_score": y_score, "feature_set": fs}
        best_preds[m] = y_pred
        meta[m] = fs

        err = test_df.assign(pred=y_pred)
        err = err[err.label != err.pred].copy()
        err["error_type"] = err["label"].map({1: "False Negative (phishing lolos)",
                                              0: "False Positive (aman dikira phishing)"})
        err[["raw", "label", "pred", "error_type"]].to_csv(reports_dir / f"errors_{m}.csv", index=False)

    joblib.dump(scores_store, models_dir / "scores.joblib")
    (models_dir / "best_feature_set.json").write_text(json.dumps(meta, indent=2))

    # Uji McNemar antar model terbaik
    mc = []
    for a, b in itertools.combinations(MODELS, 2):
        stat, p = mcnemar_test(y_te, best_preds[a], best_preds[b])
        mc.append({"model_a": a, "model_b": b, "statistic": stat, "p_value": p,
                   "signifikan_0.05": p < 0.05})
    pd.DataFrame(mc).to_csv(models_dir / "mcnemar.csv", index=False)

    print("\nFeature set terbaik per model (berdasar CV):", meta)
    print(pd.DataFrame(mc).to_string(index=False))
    print("\nSelesai. Hasil di models/ dan reports/")


if __name__ == "__main__":
    main()
