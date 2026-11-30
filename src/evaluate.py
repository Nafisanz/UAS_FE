"""Metrik, uji McNemar, dan interpretasi fitur."""
import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)


def get_scores(pipe, X):
    """Skor kontinu untuk kelas phishing (untuk ROC/PR)."""
    if hasattr(pipe, "predict_proba"):
        return pipe.predict_proba(X)[:, 1]
    return pipe.decision_function(X)


def compute_metrics(y_true, y_pred, y_score) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_score),
        "pr_auc": average_precision_score(y_true, y_score),
    }


def mcnemar_test(y_true, pred_a, pred_b):
    """McNemar dengan continuity correction. Return (statistik, p-value)."""
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    a_ok, b_ok = pred_a == y_true, pred_b == y_true
    b = int(np.sum(a_ok & ~b_ok))
    c = int(np.sum(~a_ok & b_ok))
    if b + c == 0:
        return 0.0, 1.0
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    return stat, float(chi2.sf(stat, 1))


def top_features(pipe, n: int = 20):
    """Fitur paling berpengaruh -> (top phishing, top safe). Mendukung LR/SVM (coef_) dan NB."""
    names = pipe.named_steps["prep"].get_feature_names_out()
    if "select" in pipe.named_steps:
        names = names[pipe.named_steps["select"].get_support()]
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "coef_"):
        w = clf.coef_[0]
    else:
        w = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
    df = pd.DataFrame({"feature": names, "weight": w})
    df["feature"] = df["feature"].str.replace(r"^(text|hand)__", "", regex=True)
    return (df.sort_values("weight", ascending=False).head(n).reset_index(drop=True),
            df.sort_values("weight").head(n).reset_index(drop=True))
