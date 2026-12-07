"""Held-out evaluation of the complexity classifier: 6-fold CV, accuracy, Brier, ECE, reliability bins; LR vs Naive Bayes."""
import numpy as np
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from . import intelligence as intel
def _eval(est, X, y, bins=5):
    P = cross_val_predict(est, X, y, cv=StratifiedKFold(6, shuffle=True, random_state=0), method="predict_proba")
    cl = np.array(sorted(set(y))); pred = cl[P.argmax(1)]; conf = P.max(1); hit = (pred == y).astype(float)
    brier = float(np.mean(np.sum((P - (y[:, None] == cl[None, :])) ** 2, axis=1))); edges = np.linspace(0, 1, bins + 1); rel, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): rel.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": int(m.sum()), "mean_conf": round(float(conf[m].mean()), 3), "accuracy": round(float(hit[m].mean()), 3)}); ece += m.mean() * abs(conf[m].mean() - hit[m].mean())
    return {"accuracy": round(float(hit.mean()), 3), "brier": round(brier, 4), "ece": round(float(ece), 4), "reliability": rel}
def report():
    rows = intel.load_rows(); X = [t for t, _ in rows]; y = np.array([l for _, l in rows])
    return {"protocol": f"6-fold stratified CV on {len(X)} labelled examples (small; indicative only)", "logistic_regression": _eval(intel.make(), X, y),
            "naive_bayes": _eval(make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), MultinomialNB(alpha=0.3)), X, y)}
