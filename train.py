"""Train and compare sentiment models, save the best, and write the evaluation report.

Examples
  python train.py --data data/Reviews.csv --per-class 30000
  python train.py --demo                      # synthetic data, smoke test only
"""
import argparse, json, time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from data import LABELS, balance, load_csv, make_demo_data
from preprocess import clean_text

ART = Path("artifacts")


def make_pipeline(clf):
    tfidf = TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2), min_df=2,
                            max_df=0.9, sublinear_tf=True, max_features=300_000)
    return Pipeline([("tfidf", tfidf), ("clf", clf)])


def candidates():
    return {
        "Logistic Regression": LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced"),
        "Linear SVM (calibrated)": CalibratedClassifierCV(LinearSVC(C=0.5, class_weight="balanced"), cv=3),
        "Complement Naive Bayes": ComplementNB(alpha=0.3),
    }


def evaluate(model, X, y):
    pred = model.predict(X)
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=LABELS, average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y, pred), "precision_macro": p, "recall_macro": r,
            "f1_macro": f}, pred


def plot_cm(y, pred, title, path):
    cm = confusion_matrix(y, pred, labels=LABELS)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, data, fmt, sub in [(axes[0], cm, "d", "counts"),
                               (axes[1], cm / cm.sum(1, keepdims=True), ".2f", "row-normalised (recall)")]:
        sns.heatmap(data, annot=True, fmt=fmt, cmap="Blues", xticklabels=LABELS, yticklabels=LABELS, ax=ax, cbar=False)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(f"{title} - {sub}")
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="CSV path (e.g. Amazon Fine Food Reviews 'Reviews.csv')")
    ap.add_argument("--text-col", default="Text"); ap.add_argument("--rating-col", default="Score")
    ap.add_argument("--per-class", type=int, default=30000, help="max samples per class (0 = no cap)")
    ap.add_argument("--demo", action="store_true", help="use synthetic data (smoke test, NOT a benchmark)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    ART.mkdir(exist_ok=True)

    if a.demo:
        df, source = make_demo_data(seed=a.seed), "SYNTHETIC DEMO DATA (not a real benchmark)"
    elif a.data:
        df, source = balance(load_csv(a.data, a.text_col, a.rating_col), a.per_class, a.seed), f"{a.data}"
    else:
        ap.error("provide --data CSV or --demo")
    print(f"Loaded {len(df):,} reviews from {source}\n{df.label.value_counts().to_string()}\n")

    # 70 / 15 / 15 stratified: select on validation, report once on untouched test set.
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(df.text, df.label, test_size=0.30, stratify=df.label, random_state=a.seed)
    X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=a.seed)

    results, fitted = {}, {}
    for name, clf in candidates().items():
        t0 = time.time(); m = make_pipeline(clf).fit(X_tr, y_tr); secs = time.time() - t0
        val, _ = evaluate(m, X_val, y_val); test, pred = evaluate(m, X_te, y_te)
        results[name] = {"val": val, "test": test, "train_seconds": round(secs, 1),
                         "per_class": classification_report(y_te, pred, labels=LABELS, output_dict=True, zero_division=0),
                         "report_text": classification_report(y_te, pred, labels=LABELS, digits=3, zero_division=0)}
        fitted[name] = (m, pred)
        plot_cm(y_te, pred, name, ART / f"confusion_matrix_{name.split()[0].lower()}_{name.split()[1].lower()}.png")
        print(f"{name:26s} val F1 {val['f1_macro']:.3f} | test acc {test['accuracy']:.3f} F1 {test['f1_macro']:.3f} ({secs:.1f}s)")

    best = max(results, key=lambda n: results[n]["val"]["f1_macro"])
    model, pred = fitted[best]
    plot_cm(y_te, pred, f"BEST: {best}", ART / "confusion_matrix_best.png")
    joblib.dump({"pipeline": model, "labels": LABELS, "model_name": best, "data_source": source}, ART / "sentiment_model.joblib", compress=3)

    # Most influential words (linear models only)
    top_words = {}
    base = model.named_steps["clf"]
    if hasattr(base, "coef_"):
        vocab = np.array(model.named_steps["tfidf"].get_feature_names_out())
        for i, lab in enumerate(base.classes_):
            top_words[lab] = vocab[np.argsort(base.coef_[i])[-12:][::-1]].tolist()

    json.dump({"data_source": source, "n_reviews": len(df), "best_model": best,
               "results": {k: {kk: vv for kk, vv in v.items() if kk != "report_text"} for k, v in results.items()}},
              open(ART / "metrics.json", "w"), indent=2)
    write_report(results, best, source, df, (len(X_tr), len(X_val), len(X_te)), top_words, y_te, pred)
    print(f"\nBest model: {best}\nSaved model, metrics.json, evaluation_report.md and confusion matrices to {ART}/")


def write_report(results, best, source, df, sizes, top_words, y_te, pred):
    L = ["# Evaluation Report - Customer Review Sentiment Analyzer\n"]
    if "SYNTHETIC" in source:
        L.append("> **WARNING: these numbers come from synthetic demo data and only prove the pipeline runs. "
                 "Re-run `train.py --data <real CSV>` to regenerate this report with real results.**\n")
    L += ["## Setup", f"- Data: {source} ({len(df):,} reviews after de-duplication / class balancing)",
          "- Labels: 1-2 stars = Negative, 3 = Neutral, 4-5 = Positive",
          f"- Split (stratified): train {sizes[0]:,} / validation {sizes[1]:,} / test {sizes[2]:,}",
          "- Features: TF-IDF on unigrams + bigrams (sublinear tf, min_df=2) after cleaning (HTML/URL removal, lowercasing, "
          "n't expansion, stop-word removal that *keeps negations*)",
          "- Model selection: highest **macro-F1 on the validation set**; all numbers below are on the untouched **test set**.\n",
          "## Model comparison (test set, macro-averaged)\n",
          "| Model | Accuracy | Precision | Recall | F1 | Val F1 | Train time |", "|---|---|---|---|---|---|---|"]
    for n, r in results.items():
        t = r["test"]
        L.append(f"| {n}{' **(best)**' if n == best else ''} | {t['accuracy']:.3f} | {t['precision_macro']:.3f} | "
                 f"{t['recall_macro']:.3f} | {t['f1_macro']:.3f} | {r['val']['f1_macro']:.3f} | {r['train_seconds']}s |")
    L.append("\n## Per-class results\n")
    for n, r in results.items():
        L += [f"### {n}", "```", r["report_text"].rstrip(), "```"]
    L += ["\n## Confusion matrices", f"Best model: ![best](confusion_matrix_best.png)\n"]
    cm = confusion_matrix(y_te, pred, labels=LABELS)
    L += ["| Actual \\ Predicted | " + " | ".join(LABELS) + " |", "|---|---|---|---|"]
    L += [f"| {lab} | " + " | ".join(map(str, row)) + " |" for lab, row in zip(LABELS, cm)]
    if top_words:
        L += ["\n## Most indicative words (best model)"] + [f"- **{k}**: {', '.join(v)}" for k, v in top_words.items()]
    L += ["\n## Analysis & limitations",
          "- Neutral (3-star) reviews are normally the hardest class: they share vocabulary with both extremes, "
          "so most errors in the confusion matrix involve Neutral. Check the per-class recall above.",
          "- 3-star reviews are a noisy proxy for 'neutral' sentiment (many are mixed or sarcastic).",
          "- Bag-of-words models cannot capture sarcasm or long-range context; a fine-tuned transformer would likely add a few F1 points at much higher cost.",
          "- Class balancing was applied; on the natural (~80% positive) distribution, accuracy would look higher but macro-F1 would not."]
    (ART / "evaluation_report.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
