"""three class sentiment analysis of Amazon Fashion reviews
reproduces the VADER setup of Shobayo et al. (2024), "Customer Sentiments in Product Reviews: A Comparative Study with GooglePaLM", Analytics 3(2)
it then extends it with:
-trivial baselines
-VADER with decision thresholds tuned on a validation set
-TF-IDF + logistic regression with a hyperparameter grid search
-hybrid model: TF-IDF features + weighted VADER scores
-bootstrap 95% confidence intervals and McNemar significance tests
distilbert finetuning is in distilbert.py (needs a GPU)
usage:
    python sentiment.py --data Amazon_Fashion.jsonl
    python sentiment.py --data Amazon_Fashion.jsonl --per-class 20000   # faster
data: Amazon Reviews 2023 (Hou et al., 2024), "Amazon_Fashion" review file (McAuley-Lab/Amazon-Reviews-2023, raw/review_categories/Amazon_Fashion.jsonl). JSON lines, plain or gzipped; each review's "rating" (1-5) and "text" fields are used.
"""

import argparse
import gzip
import json
import os
import pickle
import time
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from scipy.stats import binomtest
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

LABELS=["negative", "neutral", "positive"]  #encoded 0, 1, 2
VADER_COLS=["v_neg", "v_neu", "v_pos", "v_compound"]
RESULTS="results"
SPLITS=os.path.join(RESULTS, "splits")

#pretty names used in tables/figures in display order
MODEL_NAMES={
    "majority": "Majority class",
    "random": "Uniform random",
    "vader_default": "VADER (default thresholds)",
    "vader_tuned": "VADER (tuned thresholds)",
    "tfidf_lr": "TF-IDF + LogReg",
    "hybrid": "Hybrid TF-IDF + VADER",
    "distilbert": "DistilBERT (fine-tuned)",
}

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "run_log.txt"), "a", encoding="utf-8") as f:
        f.write(msg + "\n")

#data
def read_reviews(path):
    """read JSON-lines reviews"""
    opener=gzip.open if path.endswith(".gz") else open
    rows=[]
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line=line.strip()
            if not line:
                continue
            r=json.loads(line)
            text=r.get("reviewText", r.get("text"))
            rating=r.get("overall", r.get("rating"))
            rows.append((text, rating))
    return pd.DataFrame(rows, columns=["text", "rating"])

def rating_to_label(r):
    #same rule as the base paper: <3 negative, 3 neutral, >3 positive.
    return 0 if r < 3 else (1 if r==3 else 2)

def prepare_data(path, per_class, seed):
    df=read_reviews(path)
    n0=len(df)
    df=df.dropna(subset=["text", "rating"])
    df["text"]=df["text"].astype(str).str.strip()
    df=df[df["text"].str.len() > 0]
    n_missing=n0 - len(df)
    #remove exact duplicate texts so the same review cannot appear in both train and test (Amazon dumps contain many duplicates)
    n1=len(df)
    df=df.drop_duplicates(subset="text")
    n_dupes=n1 - len(df)
    df["label"]=df["rating"].astype(float).map(rating_to_label).astype(int)
    counts=df["label"].value_counts().sort_index()
    log(f"Loaded {n0} reviews; dropped {n_missing} empty, {n_dupes} duplicate texts")
    log("Class counts before balancing: " +
        ", ".join(f"{LABELS[k]}={v}" for k, v in counts.items()))
    #balance by down-sampling every class to the same size
    n=min(int(counts.min()), per_class) if per_class else int(counts.min())
    df=(df.groupby("label", group_keys=False)
            .sample(n=n, random_state=seed)
            .reset_index(drop=True))
    log(f"Balanced to {n} reviews per class ({len(df)} total)")

    #70/10/20 train/validation/test, stratified (paper: 70:20:10 train:test:validation)
    train, rest=train_test_split(df, test_size=0.30, stratify=df["label"], random_state=seed)
    val, test=train_test_split(rest, test_size=2 / 3, stratify=rest["label"], random_state=seed)
    log(f"Split sizes: train={len(train)}, val={len(val)}, test={len(test)}")
    return (train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True))

#VADER (symbolic, rule-based)
def get_vader():
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    except ImportError:
        from nltk.sentiment.vader import SentimentIntensityAnalyzer
    return SentimentIntensityAnalyzer()

def add_vader_scores(dfs):
    sia=get_vader()
    for name, df in dfs.items():
        t=time.time()
        scores=[sia.polarity_scores(x) for x in df["text"]]
        df["v_neg"]=[s["neg"] for s in scores]
        df["v_neu"]=[s["neu"] for s in scores]
        df["v_pos"]=[s["pos"] for s in scores]
        df["v_compound"]=[s["compound"] for s in scores]
        log(f"VADER scored {name} ({len(df)} reviews) in {time.time() - t:.1f}s")

def vader_predict(compound, lo, hi):
    """compound <= lo -> negative, >= hi -> positive, otherwise neutral."""
    c=np.asarray(compound)
    return np.where(c <= lo, 0, np.where(c >= hi, 2, 1))

def tune_vader_thresholds(compound, y):
    best=(-1, None)
    grid=np.round(np.arange(-0.95, 0.96, 0.05), 2)
    for lo in grid:
        for hi in grid[grid > lo]:
            f1=f1_score(y, vader_predict(compound, lo, hi), average="macro")
            if f1 > best[0]:
                best=(f1, (float(lo), float(hi)))
    return best

#machine-learning models
def tfidf(ngram, max_features):
    return TfidfVectorizer(lowercase=True, ngram_range=ngram, min_df=2, max_features=max_features, sublinear_tf=True, strip_accents="unicode")

def logreg(C, seed):
    return LogisticRegression(C=C, max_iter=2000, random_state=seed)

def vader_block(df, scaler, weight):
    return csr_matrix(scaler.transform(df[VADER_COLS].values) * weight)

#evaluation
def scores(y, p):
    return {
        "accuracy": accuracy_score(y, p),
        "macro_precision": precision_score(y, p, average="macro", zero_division=0),
        "macro_recall": recall_score(y, p, average="macro", zero_division=0),
        "macro_f1": f1_score(y, p, average="macro", zero_division=0),
        **{f"f1_{lab}": v for lab, v in
           zip(LABELS, f1_score(y, p, average=None, labels=[0, 1, 2], zero_division=0))},
    }

def bootstrap_ci(y, p, n_boot=1000, seed=0):
    rng=np.random.default_rng(seed)
    y, p=np.asarray(y), np.asarray(p)
    stats=[]
    for _ in range(n_boot):
        idx=rng.integers(0, len(y), len(y))
        stats.append(f1_score(y[idx], p[idx], average="macro", zero_division=0))
    return np.percentile(stats, [2.5, 97.5])

def mcnemar(y, pa, pb):
    """do models a and b have different error rates"""
    a_ok, b_ok=(pa==y), (pb==y)
    n01, n10=int(np.sum(a_ok & ~b_ok)), int(np.sum(~a_ok & b_ok))
    if n01 + n10==0:
        return 1.0
    return binomtest(n01, n01 + n10, 0.5).pvalue

def evaluate_all(pred_path=os.path.join(RESULTS, "predictions.csv")):
    """recompute metrics for every model column in predictions.csv and write metrics.csv, metrics_table.tex and significance.csv"""
    df=pd.read_csv(pred_path)
    y=df["y_true"].values
    models=[m for m in MODEL_NAMES if m in df.columns]
    rows=[]
    for m in models:
        s=scores(y, df[m].values)
        s["f1_ci_low"], s["f1_ci_high"]=bootstrap_ci(y, df[m].values)
        rows.append({"model": m, "name": MODEL_NAMES[m], **s})
    met=pd.DataFrame(rows)
    met.to_csv(os.path.join(RESULTS, "metrics.csv"), index=False)
    #significance: every learned model vs the best one.
    best=met.loc[met["macro_f1"].idxmax(), "model"]
    sig=[{"model_a": best, "model_b": m,
            "mcnemar_p": mcnemar(y, df[best].values, df[m].values)}
           for m in models if m != best]
    pd.DataFrame(sig).to_csv(os.path.join(RESULTS, "significance.csv"), index=False)

    #LaTeX table body
    lines=[]
    for _, r in met.iterrows():
        name=r["name"]
        if r["model"]==best:
            name=r"\textbf{" + name + "}"
        lines.append(
            f"{name} & {r['accuracy']:.3f} & {r['macro_precision']:.3f} & "
            f"{r['macro_recall']:.3f} & {r['macro_f1']:.3f} "
            f"[{r['f1_ci_low']:.3f}, {r['f1_ci_high']:.3f}] & "
            f"{r['f1_negative']:.2f}/{r['f1_neutral']:.2f}/{r['f1_positive']:.2f} \\\\")
    #comparison (Shobayo et al. 2024, Table 2).
    table=[r"\begin{tabular}{lccccc}", r"\toprule",
             r"Model & Accuracy & Macro-P & Macro-R & Macro-F1 [95\% CI] & F1 neg/neu/pos \\",
             r"\midrule", *lines, r"\midrule",
             r"VADER, reported in~\cite{shobayo2024customer} & 0.46 & 0.50 & 0.47 & 0.41 & -- \\",
             r"BERT, reported in~\cite{shobayo2024customer} & 0.66 & 0.67 & 0.66 & 0.63 & -- \\",
             r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(RESULTS, "metrics_table.tex"), "w") as f:
        f.write("\n".join(table) + "\n")

    with pd.option_context("display.width", 160, "display.max_columns", 20):
        log("\n" + met[["name", "accuracy", "macro_f1", "f1_ci_low", "f1_ci_high",
                        "f1_negative", "f1_neutral", "f1_positive"]]
            .round(3).to_string(index=False))
    log(f"Best model: {best}; McNemar p-values written to significance.csv")
    return met

def save_errors(test, preds, model, k=60, seed=0):
    wrong=test[preds != test["label"].values].copy()
    wrong["pred"]=preds[preds != test["label"].values]
    wrong["true_label"]=wrong["label"].map(dict(enumerate(LABELS)))
    wrong["pred_label"]=wrong["pred"].map(dict(enumerate(LABELS)))
    wrong=wrong.sample(n=min(k, len(wrong)), random_state=seed)
    wrong[["true_label", "pred_label", "rating", "v_compound", "text"]].to_csv(
        os.path.join(RESULTS, f"errors_{model}.csv"), index=False)

#main
def main():
    ap=argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="Amazon reviews JSON(.gz) file")
    ap.add_argument("--per-class", type=int, default=97031,
                    help="reviews per class after balancing (paper: 97031)")
    ap.add_argument("--max-features", type=int, default=200000)
    ap.add_argument("--seed", type=int, default=42)
    args=ap.parse_args()
    np.random.seed(args.seed)
    os.makedirs(SPLITS, exist_ok=True)
    open(os.path.join(RESULTS, "run_log.txt"), "w").close()
    log(f"Arguments: {vars(args)}")
    train, val, test=prepare_data(args.data, args.per_class, args.seed)
    add_vader_scores({"train": train, "val": val, "test": test})
    for name, df in [("train", train), ("val", val), ("test", test)]:
        df.to_csv(os.path.join(SPLITS, f"{name}.csv"), index=False)
    y_tr, y_va, y_te=train["label"].values, val["label"].values, test["label"].values
    preds={"y_true": y_te}
    params={}

    #trivial baselines
    for name, strat in [("majority", "most_frequent"), ("random", "uniform")]:
        clf=DummyClassifier(strategy=strat, random_state=args.seed).fit(train[["text"]], y_tr)
        preds[name]=clf.predict(test[["text"]])

    #VADER with the authors' recommended thresholds (+/-0.05)
    preds["vader_default"]=vader_predict(test["v_compound"], -0.05, 0.05)
    params["vader_default"]={"lo": -0.05, "hi": 0.05}

    # VADER with thresholds tuned on validation macro-F1
    f1, (lo, hi)=tune_vader_thresholds(val["v_compound"].values, y_va)
    preds["vader_tuned"]=vader_predict(test["v_compound"], lo, hi)
    params["vader_tuned"]={"lo": lo, "hi": hi, "val_macro_f1": f1}
    log(f"VADER tuned thresholds lo={lo}, hi={hi} (val macro-F1={f1:.3f})")

    #TF-IDF + logistic regression: grid search on validation set
    best=(-1, None, None, None)
    for ngram in [(1, 1), (1, 2)]:
        vec=tfidf(ngram, args.max_features)
        X_tr=vec.fit_transform(train["text"])
        X_va=vec.transform(val["text"])
        for C in [0.25, 1.0, 4.0]:
            t=time.time()
            clf=logreg(C, args.seed).fit(X_tr, y_tr)
            f1=f1_score(y_va, clf.predict(X_va), average="macro")
            log(f"  TF-IDF ngram={ngram} C={C}: val macro-F1={f1:.4f} ({time.time() - t:.0f}s)")
            if f1 > best[0]:
                best=(f1, {"ngram": list(ngram), "C": C}, vec, clf)
    f1, p, vec, clf=best
    params["tfidf_lr"]={**p, "val_macro_f1": f1}
    X_tr, X_va, X_te=(vec.transform(train["text"]), vec.transform(val["text"]),
                        vec.transform(test["text"]))
    preds["tfidf_lr"]=clf.predict(X_te)
    log(f"TF-IDF + LR best: {p} (val macro-F1={f1:.4f})")

    #hybrid: best TF-IDF features + standardised VADER scores x weight
    scaler=StandardScaler().fit(train[VADER_COLS].values)
    best_h=(-1, None, None)
    for w in [0.5, 1.0, 2.0, 4.0]:
        H_tr=hstack([X_tr, vader_block(train, scaler, w)]).tocsr()
        H_va=hstack([X_va, vader_block(val, scaler, w)]).tocsr()
        for C in sorted({p["C"] / 2, p["C"], p["C"] * 2}):
            clf_h=logreg(C, args.seed).fit(H_tr, y_tr)
            f1=f1_score(y_va, clf_h.predict(H_va), average="macro")
            log(f"  Hybrid w={w} C={C}: val macro-F1={f1:.4f}")
            if f1 > best_h[0]:
                best_h=(f1, {"vader_weight": w, "C": C}, clf_h)
    f1, ph, clf_h=best_h
    H_te=hstack([X_te, vader_block(test, scaler, ph["vader_weight"])]).tocsr()
    preds["hybrid"]=clf_h.predict(H_te)
    params["hybrid"]={**ph, "val_macro_f1": f1}
    log(f"Hybrid best: {ph} (val macro-F1={f1:.4f})")

    #top TF-IDF features per class (for the discussion section)
    vocab=np.array(vec.get_feature_names_out())
    top={LABELS[k]: vocab[np.argsort(clf.coef_[k])[-15:][::-1]].tolist()
           for k in range(3)}
    params["tfidf_top_features"]=top

    #save predictions, parameters, errors; evaluate
    out=pd.DataFrame(preds)
    out["text"]=test["text"].values
    pred_path=os.path.join(RESULTS, "predictions.csv")
    if os.path.exists(pred_path):  # keep DistilBERT column if already present
        old=pd.read_csv(pred_path)
        if "distilbert" in old.columns and len(old)==len(out) and \
                (old["y_true"].values==out["y_true"].values).all():
            out["distilbert"]=old["distilbert"].values
    out.to_csv(pred_path, index=False)
    with open(os.path.join(RESULTS, "best_params.json"), "w") as f:
        json.dump(params, f, indent=2)
    for m in ["vader_tuned", "tfidf_lr", "hybrid"]:
        save_errors(test, np.asarray(preds[m]), m, seed=args.seed)
    evaluate_all(pred_path)
    log("Done. Next: python finetune_distilbert.py (GPU), then python make_figures.py")

if __name__=="__main__":
    main()
