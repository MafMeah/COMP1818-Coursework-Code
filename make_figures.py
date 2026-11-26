"""generates report figures directly with matplotlib.savefig
usage:
    python make_figures.py --out ../figures
writes f1_comparison.pdf, confusion_matrix.pdf and vader_compound.pdf
"""
import argparse
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sentiment import LABELS, MODEL_NAMES, RESULTS, SPLITS

SHORT={"majority": "Majority", "random": "Random", "vader_default": "VADER\n(default)", "vader_tuned": "VADER\n(tuned)", "tfidf_lr": "TF-IDF\n+LR", "hybrid": "Hybrid", "distilbert": "Distil-\nBERT"}
COLORS={"baseline": "#9E9E9E", "symbolic": "#DD8452", "ml": "#4C72B0"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})

def group(m):
    return "baseline" if m in ("majority", "random") else \
        "symbolic" if m.startswith("vader") else "ml"

def f1_bars(met, out):
    fig, ax=plt.subplots(figsize=(3.4, 2.4))
    x=np.arange(len(met))
    err=np.vstack([met["macro_f1"] - met["f1_ci_low"], met["f1_ci_high"] - met["macro_f1"]])
    ax.bar(x, met["macro_f1"], yerr=err, capsize=2, color=[COLORS[group(m)] for m in met["model"]])
    ax.axhline(1 / 3, ls="--", lw=0.8, color="k")
    ax.text(len(met) - 0.5, 1 / 3 + 0.01, "chance", ha="right", va="bottom", fontsize=6)
    for i, v in enumerate(met["macro_f1"]):
        ax.text(i, v + 0.03, f"{v:.2f}", ha="center", fontsize=6)
    ax.set_xticks(x, [SHORT[m] for m in met["model"]], fontsize=6)
    ax.set_ylabel("Test macro-F1")
    ax.set_ylim(0, 1.2)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS.values()]
    ax.legend(handles, ["Trivial baseline", "Symbolic (rule-based)", "Machine learning"], fontsize=6, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02), handlelength=1, columnspacing=1)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "f1_comparison.pdf"))
    plt.close(fig)

def confusion(preds, best, out):
    cm=confusion_matrix(preds["y_true"], preds[best], labels=[0, 1, 2], normalize="true")
    fig, ax=plt.subplots(figsize=(2.8, 2.4))
    im=ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(3), LABELS)
    ax.set_yticks(range(3), LABELS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(MODEL_NAMES[best], fontsize=8)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", color="white" if cm[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "confusion_matrix.pdf"))
    plt.close(fig)

def vader_hist(out):
    test=pd.read_csv(os.path.join(SPLITS, "test.csv"), keep_default_na=False)
    fig, ax=plt.subplots(figsize=(3.4, 2.2))
    bins=np.linspace(-1, 1, 41)
    for k, c in zip(range(3), ["#C44E52", "#8C8C8C", "#55A868"]):
        ax.hist(test.loc[test["label"]==k, "v_compound"], bins=bins, alpha=0.55, color=c, label=LABELS[k], density=True)
    ax.axvline(-0.05, ls=":", color="k", lw=0.8)
    ax.axvline(0.05, ls=":", color="k", lw=0.8)
    ax.set_xlabel("VADER compound score")
    ax.set_ylabel("Density")
    ax.legend(title="True class", fontsize=6, title_fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "vader_compound.pdf"))
    plt.close(fig)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("..", "figures"))
    args=ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    met=pd.read_csv(os.path.join(RESULTS, "metrics.csv"))
    preds=pd.read_csv(os.path.join(RESULTS, "predictions.csv"), keep_default_na=False)
    best=met.loc[met["macro_f1"].idxmax(), "model"]
    f1_bars(met, args.out)
    confusion(preds, best, args.out)
    vader_hist(args.out)
    print(f"Figures written to {args.out} (best model: {best})")

if __name__=="__main__":
    main()
