(3-class) amazon fashion reviews sentiment analysis
replica & extension of Shobayo et al. (2024). 'Customer Sentiments in Product Reviews: A Comparative Study with GooglePaLM'. Analytics 3(2), 241-254. doi:10.3390/analytics3020014.
/Model/Role/What extra on base paper/
/Majority class, uniform random/Trivial baselines/not in the base paper/
/VADER default +-0.05 thresholds/symbolic (rules)/Explicitly states the thresholds (not in paper)/
/VADER tuned thresholds/Symbolic/Grid-search for validation macro-F1/
/tf-idf + logistic regression/Classical ML/Tuning n-gram range & C on validation/
/Hybrid TF-IDF + VADER/Symbolic + ML/Adding vader scores with tuned weight/
/DistilBERT (finetuned)/Deep learning/Explicit finetune recipe; select best epoch in validation/
Evaluation: accuracy, macro pr/rec/f1, f1 by class, bootstrap 95% CI for macro-f1, exact mcnemar tests, save misclassified examples
##layout
main.tex, references.bib, COMPXXXX.*           latex report (module template)
code/sentiment.py                                   data prep, baselines, vader, tf-idf, hybrid, eval
code/distilbert.py                                  distilbert finetuning (gpu)
code/make_figures.py                              make figures (matplotlib savefig) -> figures/
code/requirements.txt                            python packages
code/Amazon_Fashion.jsonl                         dataset (download, see below)
code/results/                                      made by the code (metric, pred, log)
`distilbert.py` and `make_figures.py` import from `sentiment.py`, thus keep all
three scripts in `code/` together.

##dataset
Amazon Reviews 2023 (Hou et al., 2024), Amazon_Fashion (2.5M ratings, ~).
Download `Amazon_Fashion.jsonl` (1.05G) to `code/`.
```bash
wget https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories/Amazon_Fashion.jsonl
```
Or open the browser and go to
huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023
Click Files → raw → review_categories → Amazon_Fashion.jsonl

Their basic paper uses the older 2018 (883,636 reviews). Thus results are not
exactly comparable.

##running (best to run with Google Colab with T4 GPU)
Run from `code/`.
```bash
pip install -r requirements.txt
# 1 baselines, vader, tf-idf, hybrid (cpu)
python sentiment.py --data Amazon_Fashion.jsonl --per-class 20000   # quick test
python sentiment.py --data Amazon_Fashion.jsonl                     # full run
# 2 distilbert (gpu, ~15-25 min on T4 w/ defaults)
python distilbert.py                  # --max-train 0 = use all train data
# 3 figures
python make_figures.py                # -> ../figures/*.pdf
# 4 report (from top folder)
cd .. && latexmk -pdf main.tex
```
Table 1 & Figures 1-3 in the report fill in by themselves from `code/results/` and
`figures/`. Write wherever `main.tex` has red [TODO] text. Use:
- `results/run_log.txt`: dataset counts, grid-search scores, timings
- `results/best_params.json`: chosen hyperparameters, top tf-idf words per class
- `results/significance.csv`: mcnemar p-values vs best model
- `results/errors_*.csv`: misclassified examples for error analysis

##notes
- Running `sentiment.py` again overwrites `results/`. Changing its settings changes
  the splits too, so run `distilbert.py` again after. Copy `results/` & `figures/`
  somewhere safe once a run is good (on Colab download them or save to Drive).
- Seed fixed (42) everywhere. Exact duplicate review texts removed before
  splitting to stop train/test leakage (not mentioned in base paper).
- Base paper numbers come from its own split, data version & unstated settings.
  Table 1 compares against them for context only.
- Base paper code: https://github.com/Swethijith/Customer-sentiments-in-product-review
