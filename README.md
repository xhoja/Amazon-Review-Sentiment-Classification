# Amazon Review Sentiment Classification

Course: Natural Language Processing (Prof. Nikolin Prenga) · **Deadline: 11 December 2026** · Weight: 30–40 pts

**Team:** Xhoi Ikonomi · Parashqevi Klimi · Fabian Lika

> **Goal:** predict whether an Amazon product review sentence is **positive (1)** or **negative (0)**, comparing
> classical models (Naive Bayes, Logistic Regression, SVM) with deep learning (LSTM from scratch, fine-tuned BERT).
> The professor cares more about **method, choices and interpretation** than raw accuracy.

**Pick your part in [`TASKS.md`](TASKS.md)** · Full plan & timeline in [`PLAN.md`](PLAN.md)

---

## Non-negotiable rule: Bag of Words

The professor said explicitly: **the only thing we cannot negotiate is using Bag of Words.**

- **NB, Logistic Regression and SVM must use Bag of Words**: `sklearn.feature_extraction.text.CountVectorizer` (raw word counts).
- **Do not replace it** with TF-IDF, word embeddings, etc. Extra experiments (for example TF-IDF or bigrams) are allowed only
  **in addition to** the BoW models, clearly labelled as extras, and never as the main reported model.
- Fit the vectorizer on **train only** while tuning, then **refit on train+val** for the final model (requirement 11).
- LSTM and BERT use sequence representations (token IDs / WordPiece), as the PDF requires. That is expected and fine.

## Dataset

- `data/Amazon_Dataset.csv` — 1,000 sentences, columns `text`, `label`.
- Source: UCI *Sentiment Labelled Sentences* (Kotzias et al., 2015), Amazon part (cell phones & accessories).
- **Balanced:** 500 negative / 500 positive.
- **100 rows contain injected HTML tags** (`<b>`, `<i>`, `<p>`, `<strong>`) → must be removed (requirement 2).

## Shared split — read this before writing any code

All models **must** use the same split so the comparison is fair (requirement 17).
It is already generated and committed in `data/splits/`:

| Split | Rows | Neg / Pos | Use |
|---|---|---|---|
| `train.csv` | 700 | 350 / 350 | fit models |
| `val.csv`   | 150 |  75 / 75  | hyperparameter tuning, early stopping |
| `test.csv`  | 150 |  75 / 75  | **only once, final evaluation** |

Stratified 70/15/15, `random_state=42`, HTML already cleaned (raw text kept in `text_raw`).

```python
import sys; sys.path.append("..")          # notebooks live in notebooks/
from src.data import load_splits
train, val, test = load_splits()           # DataFrames: orig_index, text, label, text_raw
```

Warning: Do **not** re-split or regenerate. Do **not** touch `test` for tuning.

## Saving results (so the final comparison is automatic)

At the end of every model notebook:

```python
from src.results import save_results
save_results("naive_bayes", y_test, y_pred, y_proba, best_params={"alpha": 1.0})
```

`y_proba` = probability (or score) of the **positive** class on the **test** set.
Model names: `naive_bayes`, `logistic_regression`, `svm`, `lstm`, `bert`.

## Repo structure

```
├── README.md            ← you are here
├── PLAN.md              ← requirements → tasks, timeline, conventions
├── TASKS.md             ← who does what + progress checklist
├── requirements.txt
├── data/
│   ├── Amazon_Dataset.csv
│   └── splits/          ← frozen train/val/test (DO NOT regenerate)
├── docs/First_project.pdf
├── tests/               ← python -m pytest -q
├── src/
│   ├── data.py          ← load_splits (shared)
│   ├── preprocess.py    ← clean_text, tokenizer, make_vectorizer (shared, Track B)
│   └── results.py       ← save_results, load_all_results (shared)
├── notebooks/
│   ├── 01_data_preprocessing.ipynb     ← Track B (Xhoi Ikonomi)
│   ├── 02_naive_bayes.ipynb            ← Track A (Parashqevi Klimi)
│   ├── 03_logreg.ipynb                 ← Track A (Parashqevi Klimi)
│   ├── 04_svm.ipynb                    ← Track B (Xhoi Ikonomi)
│   ├── 05_lstm.ipynb                   ← Track B (Xhoi Ikonomi)
│   ├── 06_bert.ipynb                   ← Track C (Fabian Lika)
│   └── 07_final_report.ipynb           ← Track C leads, everyone contributes
└── results/             ← metrics JSON, test predictions, figures/
```

## Setup

```bash
git clone https://github.com/xhoja/Amazon-Review-Sentiment-Classification.git
cd Amazon-Review-Sentiment-Classification
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

BERT fine-tuning on 700 sentences runs fine on Apple Silicon (`mps`), or use Google Colab (free GPU).

## Git workflow

- One branch per track: `track-a-nb-lr`, `track-b-data-svm-lstm`, `track-c-bert-report`.
- Only edit the notebooks of your own track (see `TASKS.md`).
- Commit often; open a Pull Request into `main`; one teammate glances at it before merging.
- **Clear notebook outputs before committing** if they are huge (BERT logs), or keep only the final run.
- Never commit `.venv/`, model checkpoints (`*.pt`, `*.bin`, `*.safetensors`) — they are git-ignored.

## Lecture reference

Lecture 4, **slides 71–111**: same pipeline on IMDb sentences (NB → LR → SVM → LSTM → Transformer → BERT).
Use as a guide, not copy. Differences in **our** task: dataset is Amazon, LSTM sequence length is **165**,
and BERT must be evaluated on the **test** set (in the slides it was only validation — slide 107 lists this as a limitation).
