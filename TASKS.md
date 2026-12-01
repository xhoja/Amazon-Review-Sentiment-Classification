# Pick Your Track

Two steps:
1. **Vote** for how we split the work (Step 1).
2. **Claim** one track inside the option that wins (Step 2). First come, first served.

Write your name, commit and push (or post in the group chat and someone updates this file).
Details for each requirement are in [`PLAN.md`](PLAN.md).

---

## What has to be done

There are **5 models** (the lecture's from-scratch Transformer is not required for our project):

| # | Model | Family | Input | Difficulty *on this dataset* |
|---|---|---|---|---|
| 1 | Multinomial Naive Bayes | Classical | Bag of Words | ★★☆☆☆ (but it comes with reqs 1–16: data, EDA, SHAP, ROC) |
| 2 | Logistic Regression | Classical | Bag of Words | ★☆☆☆☆ (reuses the NB pipeline) |
| 3 | SVM | Classical | Bag of Words | ★★☆☆☆ (no `predict_proba` by default, so ROC/SHAP take care) |
| 4 | LSTM from scratch | Deep learning | Token IDs, length 165 | ★★★★★ (hardest, see below) |
| 5 | BERT fine-tuning | Transfer learning | WordPiece | ★★★☆☆ (short code, needs GPU/MPS/Colab, will score high) |

Shared non-model work: **data and EDA** (reqs 1–8) and the **final report** (abstract, comparison, limitations).

### Why the LSTM is the hardest part on this dataset

Measured on our training split:

| Fact | Value | Consequence |
|---|---|---|
| Training sentences | 700 | Very little data for a network learning embeddings from scratch, so it overfits quickly |
| Average sentence length | ~10 words (max 30) | The required length of 165 means **~94 % of every sequence is padding**. Without `pack_padded_sequence` or masking, the final hidden state is computed mostly from `<PAD>` tokens |
| Training vocabulary | ~1,500 words, 57 % of them seen only once | Most embeddings get almost no training signal |
| Test tokens that are `<UNK>` | ~15 % | Many test words are unknown to the model |

The LSTM part also carries the most "explain it" requirements (backprop demo, overfitting analysis, "is a more complex model better?").
On this dataset it will probably score **lower** than Naive Bayes, and the owner has to explain why.

---

## Step 1 — Vote on how to split

Put your initials in the **Votes** column.

| Option | A | B | C | Balance | Votes |
|---|---|---|---|---|---|
| **1. By model family** | Data + EDA + **NB** | **LR + SVM** + final report | **LSTM + BERT** | Uneven: C is much heavier | |
| **2. LSTM with the classical models** | Data + EDA + **NB** | **LR + SVM + LSTM** | **BERT** + final report | Uneven: B is much heavier | |
| **3. By model count (2/2/1)** | Data + EDA + **NB + LR** | **SVM + LSTM** | **BERT** + final report | Most even, but LR and SVM are split apart (duplicated setup) | |

---

## Difficulty ranking — read before you vote or claim

Scale: ★ = easy … ★★★★★ = hardest. The ratings consider coding effort, compute needs, how many requirements must be **explained**, and how this dataset behaves (small, short sentences, many rare words).

### Options, from most even to least even

| Rank | Option | Track difficulties (A / B / C) | Gap between hardest and easiest track |
|---|---|---|---|
| 1 (most even) | **Option 3** | ★★★½ / ★★★★ / ★★½ | 1½ stars |
| 2 | **Option 2** | ★★★ / ★★★★½ / ★★½ | 2 stars |
| 3 (least even) | **Option 1** | ★★★ / ★★½ / ★★★★★ | 2½ stars |

### All tracks, from hardest to easiest

| Rank | Track | Difficulty | Why |
|---|---|---|---|
| 1 | **Option 1 · C**: LSTM + BERT | ★★★★★ | Two deep learning models, PyTorch from scratch and Hugging Face, needs GPU/MPS/Colab, the LSTM traps above, and the most "explain it" requirements |
| 2 | **Option 2 · B**: LR + SVM + LSTM | ★★★★½ | The full LSTM, plus two classical models to tune, explain with SHAP and evaluate. Switches between scikit-learn and PyTorch |
| 3 | **Option 3 · B**: SVM + LSTM | ★★★★ | The full LSTM plus one classical model. Has to rebuild the Bag-of-Words setup for the SVM separately from LR |
| 4 | **Option 3 · A**: Data + EDA + NB + LR | ★★★½ | Requirements 1–16 (the most written answers and plots) plus a second classical model |
| 5 | **Options 1 & 2 · A**: Data + EDA + NB | ★★★ | Many requirements and plots, but simple models. Sets the pipeline the others copy, so they should start early |
| 6 | **Option 1 · B**: LR + SVM + final report | ★★½ | Reuses A's pipeline. The work is mostly careful writing: abstract, comparison, limitations |
| 7 | **Options 2 & 3 · C**: BERT + final report | ★★½ | BERT is about 50 lines with Hugging Face and will score highest. Needs GPU/MPS/Colab. The rest is report writing |

> Everyone must still understand **all** parts: the professor may question anyone about anything, and grades can differ within the group.

---

## Step 2 — Claim a track

### If Option 1 wins

| Track | Scope | Notebook(s) | Load | **Claimed by** |
|---|---|---|---|---|
| **A** | Dataset intro, HTML cleaning, class balance, EDA, Bag of Words, split explanation, **Naive Bayes** (α tuning, final model, confusion matrix, SHAP on a false positive, ROC/AUC): reqs 1–16 | `01_data_eda_naive_bayes.ipynb` | Medium · lots of plots and explanation | _______________ |
| **B** | **Logistic Regression + SVM** (full procedure, SHAP, ROC) and the classical comparison: req 17 · **plus** the final report notebook (abstract, combined results, limitations, conclusion) | `02_logreg_svm.ipynb`, `05_final_report.ipynb` | Medium · writing-heavy | _______________ |
| **C** | **LSTM** from scratch in PyTorch (vocab, PAD/UNK, length 165, backprop demo, curves, test evaluation) **+ BERT** fine-tuning (Hugging Face, test evaluation) | `03_lstm.ipynb`, `04_bert.ipynb` | **High** · coding-heavy, needs GPU/MPS or Colab | _______________ |

### If Option 2 wins

| Track | Scope | Notebook(s) | Load | **Claimed by** |
|---|---|---|---|---|
| **A** | Data, EDA, Bag of Words, **Naive Bayes** (reqs 1–16) | `01_data_eda_naive_bayes.ipynb` | Medium | _______________ |
| **B** | **LR + SVM** (req 17) **+ LSTM** (all LSTM reqs) | `02_logreg_svm.ipynb`, `03_lstm.ipynb` | **High** | _______________ |
| **C** | **BERT** + final report + combined comparison of all 5 models | `04_bert.ipynb`, `05_final_report.ipynb` | Medium | _______________ |

### If Option 3 wins

| Track | Scope | Notebook(s) | Load | **Claimed by** |
|---|---|---|---|---|
| **A** | Data, EDA, Bag of Words, **NB + LR** | `01_data_eda_naive_bayes.ipynb`, `02_logreg_svm.ipynb` (LR part) | Medium-High | _______________ |
| **B** | **SVM + LSTM** | `02_logreg_svm.ipynb` (SVM part), `03_lstm.ipynb` | **High** | _______________ |
| **C** | **BERT** + final report | `04_bert.ipynb`, `05_final_report.ipynb` | Medium | _______________ |

## Shared responsibilities (everyone)

- [ ] ⛔ **Bag of Words is non-negotiable** (professor): NB, LR and SVM use `CountVectorizer`. Anything else only as a labelled extra.
- [ ] Read Lecture 4 slides 71–111 and `docs/First_project.pdf`
- [ ] Use `load_splits()` and `save_results()` — never re-split, never tune on test
- [ ] Review one teammate's notebook before merge
- [ ] Be able to explain **every** part (professor may grade members differently)
- [ ] Prepare your presentation slides/section
- [ ] Attend Sun 6 Dec checkpoint and Thu 10 Dec rehearsal

## Progress checklist

### Track A
- [ ] Dataset description
- [ ] HTML cleaning (before/after, count)
- [ ] Class distribution plot + "why balance matters"
- [ ] EDA: lengths, top words per class, other stats
- [ ] Bag of Words (fit on train only)
- [ ] "Most important step before training" answer
- [ ] Split explanation + per-split class counts
- [ ] NB α tuning + plot
- [ ] Final NB on train+val (refit vectorizer)
- [ ] Confusion matrix + classification report + interpretation
- [ ] SHAP waterfall + force on a false positive
- [ ] ROC + AUC
- [ ] `save_results("naive_bayes", ...)`

### Track B
- [ ] LR tuning + final model + evaluation + SHAP + ROC
- [ ] SVM tuning + final model + evaluation + SHAP + ROC
- [ ] `save_results("logistic_regression")`, `save_results("svm")`
- [ ] NB vs LR vs SVM comparison
- [ ] Final report: abstract (≤ ½ A4), methodology, 5-model table, combined ROC
- [ ] Limitations & improvements, conclusion

### Track C
- [ ] Tokenizer + vocab (train only) + PAD/UNK
- [ ] Sequences of length 165
- [ ] LSTM model + architecture explanation
- [ ] Training loop (Adam, BCEWithLogitsLoss) + backprop demo
- [ ] Loss/accuracy curves + overfitting analysis
- [ ] LSTM test evaluation + `save_results("lstm")`
- [ ] BERT load + tokenise + fine-tune
- [ ] BERT curves + test evaluation + `save_results("bert")`
- [ ] "Is a more complex model better?" discussion
