# Who Does What

**Decided:** Option 3, split by model count (2 / 2 / 1), with all data preparation (reqs 1–8) moved to Track B. Details for each requirement are in [`PLAN.md`](PLAN.md).

| Track | Owner | Scope | Notebook(s) | Branch |
|---|---|---|---|---|
| **A** | **Parashqevi Klimi** | **Naive Bayes + Logistic Regression** (reqs 9–16 + LR part of 17) | `02_naive_bayes.ipynb`, `03_logreg.ipynb` | `track-a-nb-lr` |
| **B** | **Xhoi Ikonomi** | **Data & preprocessing** (reqs 1–8: dataset, HTML cleaning, class balance, Bag of Words, descriptive statistics, split, training strategy) **+ SVM + LSTM** (SVM part of 17 + L1–L10) | `01_data_preprocessing.ipynb`, `04_svm.ipynb`, `05_lstm.ipynb` | `track-b-data-svm-lstm` |
| **C** | **Fabjan Lika** | **BERT** + classical comparison + final report | `06_bert.ipynb`, `07_final_report.ipynb` | `track-c-bert-report` |

Naive Bayes is a model, so it is separated from the data work: notebook 01 covers only data preparation (Lecture 4, slides 9, 11, 71–76) and notebooks 02–06 are one model each.

Each notebook has exactly one owner, so nobody edits another person's `.ipynb` (notebook merge conflicts are painful).
Every classical notebook (02 NB, 03 LR, 04 SVM) builds its own `CountVectorizer` with the **same settings** as notebook 01.

---

## What has to be done

There are **5 models** (the lecture's from-scratch Transformer is not required for our project):

| # | Model | Family | Input | Owner |
|---|---|---|---|---|
| 1 | Multinomial Naive Bayes | Classical | Bag of Words | A |
| 2 | Logistic Regression | Classical | Bag of Words | A |
| 3 | SVM | Classical | Bag of Words | B |
| 4 | LSTM from scratch | Deep learning | Token IDs, length 165 | B |
| 5 | BERT fine-tuning | Transfer learning | WordPiece | C |

### Hand-offs between tracks

- **B → A:** B fixes the final cleaning and `CountVectorizer` settings (lowercase, token pattern, stop words) in notebook 01 early, ideally by Thu 3 Dec, so NB, LR and SVM use the identical setup. **Done.**
- **A, B → C:** everyone calls `save_results(...)` by Tue 8 Dec; C builds the NB vs LR vs SVM comparison and the 5-model table from `load_all_results()`. **Done:** all 5 models saved, all PRs merged 3 Dec.
- **B → C:** B gives C the "is a more complex model better?" conclusion from the LSTM for the report discussion. **Done.**

> Everyone must still understand **all** parts: the professor may question anyone about anything, and grades can differ within the group.

---

## Shared responsibilities (everyone)

- [x] **Bag of Words is non-negotiable** (professor): NB, LR and SVM use `CountVectorizer`. Anything else only as a labelled extra.
- [ ] Read Lecture 4 slides 71–111 and `docs/First_project.pdf`
- [x] Use `load_splits()` and `save_results()`: never re-split, never tune on test
- [x] Review one teammate's notebook before merge
- [ ] Be able to explain **every** part (professor may grade members differently)
- [x] Prepare your presentation slides/section
- [ ] Attend Sun 6 Dec checkpoint and Thu 10 Dec rehearsal

## Progress checklist

### Track A — Parashqevi Klimi
- [x] Bag of Words with the settings from notebook 01 (fit on train only)
- [x] NB α tuning + plot
- [x] Final NB on train+val (refit vectorizer)
- [x] Confusion matrix + classification report + interpretation
- [x] SHAP waterfall + force on a false positive
- [x] ROC + AUC
- [x] `save_results("naive_bayes", ...)`
- [x] LR tuning + final model + evaluation + SHAP + ROC
- [x] `save_results("logistic_regression", ...)`
- [x] Presentation: slides for Naive Bayes and Logistic Regression

### Track B — Xhoi Ikonomi
- [x] Dataset description
- [x] HTML cleaning: tags and entities, before/after, count of affected rows
- [x] Class distribution plot + "why balance matters"
- [x] Bag of Words (fit on train only): vocab size, sparsity, example vector; share final settings with Track A
- [x] Descriptive statistics: lengths, top words per class, duplicates, other stats
- [x] "Most important step before training" answer
- [x] Split explanation + per-split class counts
- [x] Training strategy
- [x] SVM tuning + final model + evaluation + SHAP + ROC (`decision_function`)
- [x] `save_results("svm", ...)`
- [x] Tokenizer + vocab (train only) + PAD/UNK
- [x] Sequences of length 165 (+ packing or masking)
- [x] LSTM model + architecture explanation
- [x] Training loop (Adam, BCEWithLogitsLoss) + backprop demo
- [x] Loss/accuracy curves + overfitting analysis
- [x] LSTM test evaluation + `save_results("lstm", ...)`
- [x] "Is a more complex model better?" discussion
- [x] Presentation: slides for data preparation, SVM and LSTM

### Track C — Fabjan Lika
- [x] BERT load + tokenise + fine-tune
- [x] BERT curves + test evaluation + `save_results("bert", ...)`
- [x] NB vs LR vs SVM comparison (table + combined ROC)
- [x] Final report: abstract (≤ ½ A4), methodology, 5-model table, combined ROC
- [x] Limitations & improvements, conclusion
- [x] Presentation: slides for BERT, the model comparison and the conclusion
