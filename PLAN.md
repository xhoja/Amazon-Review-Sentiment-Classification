# Project Plan

> ⛔ **Non-negotiable (professor):** the classical models (NB, LR, SVM) **must use Bag of Words** (`CountVectorizer`).
> TF-IDF, bigrams and similar may appear only as clearly labelled *extra* experiments, never instead of BoW.

## 1. Requirements → owner

Numbers refer to `docs/First_project.pdf`.

### Track A — Data, EDA, Bag of Words, Naive Bayes  (`01_data_eda_naive_bayes.ipynb`)

| # | Requirement | Notes / tips |
|---|---|---|
| 1 | Read about the dataset | UCI Sentiment Labelled Sentences, Kotzias et al. 2015. Write 1 short paragraph. |
| 2 | Remove HTML tags | `src/data.clean_html` already exists — **you own it and must explain it**. Show before/after for a few rows; count affected rows (100). |
| 3 | Class distribution + balanced? | Bar plot. 500/500. Explain *why* it matters (accuracy misleading if imbalanced, stratification, metric choice). |
| 4 | Bag of Words **(mandatory)** | `CountVectorizer`. Fit **only on train**. Show vocab size, sparsity, example vector. Explain your choices (lowercase, token pattern, stop words kept or removed — careful: removing stop words drops "not", "no", which matter for sentiment). |
| 5 | Descriptive stats + visualisation | Sentence length (words/chars) per class (hist/box), top-N words per class (with/without stopwords), word cloud optional, vocab overlap. |
| 6 | "Most important step before training?" | Answer: **splitting the data / preventing data leakage** (test set untouched, vectorizer fit on train only). Justify. |
| 7 | Stratified train/val/test | Already in `data/splits/`. Explain 70/15/15 choice and show class counts per split. |
| 8 | Training strategy | Describe: tune on val → pick best → refit on train+val → evaluate once on test. |
| 9–10 | `MultinomialNB`, tune α | e.g. `[0.01, 0.1, 0.5, 1, 2, 5, 10]`. Plot val accuracy vs α. |
| 11 | Final model | Concatenate train+val, **refit `CountVectorizer`**, train with best α. |
| 12–13 | Test evaluation | Confusion matrix + `classification_report`. Interpret precision/recall/F1. |
| 14–15 | SHAP on a **false positive** | Show actual label, predicted label, predicted probability. SHAP **waterfall + force** plot. LIME optional (slide 83). |
| 16 | ROC + AUC | Interpret. |
| — | `save_results("naive_bayes", ...)` | |

### Track B — Logistic Regression, SVM, final report  (`02_logreg_svm.ipynb`, `05_final_report.ipynb`)

| # | Requirement | Notes / tips |
|---|---|---|
| 17 | Logistic Regression | **Same BoW (`CountVectorizer`) pipeline** & splits. Tune `C` (e.g. `[0.01, 0.1, 1, 10, 100]`), maybe `penalty`. |
| 17 | SVM | `LinearSVC` or `SVC(kernel="linear")`. Tune `C`. For ROC use `decision_function` scores; for probabilities use `CalibratedClassifierCV` or `SVC(probability=True)`. |
| 17 | Full procedure for both | val tuning → refit on train+val → test confusion matrix, report, ROC/AUC, SHAP (`shap.LinearExplainer`) on a false positive. |
| 17 | Compare 3 classical models | Table + combined ROC. Discuss *why* NB may win on tiny data. |
| — | `05_final_report.ipynb` | Abstract (≤ ½ A4, only real results!), intro, methodology, combined results table from `load_all_results()`, combined ROC of all 5 models, discussion, **limitations & improvements**, conclusion. |

### Track C — LSTM + BERT  (`03_lstm.ipynb`, `04_bert.ipynb`)

| # | Requirement | Notes / tips |
|---|---|---|
| L1 | Tokenise, vocab from **train only** | Lowercase + simple regex tokeniser. Report vocab size. |
| L2 | `<PAD>`=0, `<UNK>`=1 | |
| L3 | Sequence length **165** | Pad/truncate. Note: max sentence here is much shorter → mostly padding; discuss. Use `pack_padded_sequence` or mask. |
| L4 | LSTM from scratch in PyTorch | `nn.Embedding → nn.LSTM → nn.Linear(→1)`. |
| L5 | Explain architecture + hyperparams | embed dim, hidden size, layers, dropout, batch size, lr, epochs. |
| L6 | Adam + `BCEWithLogitsLoss` | |
| L7 | Show backprop | Print a parameter + its `.grad` before/after `loss.backward()` and `optimizer.step()`; explain chain rule. |
| L8 | Plot train/val loss & accuracy | Discuss overfitting; add early stopping (slide 94). |
| L9 | Test evaluation | Confusion matrix, report, ROC, AUC. `save_results("lstm", ...)` |
| L10 | Compare with classical | "Is more complex better?" |
| B1 | Load pretrained BERT + tokenizer | `bert-base-uncased` (or `distilbert-base-uncased` if slow — justify). |
| B2 | Prepare data, binary head, fine-tune | `AutoModelForSequenceClassification(num_labels=2)`. max_len ~64 is enough here (check token length distribution). |
| B3 | Own training strategy | lr 2e-5…5e-5, 2–4 epochs, batch 16, weight decay, warmup; keep best epoch by val loss. Plot curves. |
| B4 | Evaluate on **same test set** | `save_results("bert", ...)`. Compare with all others. |

## 2. Dependencies between tracks

```
src/data.py + data/splits/  (DONE)
        │
        ├── Track A ──► BoW + eval/plot helpers  ──► Track B reuses the same pattern
        ├── Track C (independent, can start day 1)
        └── all save_results(...) ──► 05_final_report (Track B assembles)
```

No one is blocked: splits are already frozen. Track B can start LR/SVM immediately with its own `CountVectorizer`.

## 3. Timeline (today = Tue 1 Dec)

| Date | Milestone |
|---|---|
| Tue 1 – Wed 2 Dec | Everyone claims a track in `TASKS.md`, sets up env, reads slides 71–111. |
| Thu 3 – Sun 6 Dec | Implementation. Push WIP to your branch daily. |
| **Sun 6 Dec** | Checkpoint call: each person shows results; agree on figures style. |
| Mon 7 – Tue 8 Dec | Finish evaluation + interpretation; `save_results` for every model; merge to `main`. |
| Wed 9 Dec | `05_final_report`: abstract, comparison, limitations. Everyone reviews. |
| Thu 10 Dec | **Rehearsal**: each person explains *another* person's part (professor will ask!). |
| **Fri 11 Dec** | Submit. |

## 4. Conventions

- Seeds: `random_state=42`, `torch.manual_seed(42)`, `np.random.seed(42)`.
- Positive class = `1`. Report **weighted** precision/F1 + per-class report.
- Every plot: title, axis labels, saved to `results/figures/<track>_<name>.png`.
- Every code cell is preceded by a markdown cell saying **what** and **why**; every result followed by **interpretation**.
- Write the "why" questions from the PDF as explicit markdown answers (req. 3, 6, 13, 16, L5, L8, L10).

## 5. Presentation (grade is given after it)

- Each member presents their track (~equal time) **and** must answer questions about all parts.
- Suggested order: A (data → NB) → B (LR/SVM + classical comparison) → C (LSTM → BERT) → B (final comparison, limitations, conclusion).

## 6. Limitations to discuss (collect ideas here)

- Very small dataset (1,000 sentences, 150 test) → high variance of metrics; one wrong prediction = 0.67 % accuracy.
- Single split; could use k-fold CV for more robust tuning.
- BoW ignores word order & negation ("not good"). Possible improvements (bigrams, TF-IDF) go in the *discussion* or as labelled extra experiments; the main classical models stay BoW (professor's rule).
- LSTM trained from scratch with 700 examples → overfitting; pretrained embeddings (GloVe) would help.
- Sequence length 165 ≫ real sentence length → mostly padding.
- Domain: cell-phone accessories only; sarcasm is hard for all models.
