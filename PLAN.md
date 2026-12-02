# Project Plan

> **Non-negotiable (professor):** the classical models (NB, LR, SVM) **must use Bag of Words** (`CountVectorizer`).
> TF-IDF, bigrams and similar may appear only as clearly labelled *extra* experiments, never instead of BoW.

## 1. Requirements → owner

Split decided: **Option 3** (A = NB + LR, B = data preparation + SVM + LSTM, C = BERT + report). See `TASKS.md`.

Numbers refer to `docs/First_project.pdf`.

### Track B — Data & preprocessing  (`01_data_preprocessing.ipynb`) · Xhoi Ikonomi

**Approach (professor):** the lecture pipeline (slides 9, 11, 71–76) is *his* methodology. It is a valid baseline, and we are encouraged to design our own.
So notebook 01 is built in two layers: (1) answer every required question, (2) **audit the lecture defaults on our data and replace them where evidence says so**.
Every decision is backed by a number measured on train/val, never by taste. The professor is not easily impressed: no decoration, only justified choices.

#### Required questions (baseline)

| # | Requirement | Notes / tips |
|---|---|---|
| 1 | Read about the dataset | UCI Sentiment Labelled Sentences, Kotzias et al. 2015. Write 1 short paragraph. |
| 2 | Remove HTML tags | `src/data.clean_html` already exists (same regex as slide 74, plus whitespace collapse) — **you own it and must explain it**. Show before/after for a few rows; count affected rows (100, tags `<i> <b> <strong> <p>`). The regex misses HTML **entities**: one row has `&amp;` (fix with `html.unescape`); `AT&T;` is not an entity. |
| 3 | Class distribution + balanced? | Bar plot. 500/500. Explain *why* it matters (accuracy misleading if imbalanced, stratification, metric choice). |
| 4 | Bag of Words **(mandatory)** | `CountVectorizer`. Fit **only on train**. Show vocab size, sparsity, example vector. Explain your choices (lowercase, token pattern, stop words kept or removed — careful: removing stop words drops "not", "no", which matter for sentiment). |
| 5 | Descriptive stats + visualisation | Sentence length (words/chars) per class (hist/box), top-N words per class (with/without stopwords), word cloud optional, vocab overlap. Also report: **10 duplicate sentences** (2 appear in both train and test, all with consistent labels: discuss as minor leakage, do not re-split) and missing spaces after periods (`reception.A`) that merge two words into one token. |
| 6 | "Most important step before training?" | Answer: **splitting the data / preventing data leakage** (test set untouched, vectorizer fit on train only). Justify. |
| 7 | Stratified train/val/test | Already in `data/splits/`. Explain 70/15/15 choice and show class counts per split. |
| 8 | Training strategy | Describe: tune on val → pick best → refit on train+val → evaluate once on test. |

#### Beyond the brief: evidence already measured on our data (2 Dec)

| Finding | Number | Why it matters |
|---|---|---|
| Default `CountVectorizer` token pattern `\b\w\w+\b` | `"Don't buy it, I hate it!! :("` → `['don', 'buy', 'it', 'hate', 'it']` | Destroys negation (`n't` → `don`), drops `!`, `I`, emoticons. The lecture default throws away sentiment cues |
| `stop_words="english"` contains **every** negation | `not, no, nor, never, nothing, none, cannot, ...` | Removing stop words deletes the strongest signal (next row) |
| Negation is highly class-skewed | 159 negative vs 42 positive rows (79 % negative) | Negation must survive preprocessing |
| `!` is class-skewed | 78 positive vs 37 negative rows | Punctuation carries signal but is dropped by default |
| Missing space after `.!?` | 27 rows (`reception.A`) | Two words fused into one rare token, hurts BoW and the LSTM vocabulary |
| Duplicates | 10 exact, **18** after lower-casing and stripping punctuation (`Great phone.` / `Great Phone.` / `Great phone!.`) | Near-duplicate leakage across splits; report, do not re-split |
| HTML tags by class | 52 positive / 48 negative | Tags are not a label artifact, so removing them leaks nothing. Show this explicitly |
| HTML entities | 1 `&amp;` | Lecture regex misses entities |
| Length by class | negative 10.6 vs positive 9.9 words, Mann–Whitney p = 0.044 | Weak effect; report with the test, not just a plot |
| Validation noise | 1 val sentence = 0.67 pp; NB val accuracy across 5 BoW variants spans 78.0–82.7 % | Standard error at 80 % with n = 150 is about 3.3 pp: **single-split differences are mostly noise**. Choose preprocessing with repeated CV, not one val score |

#### Beyond the brief: what notebook 01 will add

1. **Data audit table** (placed after req. 2, so the notebook still follows the brief's numbering): nulls, exact and normalized duplicates, label conflicts, cross-split overlap, HTML tag and entity counts per class, residual-tag check after cleaning (must be 0).
2. **Cleaning as a tested function**: tags → space, `html.unescape`, fix missing space after sentence punctuation, whitespace collapse. Before/after table and a count per rule. Lives in `src/` so every notebook uses the same code. Safe to change: the split assignment depends only on the labels and `random_state=42`, not on the text (verified), so `make_splits(overwrite=True)` with the new cleaning keeps exactly the same rows in train/val/test. Do it **before** teammates train.
3. **Tokenisation audit**: show what the default analyzer does to real sentences; design a sentiment-aware token pattern (keep `n't`/`not`, `!`, `?`, 1-char tokens where useful) and **never** use the built-in stop list (prove it with the negation numbers above).
4. **Negation handling inside BoW** (still Bag of Words): mark tokens after a negation up to the next punctuation (`not good` → `not NEG_good`), the classic method of Das & Chen (2001) and Pang et al. (2002). Ablated, not assumed.
5. **Preprocessing ablation**: each choice (lower-casing, token pattern, negation marking, `binary=True`, `min_df`) evaluated with a fixed Naive Bayes, reported as the single val score **and** as repeated stratified 5-fold CV on train+val (mean ± std) to show how much of the difference is noise. The test set is never touched. The winning configuration becomes the shared BoW for NB, LR and SVM. Plain word counts stay the main representation; a variant (e.g. `binary=True`) replaces it only if the evidence is clear. Bigrams / TF-IDF appear only as labelled extras (professor's BoW rule).  
   **Brief compliance (req. 8, 10):** the model hyperparameters (α for NB, `C` for LR/SVM) are still tuned on the **validation set** by validation accuracy, exactly as required. CV is used only as extra evidence for preprocessing choices, never instead of the required validation tuning.
6. **Descriptive statistics with inference**: length distributions with Mann–Whitney U; **discriminative words via log-odds ratio with informative Dirichlet prior** (Monroe et al. 2008) instead of raw top-N counts (raw top words are `the`, `phone` in both classes); Zipf plot and hapax ratio (57 % of train vocab appears once); val/test OOV rate against train vocab (motivates `<UNK>` for the LSTM and the 165-padding discussion); punctuation and negation rates per class.
7. **Leakage-proof design**: preprocessing wrapped in an sklearn `Pipeline` so the vectorizer is always fit inside the training fold; one shared `make_vectorizer()` in `src/` so teammates cannot drift.
8. **Honest limits**: 1,000 sentences, one domain (cell-phone accessories), sarcasm, near-duplicates; these feed the final report.

### Track A — Naive Bayes  (`02_naive_bayes.ipynb`) · Parashqevi Klimi

| # | Requirement | Notes / tips |
|---|---|---|
| 4 | Bag of Words | Same `CountVectorizer` settings as notebook 01, fit on train only. |
| 9–10 | `MultinomialNB`, tune α | e.g. `[0.01, 0.1, 0.5, 1, 2, 5, 10]`. Plot val accuracy vs α. |
| 11 | Final model | Concatenate train+val, **refit `CountVectorizer`**, train with best α. |
| 12–13 | Test evaluation | Confusion matrix + `classification_report`. Interpret precision/recall/F1. |
| 14–15 | SHAP on a **false positive** | Show actual label, predicted label, predicted probability. SHAP **waterfall + force** plot. LIME optional (slide 83). |
| 16 | ROC + AUC | Interpret. |
| — | `save_results("naive_bayes", ...)` | |

### Track A — Logistic Regression  (`03_logreg.ipynb`) · Parashqevi Klimi

| # | Requirement | Notes / tips |
|---|---|---|
| 17 | Logistic Regression | **Same BoW (`CountVectorizer`) pipeline** & splits. Tune `C` (e.g. `[0.01, 0.1, 1, 10, 100]`), maybe `penalty`. |
| 17 | Full procedure | val tuning → refit on train+val → test confusion matrix, report, ROC/AUC, SHAP (`shap.LinearExplainer`) on a false positive. |
| — | `save_results("logistic_regression", ...)` | |

### Track B — SVM + LSTM  (`04_svm.ipynb`, `05_lstm.ipynb`) · Xhoi Ikonomi

| # | Requirement | Notes / tips |
|---|---|---|
| 17 | SVM | `LinearSVC` or `SVC(kernel="linear")`. Tune `C`. For ROC use `decision_function` scores; for probabilities use `CalibratedClassifierCV` or `SVC(probability=True)`. |
| 17 | Full procedure | val tuning → refit on train+val → test confusion matrix, report, ROC/AUC, SHAP (`shap.LinearExplainer`) on a false positive. |
| — | `save_results("svm", ...)` | |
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

### Track C — BERT + final report  (`06_bert.ipynb`, `07_final_report.ipynb`) · Fabian Lika

| # | Requirement | Notes / tips |
|---|---|---|
| B1 | Load pretrained BERT + tokenizer | `bert-base-uncased` (or `distilbert-base-uncased` if slow — justify). |
| B2 | Prepare data, binary head, fine-tune | `AutoModelForSequenceClassification(num_labels=2)`. max_len ~64 is enough here (check token length distribution). |
| B3 | Own training strategy | lr 2e-5…5e-5, 2–4 epochs, batch 16, weight decay, warmup; keep best epoch by val loss. Plot curves. |
| B4 | Evaluate on **same test set** | `save_results("bert", ...)`. Compare with all others. |
| 17 | Compare 3 classical models | Table + combined ROC. Discuss *why* NB may win on tiny data. |
| — | `07_final_report.ipynb` | Abstract (≤ ½ A4, only real results!), intro, methodology, combined results table from `load_all_results()`, combined ROC of all 5 models, discussion, **limitations & improvements**, conclusion. |

## 2. Dependencies between tracks

```
src/data.py + data/splits/  (DONE)
        │
        ├── Track B 01_data_preprocessing ──► cleaning + BoW settings (by Thu 3 Dec) ──► NB, LR, SVM use the same settings
        ├── Track B LSTM and Track C BERT (independent, can start day 1)
        └── all save_results(...) ──► 07_final_report (Track C assembles)
```

No one is blocked: splits are already frozen. Track A can start NB/LR with a provisional `CountVectorizer()` (lecture default) and switch to the final settings once notebook 01 fixes them.

## 3. Timeline (today = Tue 1 Dec)

| Date | Milestone |
|---|---|
| Tue 1 – Wed 2 Dec | Everyone claims a track in `TASKS.md`, sets up env, reads slides 71–111. |
| Thu 3 – Sun 6 Dec | Implementation. Push WIP to your branch daily. |
| **Sun 6 Dec** | Checkpoint call: each person shows results; agree on figures style. |
| Mon 7 – Tue 8 Dec | Finish evaluation + interpretation; `save_results` for every model; merge to `main`. |
| Wed 9 Dec | `07_final_report`: abstract, comparison, limitations. Everyone reviews. |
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
- Suggested order: B (data and preprocessing) → A (NB → LR) → B (SVM → LSTM) → C (BERT → final comparison, limitations, conclusion).

## 6. Limitations to discuss (collect ideas here)

- Very small dataset (1,000 sentences, 150 test) → high variance of metrics; one wrong prediction = 0.67 % accuracy.
- Single split; could use k-fold CV for more robust tuning.
- BoW ignores word order & negation ("not good"). Possible improvements (bigrams, TF-IDF) go in the *discussion* or as labelled extra experiments; the main classical models stay BoW (professor's rule).
- LSTM trained from scratch with 700 examples → overfitting; pretrained embeddings (GloVe) would help.
- Sequence length 165 ≫ real sentence length → mostly padding.
- Domain: cell-phone accessories only; sarcasm is hard for all models.
