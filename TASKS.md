# Pick Your Track

Write your name next to **one** track, commit, and push (or tell the group chat and someone updates it).
First come, first served. Details per requirement are in [`PLAN.md`](PLAN.md).

| Track | Scope | Notebook(s) | Load | **Claimed by** |
|---|---|---|---|---|
| **A** | Dataset intro, HTML cleaning, class balance, EDA, Bag of Words, split explanation, **Naive Bayes** (α tuning, final model, confusion matrix, SHAP on a false positive, ROC/AUC) — reqs 1–16 | `01_data_eda_naive_bayes.ipynb` | Medium · lots of plots & explanation | _______________ |
| **B** | **Logistic Regression + SVM** (full procedure, SHAP, ROC), classical comparison — req 17 · **plus** final report notebook: abstract, combined results, limitations, conclusion | `02_logreg_svm.ipynb`, `05_final_report.ipynb` | Medium · writing-heavy | _______________ |
| **C** | **LSTM** from scratch in PyTorch (vocab, PAD/UNK, len 165, backprop demo, curves, test eval) **+ BERT** fine-tuning (Hugging Face, test eval) | `03_lstm.ipynb`, `04_bert.ipynb` | Medium-High · coding-heavy, needs GPU/MPS or Colab | _______________ |

## Shared responsibilities (everyone)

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
