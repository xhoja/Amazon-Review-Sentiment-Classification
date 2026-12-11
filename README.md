# Amazon Review Sentiment Classification

Course: Natural Language Processing (Prof. Nikolin Prenga), First Project, December 2026

**Team:**

| Member | Part | Notebooks |
|---|---|---|
| Xhoi Ikonomi | Data preparation, SVM, LSTM | `01_data_preprocessing`, `04_svm`, `05_lstm` |
| Parashqevi Klimi | Naive Bayes, Logistic Regression | `02_naive_bayes`, `03_logreg` |
| Fabjan Lika | BERT, comparison of all models, final report notebook | `06_bert`, `07_final_report` |

**Task:** predict whether a sentence from an Amazon product review is positive (1) or negative (0).
We compare three classical models on Bag of Words (Naive Bayes, Logistic Regression, SVM) with
an LSTM trained from scratch and a fine tuned BERT, all on the same frozen train, validation and test split.

---

## Contents of this folder

```
├── README.md                    this file
├── presentation/
│   └── Amazon_Review_Sentiment_Classification.pdf   slides used in the presentation
├── report/
│   ├── report.pdf               written project report
│   └── report.tex               LaTeX source of the report
├── data/
│   ├── Amazon_Dataset.csv       the dataset (1,000 sentences, columns text, label)
│   └── splits/                  frozen train.csv (700), val.csv (150), test.csv (150)
├── notebooks/                   all experiments, saved WITH their outputs
│   ├── 01_data_preprocessing.ipynb
│   ├── 02_naive_bayes.ipynb
│   ├── 03_logreg.ipynb
│   ├── 04_svm.ipynb
│   ├── 05_lstm.ipynb
│   ├── 06_bert.ipynb
│   └── 07_final_report.ipynb    comparison of all five models
├── src/                         shared code used by every notebook
│   ├── data.py                  load_splits(): loads the frozen split
│   ├── preprocess.py            HTML cleaning, tokenizer with negation marking, CountVectorizer settings
│   └── results.py               save_results() and load_all_results()
├── results/
│   ├── *.json                   test metrics and chosen hyperparameters per model
│   ├── *_test_preds.csv         test set predictions and probabilities per model
│   └── figures/                 every figure shown in the notebooks, report and slides
├── tests/test_preprocess.py     unit tests for the preprocessing code
├── docs/First_project.pdf       the project assignment
├── PLAN.md, TASKS.md            our planning documents (requirements to tasks, who did what)
└── requirements.txt
```

## Quick look without installing anything

1. **Report:** open `report/report.pdf`.
2. **Presentation:** open `presentation/Amazon_Review_Sentiment_Classification.pdf`. The PDF is 52 MB, too large
   for an email attachment, so the emailed submission leaves it out and shares it as a OneDrive link instead.
3. **Notebooks:** every notebook is saved fully executed, so all tables, figures and printed results
   are visible by just opening it in Jupyter, VS Code, or on GitHub. No run is needed to read them.

## Results on the test set (150 sentences, never used for tuning)

| Model | Representation | Accuracy | ROC AUC |
|---|---|---|---|
| Naive Bayes (alpha 1.5) | Bag of Words | 82.0 % | 0.892 |
| Logistic Regression (C 1) | Bag of Words | 84.7 % | 0.913 |
| SVM, linear kernel (C 3) | Bag of Words | 83.3 % | 0.909 |
| BiLSTM from scratch | token ids | 76.0 % | 0.821 |
| BiLSTM with GloVe (extra experiment) | token ids | 80.0 % | 0.869 |
| BERT (bert-base-uncased, fine tuned) | WordPiece | **94.0 %** | **0.972** |

The numbers are read from `results/*.json`; notebook 07 builds the full comparison and the significance tests.

---

## How to run the project

### 1. Requirements

- Python 3.10 or newer (we used Python 3.13 on macOS).
- About 3 GB of free disk space for the libraries and the downloaded pretrained weights.
- An internet connection the first time notebooks 05 and 06 run: they download GloVe vectors
  and `bert-base-uncased` from Hugging Face (cached afterwards).
- A GPU is optional. Notebook 06 picks CUDA, then Apple Silicon (`mps`), then CPU automatically.

### 2. Install

Open a terminal inside this folder and run:

```bash
python3 -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Open the notebooks

```bash
jupyter lab
```

Then open the `notebooks/` folder and run each notebook top to bottom (Run, Run All Cells).
Recommended order:

| Order | Notebook | What it does |
|---|---|---|
| 1 | `01_data_preprocessing` | dataset analysis, HTML cleaning, class balance, Bag of Words, preprocessing ablation, split |
| 2 | `02_naive_bayes` | Multinomial Naive Bayes, alpha tuning, test evaluation, SHAP |
| 3 | `03_logreg` | Logistic Regression, C tuning, test evaluation, SHAP |
| 4 | `04_svm` | linear SVM, C tuning, Platt scaling, test evaluation, SHAP, classical comparison |
| 5 | `05_lstm` | LSTM from scratch, 10 seed ablation, final model, GloVe extra |
| 6 | `06_bert` | BERT fine tuning, 18 tuning runs, test evaluation |
| 7 | `07_final_report` | compares all models from `results/`, ROC curves, McNemar tests |

Notebooks 02 to 06 are independent of each other: each one loads the frozen split through
`src/data.py`, so any of them can be run alone. Notebook 07 trains nothing: it reads the saved predictions in `results/`.
The classical notebooks finish in a few minutes on a laptop CPU; 05 and 06 are the slowest
because they train many neural networks (a GPU or Apple Silicon helps).

### 4. Run the unit tests (optional)

```bash
python -m pytest -q
```

---

## Notes on the method

- **Dataset:** `data/Amazon_Dataset.csv`, the Amazon part of the UCI Sentiment Labelled Sentences
  dataset (Kotzias et al., 2015). 1,000 sentences, 500 negative and 500 positive. 100 rows contain
  injected HTML tags, which are removed in `src/data.py` (raw text kept in column `text_raw`).
- **Split:** stratified 70 / 15 / 15 with `random_state=42`, created once and saved to `data/splits/`.
  All five models use exactly these files, so the comparison is fair. The split is not regenerated
  when the notebooks run.
- **Bag of Words:** Naive Bayes, Logistic Regression and SVM all use `CountVectorizer` (raw counts)
  with the same settings from `src/preprocess.py`. The vectorizer is fitted on train while tuning
  and refitted on train plus validation for the final model. The LSTM and BERT use sequences of
  token ids, as the assignment asks.
- **Test set:** used only once per model, for the final evaluation. All tuning uses the validation set
  or cross validation on the training data.
- **Reproducibility:** random seeds are fixed in every notebook; results may differ slightly in the
  last digit on other hardware for the neural models (05, 06).
