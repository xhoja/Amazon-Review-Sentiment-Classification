"""Shared text preprocessing for every classical model (NB, LR, SVM) and the LSTM.

Why this module exists
----------------------
The lecture pipeline (Lecture 4, slides 74 and 76) removes HTML tags with one regex
and uses ``CountVectorizer()`` with its defaults. Measured on our data, those defaults
throw away sentiment cues:

* the default token pattern ``\\b\\w\\w+\\b`` turns "Don't buy it, I hate it!!" into
  ['don', 'buy', 'it', 'hate', 'it']: the negation and the "!" are gone;
* sklearn's English stop-word list contains every negation word (not, no, never, ...),
  while 79 % of the sentences with a negation are negative;
* 31 sentence boundaries have no space ("reception.A"), fusing two words into one token;
* one row contains the HTML entity "&amp;", which the tag regex does not touch.

Everything here is deterministic and has no learned state, so it can be applied to
any split without leakage. Learned state (the vocabulary) lives only inside
``CountVectorizer``, which must be fit on the training data only.

Usage
-----
    from src.preprocess import make_vectorizer
    vec = make_vectorizer()                 # shared configuration (see SHARED_CONFIG)
    X_train = vec.fit_transform(train["text"])
    X_val = vec.transform(val["text"])

    make_vectorizer("lecture")              # baseline from slide 76, for comparison
    make_vectorizer(negation=True)          # override single options for ablations
"""

from __future__ import annotations

import html
import re
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

# ---------------------------------------------------------------------------
# 1. Cleaning (string -> string)
# ---------------------------------------------------------------------------

HTML_TAG = re.compile(r"<[^>]+>")
# Entity-shaped strings: &name; or &#123; / &#x1F; . Note "AT&T;" matches the SHAPE (&T;),
# but html.unescape leaves it alone because &T; is not a defined entity. To test whether
# real entities remain, compare a text with html.unescape(text), not with this regex.
HTML_ENTITY = re.compile(r"&(?:[a-zA-Z]+|#\d+|#x[0-9a-fA-F]+);")
# Sentence punctuation glued to the next sentence: "reception.A" -> "reception. A".
# Lower-case letter or digit before, capital after, so abbreviations such as "U.S." or
# "e.g." are not split (none occur in this dataset, verified on 2 Dec).
MISSING_SPACE = re.compile(r"(?<=[a-z0-9])([.!?]+)(?=[A-Z])")
WHITESPACE = re.compile(r"\s+")


def remove_html_tags(text: str) -> str:
    """Replace every HTML tag with a space (same regex as Lecture 4, slide 74)."""
    return HTML_TAG.sub(" ", text)


def unescape_entities(text: str) -> str:
    """Decode HTML entities such as '&amp;' -> '&'. Unknown names are left unchanged."""
    return html.unescape(text)


def fix_missing_space(text: str) -> str:
    """Insert a space after sentence punctuation that is glued to the next sentence."""
    return MISSING_SPACE.sub(r"\1 ", text)


def collapse_whitespace(text: str) -> str:
    return WHITESPACE.sub(" ", text).strip()


# Order matters: tags first (they may sit between punctuation and the next word),
# whitespace last (every other rule may introduce extra spaces).
CLEANING_STEPS: list[tuple[str, Callable[[str], str]]] = [
    ("remove_html_tags", remove_html_tags),
    ("unescape_entities", unescape_entities),
    ("fix_missing_space", fix_missing_space),
    ("collapse_whitespace", collapse_whitespace),
]


def clean_text(text: str) -> str:
    """Apply every cleaning step in order. No lower-casing: that is the tokenizer's job,
    and BERT's own tokenizer needs the original casing decision."""
    for _, step in CLEANING_STEPS:
        text = step(text)
    return text


def cleaning_report(texts: Iterable[str]) -> pd.DataFrame:
    """How many sentences each cleaning step changes, applied in pipeline order.

    Each step is measured on the output of the previous steps, so the counts show
    exactly what that step contributes.
    """
    current = list(texts)
    rows = []
    for name, step in CLEANING_STEPS:
        after = [step(t) for t in current]
        changed = sum(a != b for a, b in zip(current, after))
        rows.append({"step": name, "sentences_changed": changed})
        current = after
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. Tokenisation (string -> list of tokens)
# ---------------------------------------------------------------------------

# Penn Treebank-style handling of "n't": "don't" -> "do", "n't"; "can't" -> "ca", "n't".
# Splitting it off pools the negation signal of every verb (don't, isn't, wasn't, ...)
# into ONE feature, which matters with only 700 training sentences.
TOKEN = re.compile(
    r"""
      (?<![a-z0-9])[:;]-?[()]        # emoticons  :)  :-(   (not glued to a word: "note:("
    | (?<![a-z0-9])[:;]-?[dp](?![a-z]) # emoticons  :D  ;p    (but not "note:does")
    | n't                      # negation clitic, split off from its verb
    | '(?:s|m|re|ve|ll|d)\b    # other clitics: 's 'm 're 've 'll 'd
    | [a-z0-9]+(?:-[a-z0-9]+)* # words and numbers, hyphenated words kept whole
    | [.,;:!?]                 # punctuation (used as negation-scope boundaries)
    """,
    re.VERBOSE,
)
NT_SPLIT = re.compile(r"(?<=[a-z])n't\b")
IRREGULAR_NT = {"won't": "wo n't", "can't": "ca n't"}  # Penn Treebank conventions

NEGATIONS = frozenset(
    {"not", "no", "never", "n't", "nothing", "nobody", "none", "nor", "neither",
     "nowhere", "cannot", "without"}
)
SCOPE_END = frozenset(".,;:!?")
PUNCT = frozenset(".,;:!?")


def tokenize(text: str, lowercase: bool = True) -> list[str]:
    """Split text into words, clitics, emoticons and punctuation.

    >>> tokenize("Don't buy it, I hate it!! :(")
    ['do', "n't", 'buy', 'it', ',', 'i', 'hate', 'it', '!', '!', ':(']
    """
    if lowercase:
        text = text.lower()
    for word, split in IRREGULAR_NT.items():
        text = text.replace(word, split)
    text = NT_SPLIT.sub(" n't", text)
    return TOKEN.findall(text)


def mark_negation(tokens: Sequence[str]) -> list[str]:
    """Prefix 'NEG_' to every word between a negation and the next punctuation mark.

    Das & Chen (2001); Pang, Lee & Vaithyanathan (2002). This keeps the representation
    a Bag of Words (still counts of tokens) but lets 'good' and 'not ... good' become
    different features.

    >>> mark_negation(["not", "good", "at", "all", ",", "but", "cheap"])
    ['not', 'NEG_good', 'NEG_at', 'NEG_all', ',', 'but', 'cheap']
    """
    out, in_scope = [], False
    for tok in tokens:
        if tok in SCOPE_END:
            in_scope = False
            out.append(tok)
        elif tok in NEGATIONS:
            in_scope = True
            out.append(tok)
        else:
            out.append("NEG_" + tok if in_scope else tok)
    return out


class SentimentAnalyzer:
    """Callable analyzer for ``CountVectorizer(analyzer=...)``.

    A class (not a lambda) so it can be pickled: needed for ``n_jobs`` in
    cross-validation and for saving fitted pipelines.

    Parameters
    ----------
    lowercase : lower-case before tokenising.
    negation : apply ``mark_negation``.
    keep_punct : punctuation tokens kept as features after negation scoping.
        Default keeps '!' and '?' (class-skewed: '!' appears in 78 positive vs 37
        negative sentences); '.', ',' etc. are only used as scope boundaries.
    min_token_len : drop shorter tokens (the lecture default is effectively 2; we keep 1
        so 'i', 'a' and emoticon-free single letters stay unless the ablation says no).
    ngram_range : word n-grams built here, because CountVectorizer ignores its own
        ``ngram_range`` when ``analyzer`` is a callable. (1, 1) = pure Bag of Words.
    """

    def __init__(self, lowercase: bool = True, negation: bool = False,
                 keep_punct: Sequence[str] = ("!", "?"), min_token_len: int = 1,
                 ngram_range: tuple[int, int] = (1, 1)):
        self.lowercase = lowercase
        self.negation = negation
        self.keep_punct = tuple(keep_punct)
        self.min_token_len = min_token_len
        self.ngram_range = tuple(ngram_range)

    def __call__(self, text: str) -> list[str]:
        tokens = tokenize(text, lowercase=self.lowercase)
        if self.negation:
            tokens = mark_negation(tokens)
        keep = set(self.keep_punct)
        tokens = [
            t for t in tokens
            if (t in keep) or (t not in PUNCT and len(t.removeprefix("NEG_")) >= self.min_token_len)
        ]
        lo, hi = self.ngram_range
        if (lo, hi) == (1, 1):
            return tokens
        grams = []
        for n in range(lo, hi + 1):
            grams += [" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
        return grams

    def __repr__(self) -> str:
        return (f"SentimentAnalyzer(lowercase={self.lowercase}, negation={self.negation}, "
                f"keep_punct={self.keep_punct}, min_token_len={self.min_token_len}, "
                f"ngram_range={self.ngram_range})")


# ---------------------------------------------------------------------------
# 3. Shared vectorizer
# ---------------------------------------------------------------------------

# Chosen by the ablation in notebooks/01_data_preprocessing.ipynb (sections 11 and 13):
# sentiment-aware tokenizer + negation marking, raw counts, no stop-word removal. It never
# lowered mean CV accuracy for NB, LR or SVM and clearly helped the SVM.
# Teammates: always call make_vectorizer(), never hard-code settings.
SHARED_CONFIG: dict = {
    "lowercase": True,
    "negation": True,
    "keep_punct": ("!", "?"),
    "min_token_len": 1,
    "ngram_range": (1, 1),
    "binary": False,
    "min_df": 1,
}

_ANALYZER_KEYS = {"lowercase", "negation", "keep_punct", "min_token_len", "ngram_range"}
_VECTORIZER_KEYS = {"binary", "min_df", "max_df", "max_features"}


def make_vectorizer(config: str | dict = "shared", **overrides) -> CountVectorizer:
    """Return an unfitted Bag of Words ``CountVectorizer``.

    config : "shared" (SHARED_CONFIG), "lecture" (plain ``CountVectorizer()`` exactly as
        on slide 76), or a dict of options.
    overrides : single options to change, e.g. ``make_vectorizer(negation=True)``.
    """
    if config == "lecture":
        if overrides:
            raise ValueError("The 'lecture' baseline takes no overrides; use a dict config.")
        return CountVectorizer()
    opts = dict(SHARED_CONFIG if config == "shared" else config)
    opts.update(overrides)
    unknown = set(opts) - _ANALYZER_KEYS - _VECTORIZER_KEYS
    if unknown:
        raise ValueError(f"Unknown options: {sorted(unknown)}")
    analyzer = SentimentAnalyzer(**{k: v for k, v in opts.items() if k in _ANALYZER_KEYS})
    return CountVectorizer(analyzer=analyzer,
                           **{k: v for k, v in opts.items() if k in _VECTORIZER_KEYS})


# ---------------------------------------------------------------------------
# 4. Evaluating preprocessing choices (ablation helpers)
# ---------------------------------------------------------------------------

def val_score(vectorizer, model, train: pd.DataFrame, val: pd.DataFrame) -> float:
    """Validation accuracy: fit vectorizer + model on train, score on val (the brief's
    required protocol, req. 8 and 10)."""
    from sklearn.base import clone
    from sklearn.pipeline import make_pipeline
    pipe = make_pipeline(clone(vectorizer), clone(model)).fit(train["text"], train["label"])
    return float(pipe.score(val["text"], val["label"]))


def cv_score(vectorizer, model, texts, labels, n_splits: int = 5, n_repeats: int = 10,
             seed: int = 42) -> tuple[float, float]:
    """Mean and std accuracy over repeated stratified k-fold CV.

    The vectorizer sits inside the Pipeline, so its vocabulary is re-learned on each
    training fold: no leakage from the held-out fold. Use on train+val only; never
    include the test set.
    """
    from sklearn.base import clone
    from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    pipe = make_pipeline(clone(vectorizer), clone(model))
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    scores = cross_val_score(pipe, list(texts), np.asarray(labels), cv=cv, scoring="accuracy")
    return float(scores.mean()), float(scores.std())


def ablation_table(configs: dict, model, train: pd.DataFrame, val: pd.DataFrame,
                   **cv_kwargs) -> pd.DataFrame:
    """One row per named vectorizer: vocab size, val accuracy, CV mean ± std on train+val.

    configs : {"name": vectorizer, ...}, e.g. {"lecture": make_vectorizer("lecture"),
              "negation": make_vectorizer(negation=True)}
    """
    from sklearn.base import clone
    both = pd.concat([train, val], ignore_index=True)
    rows = []
    for name, vec in configs.items():
        vocab = len(clone(vec).fit(train["text"]).vocabulary_)
        mean, std = cv_score(vec, model, both["text"], both["label"], **cv_kwargs)
        rows.append({"config": name, "vocab_size": vocab,
                     "val_acc": val_score(vec, model, train, val),
                     "cv_mean": mean, "cv_std": std})
    return pd.DataFrame(rows).set_index("config")
