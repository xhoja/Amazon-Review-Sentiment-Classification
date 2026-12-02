"""Tests for src/preprocess.py. Run from the repo root:  python -m pytest -q"""

import pickle
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocess import (  # noqa: E402
    SentimentAnalyzer, clean_text, cleaning_report, make_vectorizer, mark_negation, tokenize,
)


# --- cleaning ---------------------------------------------------------------

@pytest.mark.parametrize("raw, expected", [
    ("Great movie<br>Excellent acting", "Great movie Excellent acting"),      # slide 74 example
    ("<p><strong>Works</strong> great</p>", "Works great"),
    ("feels &amp; looks cheap", "feels & looks cheap"),                       # entity in our data
    ("Cingular/AT&T; and", "Cingular/AT&T; and"),                             # not an entity
    ("great reception.A little expensive", "great reception. A little expensive"),
    ("1 star.I will", "1 star. I will"),
    ("tone..Overall good", "tone.. Overall good"),
    ("be?The end", "be? The end"),
    ("Made in the U.S. by them", "Made in the U.S. by them"),                 # abbreviation kept
    ("  too   many spaces ", "too many spaces"),
])
def test_clean_text(raw, expected):
    assert clean_text(raw) == expected


def test_clean_text_is_idempotent():
    s = "<i>Bad</i> phone.Do &amp; not buy"
    assert clean_text(clean_text(s)) == clean_text(s)


def test_cleaning_report_counts_each_step():
    rep = cleaning_report(["<b>a</b>", "x &amp; y", "end.Next", "plain"]).set_index("step")
    assert rep.loc["remove_html_tags", "sentences_changed"] == 1
    assert rep.loc["unescape_entities", "sentences_changed"] == 1
    assert rep.loc["fix_missing_space", "sentences_changed"] == 1


# --- tokenisation -------------------------------------------------------------

def test_tokenize_keeps_negation_and_punctuation():
    assert tokenize("Don't buy it, I hate it!! :(") == [
        "do", "n't", "buy", "it", ",", "i", "hate", "it", "!", "!", ":("]


@pytest.mark.parametrize("text, expected", [
    ("won't", ["wo", "n't"]),
    ("can't", ["ca", "n't"]),
    ("isn't", ["is", "n't"]),
    ("it's", ["it", "'s"]),
    ("I've", ["i", "'ve"]),
    ("hands-free", ["hands-free"]),
    ("note:does", ["note", ":", "does"]),   # not an emoticon
    ("nice :-)Oh", ["nice", ":-)", "oh"]),  # real emoticon from the data
])
def test_tokenize_cases(text, expected):
    assert tokenize(text) == expected


# --- negation marking ---------------------------------------------------------

def test_mark_negation_scope_ends_at_punctuation():
    toks = tokenize("Not good at all, but cheap.")
    assert mark_negation(toks) == [
        "not", "NEG_good", "NEG_at", "NEG_all", ",", "but", "cheap", "."]


def test_mark_negation_with_clitic():
    assert mark_negation(tokenize("doesn't work")) == ["does", "n't", "NEG_work"]


# --- analyzer and vectorizer --------------------------------------------------

def test_analyzer_drops_scope_punctuation_keeps_exclamation():
    a = SentimentAnalyzer(negation=True)
    assert a("Not good, really!") == ["not", "NEG_good", "really", "!"]


def test_analyzer_bigrams():
    a = SentimentAnalyzer(ngram_range=(1, 2))
    assert a("very good phone") == ["very", "good", "phone", "very good", "good phone"]


def test_analyzer_is_picklable():
    a = SentimentAnalyzer(negation=True)
    assert pickle.loads(pickle.dumps(a))("not ok") == a("not ok")


def test_lecture_baseline_is_plain_countvectorizer():
    vec = make_vectorizer("lecture")
    assert vec.get_params()["analyzer"] == "word"
    assert vec.build_analyzer()("Don't buy it!") == ["don", "buy", "it"]


def test_shared_vectorizer_is_bag_of_words_counts():
    vec = make_vectorizer().fit(["good good phone", "bad phone !"])
    X = vec.transform(["good good good !"]).toarray()[0]
    vocab = vec.vocabulary_
    assert X[vocab["good"]] == 3 and X[vocab["!"]] == 1


def test_vectorizer_overrides_and_unknown_option():
    assert make_vectorizer(binary=True).binary is True
    with pytest.raises(ValueError):
        make_vectorizer(stop_words="english")
