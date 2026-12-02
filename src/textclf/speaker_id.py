"""Speaker identification as vector-space retrieval.

Each character's first N lines form one document. Held-out documents are matched
to training documents by cosine similarity; the score is the rank of the true
character (1 is perfect) and top-1 accuracy.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfTransformer

EOL = "_eol_"  # line boundary marker; never a feature, but blocks bigrams across lines


def character_documents(df: pd.DataFrame, max_lines: int, speaker_col="Character_name", text_col="Line") -> dict:
    """{character: first max_lines non-empty lines joined with an end-of-line marker}."""
    docs: dict = {}
    for name, line in zip(df[speaker_col], df[text_col]):
        if not isinstance(line, str) or not line.strip():
            continue
        lines = docs.setdefault(name, [])
        if len(lines) < max_lines:
            lines.append(line.strip())
    return {name: f" {EOL} ".join(lines) + f" {EOL}" for name, lines in docs.items()}


# ---------------------------------------------------------------- preprocessing
@lru_cache(maxsize=1)
def _nltk():
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer

    for pkg in ("punkt", "punkt_tab", "stopwords", "wordnet"):
        nltk.download(pkg, quiet=True)
    return nltk.word_tokenize, frozenset(stopwords.words("english")), WordNetLemmatizer()


def _clean_tokens(text: str) -> list:
    tokenize, _, _ = _nltk()
    return tokenize(re.sub(r"[^a-z0-9_']+", " ", text.lower()))


def _keep(tok: str, stop: frozenset) -> bool:
    return tok not in stop and not tok.isnumeric() and (len(tok) > 1 or tok == "i")


def prep_v0(text):
    """Whitespace split only."""
    return text.split()


def prep_v1(text):
    """Lowercase, strip everything except letters, digits, _ and ', NLTK tokenise."""
    return _clean_tokens(text)


def prep_v2(text):
    """v1 plus stopword, number and single-character removal."""
    _, stop, _ = _nltk()
    return [t for t in _clean_tokens(text) if t == EOL or _keep(t, stop)]


def prep_v3(text):
    """v2 plus WordNet lemmatisation (noun, then verb)."""
    _, stop, lem = _nltk()
    return [t if t == EOL else lem.lemmatize(lem.lemmatize(t), pos="v")
            for t in _clean_tokens(text) if t == EOL or _keep(t, stop)]


PRONOUNS = {"i", "you", "he", "she", "we", "they", "me", "him", "her", "us", "them", "my", "your", "yours",
            "his", "hers", "our", "ours", "their", "theirs"}


def prep_v4(text):
    """v2 but pronouns and possessives are kept, since who people talk about may be distinctive."""
    _, stop, _ = _nltk()
    stop = stop - PRONOUNS
    return [t for t in _clean_tokens(text) if t == EOL or _keep(t, stop)]


PREPROCESSORS = {"v0_whitespace": prep_v0, "v1_clean": prep_v1, "v2_stopwords": prep_v2,
                 "v3_lemmatise": prep_v3, "v4_keep_pronouns": prep_v4}


# ---------------------------------------------------------------- features
def features(tokens: list, bigrams: bool) -> dict:
    """Unigram counts, plus bigram counts that do not cross a line boundary."""
    f = Counter(f"u:{t}" for t in tokens if t != EOL)
    if bigrams:
        f.update(f"b:{a} {b}" for a, b in zip(tokens, tokens[1:]) if EOL not in (a, b))
    return dict(f)


@dataclass
class Retriever:
    """Fits the vocabulary (and optionally sublinear TF-IDF) on training documents only."""

    preprocess: str = "v2_stopwords"
    bigrams: bool = False
    tfidf: bool = True

    def _feats(self, docs: dict):
        names = sorted(docs)
        prep = PREPROCESSORS[self.preprocess]
        return names, [features(prep(docs[n]), self.bigrams) for n in names]

    def fit(self, train_docs: dict):
        self.labels, feats = self._feats(train_docs)
        self.vec = DictVectorizer()
        x = self.vec.fit_transform(feats)
        self.tf = TfidfTransformer(norm=None, sublinear_tf=True) if self.tfidf else None
        self.train_matrix = self.tf.fit_transform(x) if self.tf else x
        return self

    def transform(self, docs: dict):
        names, feats = self._feats(docs)
        x = self.vec.transform(feats)
        return names, (self.tf.transform(x) if self.tf else x)

    def similarities(self, docs: dict) -> pd.DataFrame:
        """Cosine similarity, rows = held-out characters, columns = training characters."""
        names, x = self.transform(docs)
        a = _l2(x.toarray())
        b = _l2(self.train_matrix.toarray())
        return pd.DataFrame(a @ b.T, index=names, columns=self.labels)


def _l2(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(n == 0, 1, n)


def evaluate(sim: pd.DataFrame) -> dict:
    """Rank of the true character among all training characters (1 = best), per character and overall."""
    ranks = {}
    for name, row in sim.iterrows():
        order = row.sort_values(ascending=False, kind="stable").index.tolist()
        ranks[name] = order.index(name) + 1 if name in order else len(order)
    r = np.array(list(ranks.values()))
    return {"mean_rank": float(r.mean()), "accuracy": float((r == 1).mean()), "correct": int((r == 1).sum()),
            "n": len(r), "mean_true_similarity": float(np.mean([sim.loc[n, n] for n in ranks if n in sim.columns])),
            "ranks": ranks}


def grid(train_docs: dict, heldout_docs: dict, preprocessors=("v1_clean", "v2_stopwords", "v3_lemmatise",
                                                               "v4_keep_pronouns")) -> pd.DataFrame:
    rows = []
    for p in preprocessors:
        for bigrams in (False, True):
            for tfidf in (False, True):
                r = Retriever(p, bigrams, tfidf).fit(train_docs)
                s = evaluate(r.similarities(heldout_docs))
                rows.append(dict(preprocess=p, bigrams=bigrams, weighting="sublinear tf-idf" if tfidf else "counts",
                                 mean_rank=s["mean_rank"], accuracy=s["accuracy"], correct=s["correct"]))
    return pd.DataFrame(rows).sort_values(["mean_rank", "accuracy"], ascending=[True, False]).reset_index(drop=True)


def neighbours(sim: pd.DataFrame) -> pd.DataFrame:
    """For each held-out character: best match, closest other character, and furthest character."""
    rows = []
    for name, row in sim.iterrows():
        others = row.drop(name, errors="ignore")
        rows.append(dict(character=name, best_match=row.idxmax(), correct=row.idxmax() == name,
                         closest_other=others.idxmax(), closest_other_sim=others.max(),
                         furthest=row.idxmin(), furthest_sim=row.min()))
    return pd.DataFrame(rows)
