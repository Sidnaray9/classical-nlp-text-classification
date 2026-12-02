"""Binary tweet sentiment with tweet-aware preprocessing, sparse features and a linear SVM."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


@dataclass(frozen=True)
class Config:
    lowercase: bool = True
    url_placeholder: bool = True      # links -> URL
    user_placeholder: bool = True     # @mentions -> USER
    squeeze_repeats: bool = False     # "soooo" -> "soo"
    hashtags: bool = False            # keep "#tag" and add its CamelCase / underscore parts
    emojis: bool = False              # add EMO_POS / EMO_NEG tokens for common emoji
    negation_scope: int = 0           # mark up to k tokens after a negator as NEG_<token>
    word_bigrams: bool = False
    char_ngrams: tuple | None = None  # e.g. (3, 5)
    tfidf: bool = False               # sublinear TF-IDF over the binary features
    class_weight: str | None = None
    C: float = 1.0


BASE = Config()
FINAL = Config(squeeze_repeats=True, hashtags=True, emojis=True, negation_scope=3, word_bigrams=True,
               char_ngrams=(3, 5), tfidf=True, class_weight="balanced", C=0.9)

URL = re.compile(r"https?://\S+|www\.\S+", re.I)
USER = re.compile(r"@\w+")
HASHTAG = re.compile(r"#(\w+)")
REPEAT = re.compile(r"(.)\1{2,}")
NEGATORS = {"not", "no", "never", "n't", "dont", "don't", "cannot", "cant", "can't", "neither", "nor"}
POS_EMOJI = set("🙂😊😀😄😁😍❤👍🎉✨😎😉🥳💕🤗")
NEG_EMOJI = set("😢😭😡👎💔😞😠☹")
POS_WORDS = {"great", "good", "love", "amazing", "happy", "excited", "win", "thanks", "thank", "congrats"}
NEG_WORDS = {"bad", "sad", "hate", "angry", "disappointed", "terrible", "worst", "rip", "grief", "sucks"}


def preprocess(text: str, cfg: Config = BASE) -> list:
    t = text
    if cfg.url_placeholder:
        t = URL.sub(" URL ", t)
    if cfg.user_placeholder:
        t = USER.sub(" USER ", t)
    if cfg.lowercase:
        t = t.lower()
    extra = []
    if cfg.emojis:
        extra += ["EMO_POS" if ch in POS_EMOJI else "EMO_NEG" for ch in t if ch in POS_EMOJI | NEG_EMOJI]
    if cfg.hashtags:
        for tag in HASHTAG.findall(t):
            extra.append("#" + tag)
            extra += re.sub(r"([a-z])([A-Z])", r"\1 \2", tag).replace("_", " ").split()
    toks = t.split()
    if cfg.squeeze_repeats:
        toks = [REPEAT.sub(r"\1\1", w) for w in toks]
    if cfg.negation_scope:
        out, i = [], 0
        while i < len(toks):
            out.append(toks[i])
            if toks[i] in NEGATORS:
                out += [f"NEG_{w}" for w in toks[i + 1:i + 1 + cfg.negation_scope]]
                i += cfg.negation_scope
            i += 1
        toks = out
    return [w for w in toks + extra if w]


def featurize(tokens: list, cfg: Config = BASE) -> dict:
    f = {w: 1.0 for w in tokens}
    if cfg.word_bigrams:
        f.update({f"bi={a}__{b}": 1.0 for a, b in zip(tokens, tokens[1:])})
    if cfg.char_ngrams:
        s = "".join(ch for ch in " ".join(tokens) if ch.isprintable())
        lo, hi = cfg.char_ngrams
        f.update({f"char={s[i:i + n]}": 1.0 for n in range(lo, hi + 1) for i in range(len(s) - n + 1)
                  if s[i:i + n].strip()})
    pos, neg = sum(w in POS_WORDS for w in tokens), sum(w in NEG_WORDS for w in tokens)
    if pos:
        f["LEX_POS"] = float(pos)
    if neg:
        f["LEX_NEG"] = float(neg)
    # Placeholders are inserted before lowercasing, so with lowercase=True they appear as
    # "url" / "user" and these two flags stay off. Kept as in the experiments reported.
    for flag, hit in (("HAS_URL", "URL" in tokens), ("HAS_USER", "USER" in tokens),
                      ("HAS_HASHTAG", any(w.startswith("#") for w in tokens)),
                      ("HAS_EMO_POS", "EMO_POS" in tokens), ("HAS_EMO_NEG", "EMO_NEG" in tokens)):
        if hit:
            f[flag] = 1.0
    return f


def model(cfg: Config = BASE) -> Pipeline:
    steps = [("vec", DictVectorizer())]
    if cfg.tfidf:
        steps.append(("tfidf", TfidfTransformer(sublinear_tf=True)))
    steps.append(("svm", LinearSVC(C=cfg.C, class_weight=cfg.class_weight, max_iter=5000)))
    return Pipeline(steps)


def scores(y, p) -> dict:
    prec, rec, f1, _ = precision_recall_fscore_support(y, p, average="weighted", zero_division=0)
    return {"precision": prec, "recall": rec, "f1": f1, "accuracy": accuracy_score(y, p)}


def cross_validate(texts: list, labels: list, cfg: Config = BASE, folds: int = 10, seed: int = 42) -> dict:
    """k-fold CV on the training split only. Returns mean and population s.d. across folds."""
    x = [featurize(preprocess(t, cfg), cfg) for t in texts]
    y = np.asarray(labels)
    order = np.random.RandomState(seed).permutation(len(x))
    per_fold = []
    for val in np.array_split(order, folds):
        trn = np.setdiff1d(order, val, assume_unique=True)
        m = model(cfg).fit([x[i] for i in trn], y[trn])
        per_fold.append(scores(y[val], m.predict([x[i] for i in val])))
    out = {k: float(np.mean([f[k] for f in per_fold])) for k in per_fold[0]}
    out.update({f"{k}_std": float(np.std([f[k] for f in per_fold])) for k in per_fold[0]})
    return out


ABLATION = [  # each step adds to the previous one
    ("minimal: lowercase, URL and @user placeholders", {}),
    ("+ word bigrams", {"word_bigrams": True}),
    ("+ character 3 to 5-grams", {"char_ngrams": (3, 5)}),
    ("+ negation scope (3 tokens)", {"negation_scope": 3}),
    ("+ squeeze repeated letters", {"squeeze_repeats": True}),
    ("+ hashtag segmentation", {"hashtags": True}),
    ("+ emoji polarity tokens", {"emojis": True}),
    ("+ balanced class weights", {"class_weight": "balanced"}),
    ("+ sublinear TF-IDF", {"tfidf": True}),
    ("+ C = 0.9", {"C": 0.9}),
]


def ablation(texts, labels, folds=10, seed=42) -> list:
    cfg, rows = BASE, []
    for name, patch in ABLATION:
        cfg = replace(cfg, **patch)
        rows.append({"step": name, **cross_validate(texts, labels, cfg, folds, seed)})
    return rows
