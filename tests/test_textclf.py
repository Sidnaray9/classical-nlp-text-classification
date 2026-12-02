"""CPU tests on small synthetic data (the original datasets are not redistributable)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from textclf import sentiment as T  # noqa: E402
from textclf import speaker_id as S  # noqa: E402

VOCAB = {
    "ANNA": "garden roses soil seeds bloom watering spring tulips compost",
    "BEN": "engine gearbox spanner tyres garage oil clutch brakes exhaust",
    "CARA": "violin concert rehearsal orchestra tempo bow strings conductor",
}


def script(lines_per_char, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(lines_per_char):
        for name, words in VOCAB.items():
            w = words.split()
            rows.append((name, "I think the " + " ".join(rng.choice(w, 4)) + " is fine, you know."))
    return pd.DataFrame(rows, columns=["Character_name", "Line"])


def test_documents_respect_line_cap_and_markers():
    docs = S.character_documents(script(10, 0), max_lines=3)
    assert set(docs) == set(VOCAB)
    assert docs["ANNA"].count(S.EOL) == 3


def test_preprocessing_variants():
    text = "The 2 Dogs were RUNNING to me! _eol_ Okay"
    assert S.prep_v0(text)[0] == "The"
    v2 = S.prep_v2(text)
    assert "the" not in v2 and "2" not in v2 and S.EOL in v2 and "running" in v2
    assert "run" in S.prep_v3(text) and "dog" in S.prep_v3(text)
    assert "me" in S.prep_v4(text) and "me" not in v2


def test_bigrams_do_not_cross_line_breaks():
    f = S.features(["a", "b", S.EOL, "c"], bigrams=True)
    assert "b:a b" in f and "b:b c" not in f and f"u:{S.EOL}" not in f


def test_retrieval_identifies_every_speaker():
    train = S.character_documents(script(30, 1), 30)
    held = S.character_documents(script(5, 2), 5)
    sim = S.Retriever("v2_stopwords", bigrams=False, tfidf=True).fit(train).similarities(held)
    res = S.evaluate(sim)
    assert res["mean_rank"] == 1.0 and res["accuracy"] == 1.0
    assert len(S.grid(train, held)) == 16
    assert S.neighbours(sim)["correct"].all()


def test_tweet_preprocessing():
    cfg = T.Config(negation_scope=2, hashtags=True, emojis=True, squeeze_repeats=True)
    toks = T.preprocess("@bob I do not like this sooooo much #NotHappy 😭 http://x.co", cfg)
    assert "user" in toks and "url" in toks and "sooo" not in toks and "soo" in toks   # placeholders, lowercased
    assert "NEG_like" in toks and "NEG_this" in toks and "like" not in toks
    assert "#nothappy" in toks and "EMO_NEG" in toks
    f = T.featurize(toks, T.FINAL)
    assert "HAS_EMO_NEG" in f and any(k.startswith("char=") for k in f)


def test_sentiment_cv_and_ablation_run():
    rng = np.random.default_rng(0)
    pos, neg = ["love", "great", "happy", "amazing"], ["hate", "awful", "sad", "terrible"]
    texts, labels = [], []
    for i in range(200):
        y = "positive" if i % 2 else "negative"
        words = rng.choice(pos if y == "positive" else neg, 3).tolist() + ["today", "@user"]
        texts.append(" ".join(words))
        labels.append(y)
    res = T.cross_validate(texts, labels, T.FINAL, folds=5)
    assert res["f1"] > 0.95 and res["f1_std"] >= 0
    rows = T.ablation(texts[:60], labels[:60], folds=3)
    assert len(rows) == len(T.ABLATION)
