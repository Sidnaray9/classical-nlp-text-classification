"""Tweet sentiment: feature ablation with 10-fold CV on the training split, then one test run.

Input: a tab-separated file with columns id, label, text (no header), as in the original data.

    python scripts/run_sentiment.py --data tweets.tsv --ablation
    python scripts/run_sentiment.py --data tweets.tsv --final-test
"""

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sklearn.metrics import classification_report  # noqa: E402

from textclf import sentiment as T  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--train-fraction", type=float, default=0.8)
    ap.add_argument("--ablation", action="store_true")
    ap.add_argument("--final-test", action="store_true")
    a = ap.parse_args()

    with open(a.data, encoding="utf-8") as f:
        rows = [(r[2], r[1]) for r in csv.reader(f, delimiter="\t") if len(r) >= 3]
    cut = int(a.train_fraction * len(rows))   # first 80% train, last 20% test, never shuffled together
    train, test = rows[:cut], rows[cut:]
    print(f"{len(rows)} tweets: {len(train)} train, {len(test)} test")

    if a.ablation:
        for r in T.ablation([t for t, _ in train], [y for _, y in train]):
            print(f"{r['step']:<48} F1 {r['f1']:.4f} ± {r['f1_std']:.4f}   acc {r['accuracy']:.4f}")
    if a.final_test:
        cfg = T.FINAL
        m = T.model(cfg).fit([T.featurize(T.preprocess(t, cfg), cfg) for t, _ in train], [y for _, y in train])
        pred = m.predict([T.featurize(T.preprocess(t, cfg), cfg) for t, _ in test])
        gold = [y for _, y in test]
        print(classification_report(gold, pred, digits=4))
        print(json.dumps({k: round(float(v), 4) for k, v in T.scores(gold, pred).items()}))


if __name__ == "__main__":
    main()
