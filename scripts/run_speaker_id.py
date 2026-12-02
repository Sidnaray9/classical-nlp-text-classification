"""Speaker identification on tab-separated scripts with columns Character_name and Line.

    python scripts/run_speaker_id.py --train train.tsv --heldout val.tsv            # grid search
    python scripts/run_speaker_id.py --train train.tsv --heldout test.tsv --final   # one config
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from textclf import speaker_id as S  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--heldout", required=True)
    ap.add_argument("--train-lines", type=int, default=300)
    ap.add_argument("--heldout-lines", type=int, default=50)
    ap.add_argument("--final", action="store_true", help="evaluate one configuration instead of the grid")
    ap.add_argument("--preprocess", default="v2_stopwords", choices=list(S.PREPROCESSORS))
    ap.add_argument("--bigrams", action="store_true")
    ap.add_argument("--counts", action="store_true", help="raw counts instead of sublinear TF-IDF")
    a = ap.parse_args()

    read = lambda p: pd.read_csv(p, sep="\t", skip_blank_lines=True)  # noqa: E731
    train = S.character_documents(read(a.train), a.train_lines)
    held = S.character_documents(read(a.heldout), a.heldout_lines)
    print(f"{len(train)} characters; {a.train_lines} training lines and {a.heldout_lines} held-out lines max each")
    if not a.final:
        print(S.grid(train, held).to_string(index=False))
        return
    r = S.Retriever(a.preprocess, a.bigrams, not a.counts).fit(train)
    sim = r.similarities(held)
    res = S.evaluate(sim)
    print(json.dumps({k: v for k, v in res.items() if k != "ranks"}, indent=2))
    print(S.neighbours(sim).to_string(index=False))


if __name__ == "__main__":
    main()
