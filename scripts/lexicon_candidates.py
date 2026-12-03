"""List words that skew toward positive or negative in the UCI training split.

Run from the project folder: python -m scripts.lexicon_candidates
The output is a candidate list only. Sentiment words are picked from it by hand into
CORPUS_POSITIVE and CORPUS_NEGATIVE in sentiment/lexicon.py. Test rows are never read.
"""
import math
import sys
from collections import Counter

from sentiment import lexicon
from sentiment.dataset import load, split
from sentiment.text import LABELS, PUNCT, normalize

MIN_COMMENTS = 15
MIN_RATIO = 2


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    corpus, _, _ = load()
    train, _ = split(corpus, 100)
    sizes = Counter(row["label"] for row in train)
    seen = {label: Counter() for label in LABELS}
    for row in train:
        seen[row["label"]].update(set(normalize(row["text"])) - PUNCT)
    total = sum(seen.values(), Counter())
    known = set().union(*lexicon.STAGES["plus_roman_urdu"])
    for polarity in ("positive", "negative"):
        candidates = []
        for word, count in total.items():
            inside = seen[polarity][word]
            if inside < MIN_COMMENTS or word in known:
                continue
            share = (inside + 0.5) / (sizes[polarity] + 1)
            elsewhere = (count - inside + 0.5) / (len(train) - sizes[polarity] + 1)
            if share / elsewhere > MIN_RATIO:
                rank = math.log(share / elsewhere) * math.log(inside)
                candidates.append((rank, word, inside, share / elsewhere))
        print(f"\n{polarity} ({sizes[polarity]} training comments): word, comments, ratio")
        for _, word, inside, ratio in sorted(candidates, reverse=True)[:150]:
            print(f"  {word}\t{inside}\t{ratio:.1f}")


if __name__ == "__main__":
    main()
