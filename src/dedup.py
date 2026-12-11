"""
dedup.py - Near-duplicate detection with MinHash + LSH.

Idea:
  1. Turn a document into a SET of word 5-grams ("shingles").
  2. Similarity of two documents = Jaccard(A, B) = |A ∩ B| / |A ∪ B|.
  3. Exact Jaccard on 60,000-shingle sets is slow for many documents, so we
     use MinHash: apply 128 random hash functions, keep the minimum hash of
     each. P[min-hash of A == min-hash of B] = Jaccard(A, B), so the share
     of equal minimums estimates the Jaccard similarity.
  4. LSH (locality-sensitive hashing) groups signatures into buckets so we
     only compare a new document with likely candidates, not with all.

Normalisation: lowercase, letters only (drops numbers, page headers and
punctuation, so the same report in HTML and PDF still matches).

THRESHOLD is an experiment parameter: too low and different years of the
same company's 10-K (lots of repeated boilerplate) get flagged as duplicates.
"""

import pickle
import re
from pathlib import Path

from datasketch import MinHash, MinHashLSH

INDEX_PATH = Path("data/processed/minhash.pkl")
NUM_PERM = 128
SHINGLE_SIZE = 5
THRESHOLD = 0.8


def shingles(text, k=SHINGLE_SIZE):
    words = re.findall(r"[a-z]+", text.lower())
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def make_minhash(text):
    m = MinHash(num_perm=NUM_PERM)
    m.update_batch([s.encode("utf8") for s in shingles(text)])
    return m


class NearDupIndex:
    def __init__(self, path=INDEX_PATH, threshold=THRESHOLD):
        self.path = path
        if path.exists():
            with open(path, "rb") as f:
                self.lsh, self.sigs = pickle.load(f)
        else:
            self.lsh = MinHashLSH(threshold=threshold, num_perm=NUM_PERM)
            self.sigs = {}                       # doc name -> MinHash

    def check(self, m):
        """
        Returns (dup_of, score, closest, closest_score):
          dup_of / score         : best LSH candidate above the threshold (or None)
          closest / closest_score: most similar stored doc overall (for analysis)
        """
        candidates = [(c, m.jaccard(self.sigs[c])) for c in self.lsh.query(m)]
        dup_of, score = max(candidates, key=lambda x: x[1], default=(None, 0.0))
        allsims = [(k, m.jaccard(s)) for k, s in self.sigs.items()]
        closest, closest_score = max(allsims, key=lambda x: x[1], default=(None, 0.0))
        return dup_of, round(score, 3), closest, round(closest_score, 3)

    def add(self, key, m):
        self.lsh.insert(key, m)
        self.sigs[key] = m

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "wb") as f:
            pickle.dump((self.lsh, self.sigs), f)
