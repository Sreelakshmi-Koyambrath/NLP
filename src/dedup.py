"""
dedup.py - Near-duplicate detection with MinHash + LSH, decided by CONTAINMENT.

Idea:
  1. Turn a document into a SET of word 8-grams ("shingles"), numbers kept.
  2. MinHash: apply 128 random hash functions, keep the minimum hash of each.
     P[min-hash(A) == min-hash(B)] = Jaccard(A, B), so the share of equal
     minimums estimates  J = |A ∩ B| / |A ∪ B|.
  3. LSH (locality-sensitive hashing) buckets signatures so a new document
     is only compared with likely candidates, not with every stored one.
  4. Decision metric = containment = |A ∩ B| / min(|A|, |B|).
     From J and the set sizes:  |A ∩ B| = J * (|A| + |B|) / (1 + J)

Settings chosen by experiments/dedup_experiment.py (see results CSV):
  - Jaccard could not separate a true duplicate (same 10-K as HTML vs PDF,
    0.638) from consecutive years of the same 10-K (up to 0.811).
  - Containment with numbers kept and k=8: true duplicate 0.996,
    max year pair 0.745  ->  threshold 0.90 leaves a safe margin.
"""

import pickle
import re
from pathlib import Path

from datasketch import MinHash, MinHashLSH

INDEX_PATH = Path("data/processed/minhash.pkl")
NUM_PERM = 128
SHINGLE_SIZE = 8
TOKEN_PATTERN = r"[a-z0-9]+"        # numbers KEPT (they differ between years)
LSH_JACCARD = 0.3                    # loose: only finds candidates
LSH_WEIGHTS = (0.1, 0.9)             # (false-positive, false-negative) weight: missing a
                                     # duplicate is worse than one extra containment check.
# Measured: with threshold 0.5 / weights (0.5, 0.5) -> bands b=25, rows r=5, a pair with
# Jaccard 0.6 becomes a candidate only 87% of the time (the true duplicate was missed in
# one run). With 0.3 / (0.1, 0.9) -> b=32, r=2: P(candidate | J=0.4) = 99.6%.
# Limitation: LSH works on Jaccard, so a short excerpt inside a long report (high
# containment, low Jaccard) can still be missed; MinHashLSHEnsemble would fix that.
CONTAINMENT_THRESHOLD = 0.90         # strict: makes the decision


def shingles(text, k=SHINGLE_SIZE):
    words = re.findall(TOKEN_PATTERN, text.lower())
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def make_minhash(text):
    """Returns (MinHash signature, number of shingles)."""
    s = shingles(text)
    m = MinHash(num_perm=NUM_PERM)
    m.update_batch([x.encode("utf8") for x in s])
    return m, len(s)


def containment(j, size_a, size_b):
    if min(size_a, size_b) == 0:
        return 0.0
    inter = j * (size_a + size_b) / (1 + j)
    return min(1.0, inter / min(size_a, size_b))


class NearDupIndex:
    def __init__(self, path=INDEX_PATH):
        self.path = path
        if path.exists():
            with open(path, "rb") as f:
                self.lsh, self.sigs, self.sizes = pickle.load(f)
        else:
            self.lsh = MinHashLSH(threshold=LSH_JACCARD, num_perm=NUM_PERM, weights=LSH_WEIGHTS)
            self.sigs, self.sizes = {}, {}          # doc name -> MinHash / set size

    def _score(self, m, size, key):
        return containment(m.jaccard(self.sigs[key]), size, self.sizes[key])

    def check(self, m, size):
        """
        Returns (dup_of, score, closest, closest_score):
          dup_of / score         : LSH candidate with containment >= threshold (or None)
          closest / closest_score: highest containment over all stored docs (for analysis)
        """
        cands = [(c, self._score(m, size, c)) for c in self.lsh.query(m)]
        cands = [(c, s) for c, s in cands if s >= CONTAINMENT_THRESHOLD]
        dup_of, score = max(cands, key=lambda x: x[1], default=(None, 0.0))
        allsims = [(k, self._score(m, size, k)) for k in self.sigs]
        closest, closest_score = max(allsims, key=lambda x: x[1], default=(None, 0.0))
        return dup_of, round(score, 3), closest, round(closest_score, 3)

    def add(self, key, m, size):
        self.lsh.insert(key, m)
        self.sigs[key] = m
        self.sizes[key] = size

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "wb") as f:
            pickle.dump((self.lsh, self.sigs, self.sizes), f)
