"""
bm25.py - BM25 lexical retrieval, implemented FROM SCRATCH (exam requirement B).

BM25 scores a chunk d for a query q:

    score(q, d) = sum over query terms t of
                  IDF(t) * tf(t,d) * (k1 + 1) / ( tf(t,d) + k1 * (1 - b + b * |d| / avgdl) )

    IDF(t) = ln( (N - df(t) + 0.5) / (df(t) + 0.5) + 1 )

  tf(t,d) : how often term t occurs in chunk d
  df(t)   : in how many chunks t occurs
  N       : number of chunks,   |d| : length of d in tokens,   avgdl : average length
  k1=1.5  : term-frequency saturation (the 10th "revenue" adds less than the 1st)
  b=0.75  : length normalisation (long chunks do not win just by being long)

Speed: an inverted index (term -> list of (chunk, tf)) means we only touch
chunks that contain at least one query term, not all ~4,500.
"""

import math
import pickle
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

INDEX_PATH = Path("data/processed/bm25.pkl")

# Small English stopword list: words that carry no search meaning.
STOPWORDS = set("""
a an and are as at be by for from has have in is it its of on or that the this
to was were will with what which who whom how did does do our we us their they
""".split())


def tokenize(text):
    """Lowercase, keep words and numbers, drop stopwords. Same for chunks and queries."""
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


class BM25:
    def __init__(self, k1=1.5, b=0.75):
        self.k1, self.b = k1, b

    def fit(self, chunks):
        """chunks: list of dicts with at least 'text' (from store.load_chunks)."""
        self.chunks = chunks
        self.doc_len = []
        self.postings = defaultdict(list)          # term -> [(chunk_idx, tf), ...]
        for i, c in enumerate(chunks):
            tokens = tokenize(c["text"])
            self.doc_len.append(len(tokens))
            for term, tf in Counter(tokens).items():
                self.postings[term].append((i, tf))
        self.N = len(chunks)
        self.avgdl = sum(self.doc_len) / max(self.N, 1)
        self.idf = {t: math.log((self.N - len(p) + 0.5) / (len(p) + 0.5) + 1)
                    for t, p in self.postings.items()}
        return self

    def scores(self, query):
        """Return {chunk_idx: score} for every chunk sharing a term with the query."""
        out = defaultdict(float)
        for term in set(tokenize(query)):
            if term not in self.postings:
                continue
            idf = self.idf[term]
            for i, tf in self.postings[term]:
                norm = self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avgdl)
                out[i] += idf * tf * (self.k1 + 1) / (tf + norm)
        return out

    def search(self, query, k=5, company=None):
        """Top-k chunks as dicts with 'score' and 'rank'. Optional company filter."""
        s = self.scores(query)
        if company:
            s = {i: v for i, v in s.items() if self.chunks[i]["company"] == company}
        top = sorted(s.items(), key=lambda x: x[1], reverse=True)[:k]
        return [{**self.chunks[i], "score": round(v, 3), "rank": r + 1}
                for r, (i, v) in enumerate(top)]

    # Save the DATA (a plain dict), not the object. Pickling the object stores its
    # class as "__main__.BM25" when built via `python src/bm25.py build`, and then
    # loading fails from any other script (AttributeError: Can't get attribute 'BM25').
    def save(self, path=INDEX_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.__dict__, f)

    @staticmethod
    def load(path=INDEX_PATH):
        with open(path, "rb") as f:
            state = pickle.load(f)
        obj = BM25.__new__(BM25)
        obj.__dict__.update(state)
        return obj


if __name__ == "__main__":
    # Build:  python src/bm25.py build
    # Search: python src/bm25.py "NVIDIA suppliers TSMC"
    from store import connect, load_chunks
    if sys.argv[1:] == ["build"]:
        chunks = load_chunks(connect())
        bm = BM25().fit(chunks)
        bm.save()
        print(f"BM25 index: {bm.N} chunks, {len(bm.postings)} terms, avgdl={bm.avgdl:.1f}")
    else:
        bm = BM25.load()
        for h in bm.search(" ".join(sys.argv[1:]), k=5):
            print(f"#{h['rank']} {h['score']:6.2f}  {h['doc']} p{h['page']}  "
                  f"{h['text'][:110]!r}")
