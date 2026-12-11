"""
dense.py - Semantic retrieval: sentence embeddings + FAISS.

Idea:
  Each chunk -> a 384-number vector (embedding) that captures its MEANING.
  A query is embedded the same way; the closest vectors are the answers.
  This finds matches BM25 misses: "chip makers that build NVIDIA's GPUs" can
  match a chunk about "TSMC manufactures our wafers" with no shared words.

Similarity: cosine. We L2-normalise every vector, so cosine = dot product,
and FAISS IndexFlatIP (exact inner-product search) gives exact cosine top-k.
(Approximate HNSW search is a part G experiment: speed vs recall.)

Model: BAAI/bge-small-en-v1.5 (384 dims, small enough for a laptop GPU).
Its input limit is checked at build time and truncated chunks are counted,
because text beyond the limit is silently ignored by the model.
"""

import pickle
import sys
from pathlib import Path

import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-en-v1.5"
# bge models are trained with this instruction in front of short search QUERIES
# (not in front of passages). Taken from the model card.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
INDEX_PATH = Path("data/processed/dense.faiss")
META_PATH = Path("data/processed/dense_meta.pkl")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class DenseIndex:
    def __init__(self, model_name=MODEL_NAME):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=DEVICE)

    def encode(self, texts, batch_size=64, show_progress=False):
        return self.model.encode(texts, batch_size=batch_size, convert_to_numpy=True,
                                 normalize_embeddings=True,
                                 show_progress_bar=show_progress).astype("float32")

    def truncation_report(self, chunks):
        """How many chunks are longer than the model can read?"""
        limit = self.model.max_seq_length
        tok = self.model.tokenizer
        lengths = [len(tok(c["text"], add_special_tokens=True)["input_ids"]) for c in chunks]
        over = sum(n > limit for n in lengths)
        return {"max_seq_length": limit, "median_tokens": int(np.median(lengths)),
                "max_tokens": max(lengths), "truncated_chunks": over,
                "truncated_share": round(over / len(chunks), 3)}

    def build(self, chunks):
        self.chunks = chunks
        vecs = self.encode([c["text"] for c in chunks], show_progress=True)
        self.index = faiss.IndexFlatIP(vecs.shape[1])
        self.index.add(vecs)
        return self

    def search(self, query, k=5, company=None):
        q = self.encode([QUERY_PREFIX + query])
        # With a company filter, fetch more candidates first, then filter.
        n = min(self.index.ntotal, k * 30 if company else k)
        scores, ids = self.index.search(q, n)
        hits = []
        for s, i in zip(scores[0], ids[0]):
            if i < 0:
                continue
            c = self.chunks[i]
            if company and c["company"] != company:
                continue
            hits.append({**c, "score": round(float(s), 3), "rank": len(hits) + 1})
            if len(hits) == k:
                break
        return hits

    def save(self):
        INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(INDEX_PATH))
        with open(META_PATH, "wb") as f:
            pickle.dump({"model": self.model_name, "chunks": self.chunks}, f)

    @staticmethod
    def load():
        with open(META_PATH, "rb") as f:
            meta = pickle.load(f)
        d = DenseIndex(meta["model"])
        d.chunks = meta["chunks"]
        d.index = faiss.read_index(str(INDEX_PATH))
        return d


if __name__ == "__main__":
    # Build:  python src/dense.py build
    # Search: python src/dense.py "which companies make NVIDIA's chips"
    from store import connect, load_chunks
    if sys.argv[1:] == ["build"]:
        chunks = load_chunks(connect())
        d = DenseIndex()
        print("device:", DEVICE, "| model:", MODEL_NAME)
        print("truncation:", d.truncation_report(chunks))
        d.build(chunks).save()
        print(f"FAISS index: {d.index.ntotal} vectors, dim={d.index.d}")
    else:
        d = DenseIndex.load()
        for h in d.search(" ".join(sys.argv[1:]), k=5):
            print(f"#{h['rank']} {h['score']:.3f}  {h['doc']} p{h['page']}  {h['text'][:110]!r}")
