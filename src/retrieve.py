"""
retrieve.py - Adaptive retrieval: a ROUTER picks the strategy per query,
and HYBRID FUSION combines retrievers. (Exam part B.)

Three retrievers, each strong on a different query type (measured in step 1-3):
  bm25   exact terms, numbers, years, tickers     ("Apple net income fiscal 2025")
  dense  meaning, paraphrases                     ("how is Microsoft cutting emissions")
  graph  connections between companies            ("who manufactures NVIDIA's chips")

Router (rule-based, every decision is explained in 'reason'):
  1. Parse the query: company, fiscal year, financial metric, relation words.
  2. relationship : entity-seeking question (who / which companies ...) + a known
                     company + relation words -> graph + dense, fused
     numeric      : a financial metric word        -> bm25 + dense, fused, then
                                                      chunks of the asked year first
     semantic     : everything else                -> bm25 + dense, fused
  3. A named company becomes a filter (BM25 alone mixed in Microsoft/NVIDIA
     chunks for an Apple question).

Fusion = Reciprocal Rank Fusion (RRF):
    rrf(d) = sum over retrievers r of 1 / (K + rank_r(d)),   K = 60
  Uses ranks, not scores, because BM25 scores (0-40) and cosine (0-1) are on
  different scales and cannot be added directly. K=60 is the common default;
  it stops the #1 of one list from dominating. (Tuning K is a part G option.)
  For relationship queries the graph list gets weight 2 (see search()).
"""

import re
import sys
from collections import defaultdict

from bm25 import BM25
from dense import DenseIndex
from extract import ALIASES, TICKER_TO_NAME
from graph import GraphRetriever, entities_in, wanted_relations
from store import connect, load_chunks

RRF_K = 60
NAME_TO_TICKER = {v.lower(): k for k, v in TICKER_TO_NAME.items()}
NAME_TO_TICKER.update({"aws": "AMZN", "amazon web services": "AMZN"})

METRIC_WORDS = ["revenue", "net sales", "sales", "net income", "profit", "earnings",
                "operating income", "eps", "earnings per share", "r&d",
                "research and development", "total assets", "assets"]


# ------------------------------------------------------------------ intent
# A relationship question asks for ENTITIES: "Who supplies X?", "Which companies ...?",
# "What media company did Amazon acquire?". Measured on the dev set: matching relation
# WORDS alone sent "...across its products and supply chain", "...responsible sourcing
# of its suppliers" and "...competition in its markets" to the graph, where plain hybrid
# search did better. The graph route now also needs this entity-seeking pattern.
ENTITY_WORDS = (r"compan(?:y|ies)|firms?|suppliers?|manufacturers?|foundr(?:y|ies)|"
                r"competitors?|partners?|customers?|investors?|vendors?")
ENTITY_INTENT = re.compile(rf"^\s*who\b|\b(?:who|whom|which|what)\b[^?.]{{0,40}}\b(?:{ENTITY_WORDS})\b", re.I)


def entity_intent(query):
    return bool(ENTITY_INTENT.search(query))


# ------------------------------------------------------------------ parsing
def parse_query(query):
    q = query.lower()
    companies = sorted({t for name, t in NAME_TO_TICKER.items()
                        if re.search(rf"\b{re.escape(name)}\b", q)} |
                       {t for t in TICKER_TO_NAME if re.search(rf"\b{t.lower()}\b", q)})
    years = re.findall(r"\b(20\d\d)\b", q)
    years += ["20" + y for y in re.findall(r"\bfy\s?'?(\d\d)\b", q)]       # FY25 -> 2025
    metric = next((m for m in METRIC_WORDS if re.search(rf"\b{re.escape(m)}\b", q)), None)
    return {"companies": companies, "years": sorted(set(years)), "metric": metric,
            "relations": sorted(wanted_relations(query))}


def mentions_year(chunk, year):
    """Chunk belongs to the asked fiscal year (document year, or fact sentence)."""
    return str(chunk.get("fiscal_year")) == year or f"fiscal year {year}" in chunk["text"]


# ------------------------------------------------------------------ fusion
def rrf(result_lists, k=5, K=RRF_K, weights=None):
    """Weighted RRF: weights let the router trust one retriever more for a route."""
    weights = weights or {}
    score, item, sources = defaultdict(float), {}, defaultdict(list)
    for name, hits in result_lists.items():
        w = weights.get(name, 1.0)
        for h in hits:
            cid = h["chunk_id"]
            score[cid] += w / (K + h["rank"])
            item.setdefault(cid, h)
            sources[cid].append(f"{name}#{h['rank']}")
    top = sorted(score, key=score.get, reverse=True)[:k]
    return [{**item[c], "score": round(score[c], 4), "rank": i + 1, "found_by": sources[c]}
            for i, c in enumerate(top)]


# ------------------------------------------------------------------ retriever
class Retriever:
    def __init__(self):
        con = connect()
        self.bm25 = BM25.load()
        self.dense = DenseIndex.load()
        self.graph = GraphRetriever(con, self.bm25.chunks)
        self.graph_weight = 2.0      # fusion weight of the graph list on relationship routes

    def single(self, method, query, k=5, company=None):
        """One retriever only. Used by the UI 'compare retrievers' view and the baselines."""
        return {"bm25": self.bm25, "dense": self.dense, "graph": self.graph}[method] \
            .search(query, k=k, company=company)

    def route(self, query):
        p = parse_query(query)
        graph_ents = entities_in(query, self.graph.g)
        if p["relations"] and graph_ents and not p["metric"] and entity_intent(query):
            return "relationship", p, (f"relation words {p['relations']} + known entities "
                                       f"{sorted(graph_ents)} -> graph + dense")
        if p["metric"]:
            return "numeric", p, (f"financial metric '{p['metric']}' -> bm25 + dense"
                                  + (f", year {p['years']} first" if p["years"] else ""))
        return "semantic", p, "no metric or relation pattern -> bm25 + dense (hybrid)"

    def search(self, query, k=5, method="auto"):
        """
        method: 'auto' (router), 'hybrid' (bm25+dense RRF, no routing),
                or a single retriever 'bm25' / 'dense' / 'graph'.
        Returns {"route", "reason", "parsed", "hits"}.
        """
        if method in ("bm25", "dense", "graph"):
            return {"route": method, "reason": "single retriever (forced)",
                    "parsed": parse_query(query), "hits": self.single(method, query, k)}

        route, p, reason = self.route(query) if method == "auto" else \
            ("semantic", parse_query(query), "hybrid (forced, no routing)")
        company = p["companies"][0] if (method == "auto" and len(p["companies"]) == 1) else None
        if company:
            reason += f"; filter company={company}"

        pool = k * 10                        # candidates per retriever before fusion
        lists = {"bm25": self.bm25.search(query, pool, company),
                 "dense": self.dense.search(query, pool, company)}
        weights = {}
        if route == "relationship" and self.graph_weight > 0:
            lists["graph"] = self.graph.search(query, pool)        # graph may cross companies
            # A graph hit is direct evidence of the asked relation, so it counts more.
            # (Unweighted, a graph #1 lost to chunks ranked by both bm25 and dense.)
            # The value 2.0 was a first guess: experiments/graph_weight_sweep.py measures it.
            weights = {"graph": self.graph_weight}
        fused = rrf(lists, k=pool, weights=weights)

        if route == "numeric" and p["years"]:
            y = p["years"][0]
            fused.sort(key=lambda h: not mentions_year(h, y))      # stable: asked year first
        hits = [{**h, "rank": i + 1} for i, h in enumerate(fused[:k])]
        return {"route": route, "reason": reason, "parsed": p, "hits": hits}


if __name__ == "__main__":
    # python src/retrieve.py "Apple net income fiscal 2025"
    # python src/retrieve.py --method bm25 "..."
    args = sys.argv[1:]
    method = "auto"
    if args[:1] == ["--method"]:
        method, args = args[1], args[2:]
    r = Retriever().search(" ".join(args), k=5, method=method)
    print(f"route : {r['route']}\nreason: {r['reason']}\nparsed: {r['parsed']}")
    for h in r["hits"]:
        print(f"#{h['rank']} {h['score']:.4f} {h['doc']} p{h['page']} {h.get('found_by', '')}")
        print(f"      {h['text'][:110]!r}")
