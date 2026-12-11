"""
graph.py - Entity graph retrieval (relationship questions).

Graph built from the relation triples found in part A (extract.py):
    node = organisation (canonical name, e.g. "TSMC")
    edge = NVIDIA --supplied_by--> TSMC, with the evidence chunk ids

Why a graph? Questions like "Who supplies NVIDIA?" or "Which suppliers are
shared by two companies?" are about CONNECTIONS. Text search returns pages;
the graph returns the connected entities directly, and every edge keeps
the chunk it came from, so the answer is still cited.

Retrieval: find entities named in the query -> follow their edges (1 hop)
-> rank edges (relation matches the query wording first) -> return the
evidence chunks. Returns [] if the query names no known entity, which is
the router's signal that graph retrieval does not apply.
"""

import re
import sys
from collections import defaultdict

import networkx as nx

from extract import ALIASES, TICKER_TO_NAME

# Words in a query that point to a relation type.
RELATION_WORDS = {
    "supplied_by": ["supplier", "supply", "supplies", "manufactur", "foundr", "makes",
                    "make", "produce", "fab", "source"],
    "competitor": ["compet", "rival"],
    "acquired": ["acquir", "acquisition", "bought", "merger"],
    "invested_in": ["invest", "stake"],
    "partner": ["partner", "collaborat", "alliance"],
    "customer": ["customer", "client", "buyer"],
}


def canonical(name):
    """
    Clean node names. Text extraction glues page headers onto names, giving
    nodes like 'Contents NVIDIA' or 'Pol icy Apple'. If a known company name
    appears as a whole word inside the node name, use the known name.
    """
    low = name.lower()
    for alias, canon in sorted(ALIASES.items(), key=lambda x: -len(x[0])):
        if re.search(rf"\b{re.escape(alias)}\b", low):
            return canon
    return name


def build_graph(con):
    """MultiDiGraph: several relation types can link the same two companies."""
    g = nx.MultiDiGraph()
    evidence = defaultdict(set)
    for subj, rel, obj, chunk_id in con.execute(
            "SELECT subject, relation, object, chunk_id FROM relations"):
        subj, obj = canonical(subj), canonical(obj)
        if subj == obj:                      # 'Apple --partner--> Pol icy Apple' -> self-loop, drop
            continue
        evidence[(subj, rel, obj)].add(chunk_id)
    for (subj, rel, obj), chunks in evidence.items():
        g.add_edge(subj, obj, key=rel, relation=rel, chunks=sorted(chunks))
    return g


def entities_in(query, g):
    """Graph nodes named in the query (by alias, ticker or exact node name)."""
    q = query.lower()
    found = set()
    for alias, canon in ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", q) and canon in g:
            found.add(canon)
    for ticker, name in TICKER_TO_NAME.items():
        if re.search(rf"\b{ticker.lower()}\b", q) and name in g:
            found.add(name)
    for node in g.nodes:
        if len(node) > 3 and re.search(rf"\b{re.escape(node.lower())}\b", q):
            found.add(node)
    return found


def wanted_relations(query):
    q = query.lower()
    return {rel for rel, words in RELATION_WORDS.items() if any(w in q for w in words)}


class GraphRetriever:
    def related(self, query):
        """
        Entity-level answer: the companies linked to the query entities by a
        matching relation, with how many evidence chunks support each link.
        E.g. 'Who supplies NVIDIA?' -> [('TSMC', 3), ('Samsung', 3), ...]
        """
        ents, rels = entities_in(query, self.g), wanted_relations(query)
        counts = defaultdict(int)
        for e in ents:
            for u, v, d in list(self.g.out_edges(e, data=True)) + list(self.g.in_edges(e, data=True)):
                if rels and d["relation"] not in rels:
                    continue
                other = v if u == e else u
                counts[(other, d["relation"])] += len(d["chunks"])
        return sorted(counts.items(), key=lambda x: x[1], reverse=True)

    def __init__(self, con, chunks):
        self.g = build_graph(con)
        self.by_id = {c["chunk_id"]: c for c in chunks}   # only indexed (non-dup) chunks

    def neighbours(self, entity):
        """All (entity, relation, other, direction) edges touching an entity."""
        out = [(entity, d["relation"], v, "out") for _, v, d in self.g.out_edges(entity, data=True)]
        out += [(u, d["relation"], entity, "in") for u, _, d in self.g.in_edges(entity, data=True)]
        return out

    def search(self, query, k=5, company=None):
        ents = entities_in(query, self.g)
        if not ents:
            return []
        rels = wanted_relations(query)
        scored = defaultdict(float)          # chunk_id -> score
        why = defaultdict(list)              # chunk_id -> every edge it supports
        for e in ents:
            for u, v, d in list(self.g.out_edges(e, data=True)) + list(self.g.in_edges(e, data=True)):
                # If the question names a relation ("who supplies ..."), use ONLY those
                # edges. Measured: keeping all edges at a lower score let 'customer' and
                # 'partner' chunks outrank the supplier evidence after fusion.
                if rels and d["relation"] not in rels:
                    continue
                score = 1.0
                if u in ents and v in ents:
                    score += 1.0             # edge connects two entities from the query
                for cid in d["chunks"]:
                    if cid in self.by_id:
                        scored[cid] += score
                        why[cid].append(f"{u} --{d['relation']}--> {v}")
        hits = []
        for cid, s in sorted(scored.items(), key=lambda x: x[1], reverse=True):
            c = self.by_id[cid]
            if company and c["company"] != company:
                continue
            hits.append({**c, "score": round(s, 2), "rank": len(hits) + 1, "edges": why[cid]})
            if len(hits) == k:
                break
        return hits


if __name__ == "__main__":
    # Stats:  python src/graph.py
    # Search: python src/graph.py "Who supplies NVIDIA?"
    from store import connect, load_chunks
    con = connect()
    gr = GraphRetriever(con, load_chunks(con))
    if not sys.argv[1:]:
        g = gr.g
        print(f"graph: {g.number_of_nodes()} nodes, {g.number_of_edges()} edges")
        top = sorted(g.degree, key=lambda x: x[1], reverse=True)[:10]
        print("most connected:", top)
    else:
        q = " ".join(sys.argv[1:])
        print("entities:", entities_in(q, gr.g), "| relations:", wanted_relations(q))
        print("linked:", [f"{name} ({rel}, {n} chunks)" for (name, rel), n in gr.related(q)])
        for h in gr.search(q, k=5):
            print(f"#{h['rank']} {h['score']:4.1f}  {h['doc']}  edges={h['edges'][:3]}")
            print(f"      {h['text'][:100]!r}")
