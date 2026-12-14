"""
app.py - Streamlit app for the Multi-Document Investigation System.

Run from the repo root:   streamlit run app.py

Tabs:
  Ask                 question -> status, answer, plan, evidence (cited / supporting marked), notes
  Compare retrievers  the same question through router, hybrid, BM25, dense, graph
  Documents           upload a file, ingest it (part A), rebuild the indexes, see what is stored

Everything else (retrieval, multi-step, generation, verification) lives in src/pipeline.py.
"""

import json
import re
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

sys.path.insert(0, str(Path(__file__).parent / "src"))

st.set_page_config(page_title="Document Investigator", layout="wide")

MODELS = ["qwen2.5:7b", "qwen2.5:3b", "gemma3:1b"]
EXAMPLES = [
    "What was Apple's net income in fiscal year 2025?",
    "By what percentage did Apple's net income change from fiscal 2024 to 2025?",
    "Which of the five companies spent the most on R&D in its latest year?",
    "Who supplies battery cells to Tesla?",
    "What is the relationship between Microsoft and OpenAI?",
    "What was Apple's revenue in fiscal year 2031?",
]
STATUS = {
    "computed": ("green", "Computed",
                 "Every number was read from a filing fact; the arithmetic was done by code, not by the language model."),
    "verified": ("green", "Verified",
                 "The rule checks (scope, numbers, fact) and the wording check found no problem. This is not a probability."),
    "unconfirmed": ("orange", "Unconfirmed",
                    "The rule checks passed, but the wording check could not confirm the answer against the evidence. "
                    "Read the starred evidence before you trust it."),
    "refused": ("red", "Refused", "At least one check failed, or the model had no answer. The reasons are below."),
}


# ------------------------------------------------------------------ cached resources
@st.cache_resource(show_spinner="Loading indexes and models (first time only)...")
def get_pipeline(model, nli_mode, k):
    from pipeline import Pipeline
    return Pipeline(model=model, k=k, nli_mode=nli_mode)


def stored_documents():
    from store import connect
    con = connect()
    return pd.read_sql_query(
        "SELECT name, company, fiscal_year, doc_type, format, n_pages, n_chunks, near_dup_of FROM documents "
        "ORDER BY company, fiscal_year, name", con)


def rebuild_indexes():
    from bm25 import BM25
    from dense import DenseIndex
    from store import connect, load_chunks
    chunks = load_chunks(connect())
    BM25().fit(chunks).save()
    DenseIndex().build(chunks).save()
    st.cache_resource.clear()


def highlight(text, words):
    for w in words:
        text = re.sub(f"({re.escape(w)})", r"**\1**", text, flags=re.I)
    return text


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Settings")
    model = st.selectbox("Language model (Ollama)", MODELS, index=0,
                         help="Must be pulled in Ollama first: `ollama pull qwen2.5:7b`.")
    nli_mode = st.radio("Wording check", ["soft", "hard"], horizontal=True,
                        help="soft: a failed wording check only adds a warning (status Unconfirmed). "
                             "hard: a failed wording check refuses the answer.")
    k = st.slider("Evidence chunks (k)", 3, 10, 5)
    st.caption("Status is not a probability. Rule checks refuse; the wording check only warns in soft mode.")

tab_ask, tab_cmp, tab_docs = st.tabs(["Ask", "Compare retrievers", "Documents"])

# ------------------------------------------------------------------ tab 1: ask
with tab_ask:
    st.subheader("Ask a question about the documents")
    question = st.text_input("Question", key="q_text",
                             placeholder="Type your question, or click the arrow to pick a suggestion")
    # Attach the browser's own suggestion dropdown (an HTML datalist) to the Question box,
    # so the same box can be typed in, edited, or filled from the list.
    components.html(
        "<script>(function(){var d=window.parent.document;"
        "function go(){var l=d.getElementById('q-suggestions');"
        "if(!l){l=d.createElement('datalist');l.id='q-suggestions';"
        "(" + json.dumps(EXAMPLES) + ").forEach(function(t){var o=d.createElement('option');o.value=t;l.appendChild(o);});"
        "d.body.appendChild(l);}"
        "var i=d.querySelector('input[aria-label=Question]');"
        "if(i&&i.getAttribute('list')!=='q-suggestions'){i.setAttribute('list','q-suggestions');}}"
        "go();new MutationObserver(go).observe(d.body,{childList:true,subtree:true});})();</script>",
        height=0)
    if st.button("Ask", type="primary", disabled=not question.strip()):
        try:
            pipe = get_pipeline(model, nli_mode, k)
            with st.spinner("Retrieving, answering, checking..."):
                st.session_state["result"] = pipe.ask(question.strip())
        except Exception as e:                      # show the real error, e.g. Ollama not running
            st.session_state["result"] = None
            st.error(f"{type(e).__name__}: {e}")

    res = st.session_state.get("result")
    if res:
        colour, label, meaning = STATUS[res["status"]]
        st.markdown(f"### :{colour}[{label}]  ·  mode: `{res['mode']}`  ·  route: `{res['route']}`")
        st.caption(meaning)
        st.markdown("**Answer**")
        st.info(res["answer_text"] or "(no answer)")

        for n in res["notes"]:
            st.warning(n)
        if res["status"] == "refused" and res["reasons"]:
            with st.expander("Why it was refused", expanded=True):
                for r in res["reasons"]:
                    st.write("- " + r)

        left, right = st.columns(2)
        with left:
            st.markdown("**Plan**")
            plan = res["plan"]
            if plan["kind"] == "single":
                st.write("One search, one answer (no calculation needed).")
            else:
                st.json(plan, expanded=False)
            if res["steps"]:
                st.markdown("**Steps**")
                st.dataframe(pd.DataFrame(res["steps"]).drop(columns=["fact"], errors="ignore"),
                             hide_index=True)
        with right:
            if res["sentences"]:
                st.markdown("**Sentence checks**")
                rows = [{"sentence": s.get("sentence", s.get("text", ""))[:120],
                         "ok": s.get("ok"), "why": s.get("why") or s.get("warn") or ""}
                        for s in res["sentences"]]
                st.dataframe(pd.DataFrame(rows), hide_index=True)

        st.markdown("**Evidence**  (★ = cited by the model or used as support / source of a number)")
        for e in res["evidence"]:
            star = "★ " if e["cited"] or e.get("supports") else ""
            head = f"{star}[{e['n']}] {e['doc']} · p{e['page']} · {e['company']} {e['fiscal_year'] or ''} · {e['doc_type']}"
            with st.expander(head, expanded=bool(star)):
                st.write(e["text"])

# ------------------------------------------------------------------ tab 2: compare retrievers
with tab_cmp:
    st.subheader("Same question, every retriever")
    q2 = st.text_input("Question to compare", value=question or EXAMPLES[3], key="q_cmp")
    if st.button("Compare", disabled=not q2.strip()):
        try:
            pipe = get_pipeline(model, nli_mode, k)
            st.session_state["cmp"] = {"q": q2.strip(), "out": pipe.retrievers(q2.strip(), k=k)}
        except Exception as e:
            st.session_state["cmp"] = None
            st.error(f"{type(e).__name__}: {e}")
    cmp = st.session_state.get("cmp")
    if cmp:
        out = cmp["out"]
        auto = out["auto (router)"]
        st.caption(f"Router: **{auto['route']}** — {auto['reason']}")
        sets = {name: [h["chunk_id"] for h in r["hits"]] for name, r in out.items()}
        cols = st.columns(len(out))
        for col, (name, r) in zip(cols, out.items()):
            with col:
                st.markdown(f"**{name}**")
                for h in r["hits"]:
                    shared = sum(h["chunk_id"] in ids for n2, ids in sets.items() if n2 != name)
                    st.markdown(f"{h['rank']}. `{h['doc']}` p{h['page']}  \n"
                                f"<small>score {h['score']} · also in {shared} other lists</small>",
                                unsafe_allow_html=True)
                    with st.expander("text"):
                        st.write(h["text"][:600])
        names = list(sets)
        overlap = pd.DataFrame([[len(set(sets[a]) & set(sets[b])) for b in names] for a in names],
                               index=names, columns=names)
        st.markdown("**Top-k overlap (chunks in common)**")
        st.dataframe(overlap)

# ------------------------------------------------------------------ tab 3: documents
with tab_docs:
    st.subheader("Documents")
    st.markdown("Upload a 10-K (`.html`), a report (`.pdf`) or a data file (`.csv`). "
                "It is chunked, de-duplicated, classified and added to the index.")
    up = st.file_uploader("File", type=["html", "htm", "pdf", "csv"])
    c1, c2, c3 = st.columns(3)
    ticker = c1.text_input("Company ticker", placeholder="AAPL").strip().upper()
    year = c2.text_input("Fiscal year", placeholder="2025").strip()
    label = c3.text_input("Label", value="10K", help="e.g. 10K, sustainability")
    if st.button("Ingest and rebuild index", disabled=not (up and ticker and re.fullmatch(r"20\d\d", year))):
        from dedup import NearDupIndex
        from ingest import ingest_file
        from store import connect
        dest_dir = Path("data/raw/uploads")
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / f"{ticker}_{label}_FY{year}{Path(up.name).suffix.lower()}"
        dest.write_bytes(up.getbuffer())
        try:
            with st.spinner("Ingesting..."):
                dd = NearDupIndex()
                ingest_file(connect(), dd, dest)
                dd.save()
            with st.spinner("Rebuilding BM25 and dense indexes..."):
                rebuild_indexes()
            st.success(f"Added {dest.name}. Ask a question about it in the Ask tab.")
        except Exception as e:
            st.error(f"{type(e).__name__}: {e}")
    st.caption("The file name must start with the ticker; the form builds it for you. "
               "The 10-K facts (XBRL numbers) come from the CSVs, so a new company has no number lookup until its CSV is added.")
    try:
        st.dataframe(stored_documents(), hide_index=True)
    except Exception as e:
        st.info(f"No database yet ({e}). Run `python src/ingest.py` first.")
