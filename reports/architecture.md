# System Architecture – Financial Multi-Document Investigation System

> Draft v1 (11 Dec 2026). Letters in brackets refer to the exam requirements (A–G).

```mermaid
flowchart TD
    %% ---------- INGESTION ----------
    subgraph ING["1. Document processing (A)"]
        U["Upload / data/raw<br/>PDF · HTML · CSV"] --> L["Format loaders<br/>PyMuPDF · BeautifulSoup · pandas"]
        L --> C["Cleaning + chunking"]
        C --> DC["Document classifier<br/>(10-K, 10-Q, press release, financial table)"]
        DC --> DD["Near-duplicate detection<br/>MinHash + LSH"]
        DD --> NER["Entity + relation extraction<br/>spaCy NER + rules"]
        NER --> MD[("Metadata store<br/>company · period · doc type · source")]
    end

    %% ---------- INDEXES ----------
    subgraph IDX["2. Indexes (incremental add, no full rebuild)"]
        BM["BM25 index<br/>written from scratch"]
        VEC["Vector index<br/>sentence embeddings + FAISS"]
        KG["Entity graph<br/>networkx"]
    end
    MD --> BM
    MD --> VEC
    MD --> KG

    %% ---------- QUERY ----------
    subgraph QRY["3. Query understanding (B, C, D)"]
        Q["User question"] --> IC["Intent classifier<br/>fine-tuned DistilBERT<br/>(baseline: TF-IDF + LogReg)"]
        IC --> R{"Adaptive router<br/>exact / semantic /<br/>temporal / relationship"}
        R -->|complex| QD["Query decomposer<br/>→ sub-questions"]
        R -->|simple| RET
        QD --> RET["Retrieval<br/>BM25 · dense · graph · hybrid (RRF)"]
    end
    BM --> RET
    VEC --> RET
    KG --> RET

    %% ---------- REASONING ----------
    subgraph RSN["4. Evidence intelligence (D, E)"]
        RET --> EP["Evidence pool<br/>combined from all sub-questions"]
        EP --> CD["Contradiction detection<br/>NLI model + period / entity / unit checks"]
    end

    %% ---------- ANSWER ----------
    subgraph ANS["5. Answer + self-verification (F)"]
        CD --> G["Answer generator<br/>local LLM via Ollama"]
        G --> V{"Claim verifier<br/>NLI: claim vs evidence"}
        V -->|unsupported / missing| RET
        V -->|still unsupported| AB["Abstain"]
        V -->|supported| OUT["Structured answer<br/>✔ supported facts · ⚠ conflicts ·<br/>↪ inferences · ? missing info · sources"]
    end

    %% ---------- UI ----------
    OUT --> UI["Streamlit app<br/>upload · ask · inspect evidence · compare retrievers"]
    AB --> UI
    UI --> Q
    UI --> U

    %% ---------- EVALUATION ----------
    subgraph EV["6. Evaluation (G + section 5) – offline"]
        ES["50 test questions<br/>+ verified answers + sources"] --> M["Metrics: Recall@k, MRR,<br/>answer accuracy, faithfulness, latency"]
        M --> EX["Experiments: chunk size, top-k,<br/>embedding model, LLM size,<br/>FAISS exact vs HNSW"]
        M --> ABL["Ablation: system without<br/>router / verifier"]
    end
```

## Flow in one paragraph
Documents are loaded, chunked, classified, de-duplicated and tagged with entities and metadata, then added to three indexes. A question is classified by intent, routed to the best retrieval method (or split into sub-questions), and the combined evidence is checked for contradictions. A local LLM drafts the answer, an NLI verifier checks every claim against the evidence, and the system either retrieves again, abstains, or returns a structured answer with sources.
