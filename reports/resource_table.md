# Resource table (Part G)

Laptop: Lenovo Legion Pro 5 16, Ryzen 9, 32 GB RAM, RTX 5070 laptop GPU, Windows 11. All numbers are from one machine and one run; small samples are noted. Dev questions only.

## Language model (answer generation)
| model | questions | mean_s | median_s | max_s | mean_answer_words | disk_size |
|---|---|---|---|---|---|---|
| gemma3:1b | 10 | 2.9 | 2.3 | 8.2 | 12.7 | 806 MB |
| qwen2.5:3b | 10 | 2.6 | 2.6 | 3.1 | 28.3 | 1.9 GB |
| qwen2.5:7b | 10 | 3.3 | 3.2 | 4.0 | 30.5 | 4.7 GB (4.8 GB loaded, 100% GPU) |

Time covers the model call only (10 fixed dev questions, warm model, retrieval excluded). gemma4:26b (18 GB (crashed under Ollama: CUDA error)) could not be run.

## Embedding models (plain BM25 + dense fusion)
| model | dims | max_tokens | truncated_chunks | build_s | chunks_per_s | index_MB | peak_gpu_MB | dense_Hit@1 | dense_Hit@5 | dense_MRR@10 | dense_Recall@10 | hybrid_Hit@1 | hybrid_Hit@5 | hybrid_MRR@10 | hybrid_Recall@10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bge-small | 384 | 512 | 0.005 | 19.3 | 250 | 7.4 | 765 | 0.516 | 0.742 | 0.617 | 0.839 | 0.645 | 0.742 | 0.696 | 0.871 |
| minilm-l6 | 384 | 256 | 0.796 | 5.1 | 939 | 7.4 | 541 | 0.258 | 0.581 | 0.397 | 0.71 | 0.548 | 0.71 | 0.623 | 0.774 |
| bge-base | 768 | 512 | 0.005 | 50.3 | 96 | 14.8 | 1900 | 0.581 | 0.806 | 0.652 | 0.871 | 0.71 | 0.839 | 0.75 | 0.839 |

Query latency was dropped from this table: the first run used a clock that was too coarse. MiniLM truncates most chunks (256-token limit).

## Embedding models in the full pipeline (router, graph, year rule)
| dense_model | Hit@1 | Hit@5 | MRR@10 | Recall@10 | search_ms_median |
|---|---|---|---|---|---|
| bge-small | 0.71 | 0.806 | 0.752 | 0.871 | 11.3 |
| bge-base | 0.71 | 0.871 | 0.761 | 0.871 | 9.0 |

Decision: keep bge-small. bge-base gained less than the 0.02 MRR@10 bar set in advance.

## FAISS exact vs HNSW
| set | n_vectors | index | efSearch | build_s | size_MB | search_ms_median | neighbour_recall@10 | dev_MRR@10 |
|---|---|---|---|---|---|---|---|---|
| real | 4833 | exact |  | 0.0 | 7.4 | 0.149 | 1.0 | 0.614 |
| real | 4833 | hnsw | 16.0 | 0.3 | 8.7 | 0.014 | 0.958 | 0.577 |
| real | 4833 | hnsw | 64.0 | 0.3 | 8.7 | 0.036 | 0.996 | 0.614 |
| real | 4833 | hnsw | 128.0 | 0.3 | 8.7 | 0.068 | 0.999 | 0.614 |
| synthetic 50k | 50000 | exact |  | 0.0 | 76.8 | 1.478 | 1.0 |  |
| synthetic 50k | 50000 | hnsw | 16.0 | 5.9 | 90.4 | 0.04 | 0.884 |  |
| synthetic 50k | 50000 | hnsw | 64.0 | 5.9 | 90.4 | 0.111 | 0.978 |  |
| synthetic 50k | 50000 | hnsw | 128.0 | 5.9 | 90.4 | 0.185 | 0.991 |  |
| synthetic 200k | 200000 | exact |  | 0.0 | 307.2 | 7.131 | 1.0 |  |
| synthetic 200k | 200000 | hnsw | 16.0 | 28.4 | 361.6 | 0.05 | 0.727 |  |
| synthetic 200k | 200000 | hnsw | 64.0 | 28.4 | 361.6 | 0.128 | 0.902 |  |
| synthetic 200k | 200000 | hnsw | 128.0 | 28.4 | 361.6 | 0.255 | 0.942 |  |

'synthetic' rows are the real vectors copied with noise: a speed trend, not a recall guarantee. Decision: exact search at this size.

## NLI model size
| model | params_M | load_s | peak_gpu_MB | pairs_per_s_batch32 | ms_per_pair_single_median | ms_per_answer_sentence_6_windows |
|---|---|---|---|---|---|---|
| nli_small | 142 | 1.5 | 1141 | 490 | 11.0 | 66 |
| nli_base | 184 | 1.7 | 1410 | 238 | 14.1 | 85 |

140 text pairs; throughput is rough.

## PDF page-quality threshold
| threshold | dropped_pages | dropped_share | false_drops | misses | errors |
|---|---|---|---|---|---|
| 0.25 | 29 | 0.071 | 27 | 18 | 45 |
| 0.3 | 9 | 0.022 | 8 | 19 | 27 |
| 0.35 | 1 | 0.002 | 0 | 19 | 19 |
| 0.4 | 1 | 0.002 | 0 | 19 | 19 |
| 0.45 | 0 | 0.0 | 0 | 20 | 20 |
| 0.5 | 0 | 0.0 | 0 | 20 | 20 |

Only 'false_drops' is informative; 'misses' is inflated by the way the reference was built.
