# ResuMatch RAG Ablation Benchmark (CPU-Only, 2x2)

A reproducible, CPU-only evaluation comparing **chunking strategy** (`fixed_sliding_window` vs. `section_heading_aware`) × **open-source embedding model** (`sentence-transformers/all-MiniLM-L6-v2` vs. `BAAI/bge-small-en-v1.5`) without modifying production code, schemas, or Docker images.

All saved metrics and per-query rankings live in [`eval/results/ablation_results.json`](eval/results/ablation_results.json).

## 1. Experiment Setup

| Parameter | Value |
|---|---|
| OS | Microsoft Windows 11 Pro (`10.0.26200`, AMD64) |
| CPU | `Intel(R) Core(TM) i5-10210U CPU @ 1.60GHz` (4 cores / 8 logical processors) |
| RAM | `7.84 GB` |
| Python / ML Stack | Python `3.11.9`, `torch 2.16.0+cpu`, `sentence-transformers 6.3.0`, CPU device only |
| Random Seed | `42` (`random`, `numpy`, `torch`) |
| Retrieval Path | In-memory exact cosine similarity (NumPy L2-normalized dot product returning `app.db.vectorstore.RetrievedChunk`). No running PostgreSQL/`pgvector` instance required; production uses `pgvector` IVFFlat cosine distance (`1 - (embedding <=> %s)`). |
| Corpus | **12 synthetic resumes** (`1,528`–`1,868` raw chars each), pre-processed with `app.core.guardrails.sanitize_input` (redacted synthetic `EMAIL`, `PHONE`, and `ADDRESS` in 12/12 docs; preserved legitimate `"system design"` text; 0 injection flags). |
| Queries | **36 synthetic target JD queries** (3 per resume, paraphrased to reduce exact-keyword leakage and include seniority, stack, and domain near-misses; 32 target `EXPERIENCE`, 4 target `PROJECTS`). |
| Chunker A — `fixed_sliding_window` | Reuses `app.db.vectorstore.chunk_text` verbatim (`CHUNK_SIZE = 800` chars, `CHUNK_OVERLAP = 120` chars) → **36 chunks** (min `162`, max `800`, avg `649.0` chars; `0` redundant stubs on this corpus; `0` split evidence spans). |
| Chunker B — `section_heading_aware` | `eval.run_rag_ablation.chunk_config_b` — splits on uppercase resume headings and role/project subheadings (`max_chars = 800`, 1-line overlap only if a block exceeds 800 chars, heading prefix retained) → **87 chunks** (min `51`, max `656`, avg `235.3` chars; `0` redundant stubs; `0` split evidence spans). |
| Embedding Model 1 | `sentence-transformers/all-MiniLM-L6-v2` (384-dim, no query prefix, warmed up before timing; load + warm-up `43231.0 ms` incl. first download). |
| Embedding Model 2 | `BAAI/bge-small-en-v1.5` (384-dim, CLS pooling, official query prefix `"Represent this sentence for searching relevant passages: "` applied to queries only; load + warm-up `38885.0 ms` incl. first download). |
| API Keys Available | No `VOYAGE_API_KEY` configured in `.env` or environment, so two local CPU Hugging Face models were compared instead of mocking or inventing Voyage AI (`voyage-3`) results. |

> **Dataset caveat:** [`eval/rag_eval_set.json`](eval/rag_eval_set.json) is **100% synthetic and self-labeled** (no real third-party personal data). Primary metrics below are **evidence-grounded chunk retrieval** (a retrieved chunk counts as a hit only if `document_id` matches **and** the ground-truth `evidence_substring` appears inside that chunk). With one relevant evidence anchor per query, `Recall@k` equals `Hit@k`.

## 2. 2x2 Ablation Results (Evidence-Grounded Chunk Retrieval)

| Chunker | Embedding Model | Recall@1 | Recall@3 | Recall@5 | MRR | Median Latency (ms) | p95 Latency (ms) | Est. Cost / 1k |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `fixed_sliding_window` | `sentence-transformers/all-MiniLM-L6-v2` | `0.6944` | `0.8889` | `0.9444` | `0.8072` | `40.32` | `51.01` | `$0.00 (local CPU)` |
| `section_heading_aware` | `sentence-transformers/all-MiniLM-L6-v2` | `0.6389` | `0.8333` | `0.9444` | `0.7581` | `30.18` | `64.96` | `$0.00 (local CPU)` |
| `fixed_sliding_window` | `BAAI/bge-small-en-v1.5` | `0.5278` | `0.7778` | `0.8611` | `0.6676` | `56.12` | `77.46` | `$0.00 (local CPU)` |
| `section_heading_aware` | `BAAI/bge-small-en-v1.5` | `0.3611` | `0.6389` | `0.7778` | `0.5265` | `72.14` | `139.02` | `$0.00 (local CPU)` |

*Latency covers single-query CPU embedding + in-memory cosine similarity ranking (retrieval itself was `0.072–0.100 ms` median; query embedding accounts for >99% of latency). Local API cost is `$0.00` per 1,000 queries/docs; at the winning cell's `40.32 ms` median latency, 1,000 sequential single-query requests take roughly `40.3 s` on this laptop CPU (excluding corpus ingestion and process startup).*

**Document-level companion metrics (from `ablation_results.json`, ignoring which section chunk ranked first):**
- `fixed_sliding_window` × `all-MiniLM-L6-v2`: `Doc R@1 = 0.8611`, `Doc R@3 = 0.9444`, `Doc R@5 = 0.9722`, `Doc MRR = 0.9074` (`5` top-1 cross-doc leaks)
- `section_heading_aware` × `all-MiniLM-L6-v2`: `Doc R@1 = 0.8611`, `Doc R@3 = 0.9722`, `Doc R@5 = 1.0000`, `Doc MRR = 0.9190` (`5` top-1 cross-doc leaks)
- `fixed_sliding_window` × `BAAI/bge-small-en-v1.5`: `Doc R@1 = 0.6667`, `Doc R@3 = 0.9167`, `Doc R@5 = 0.9444`, `Doc MRR = 0.7952` (`12` top-1 cross-doc leaks)
- `section_heading_aware` × `BAAI/bge-small-en-v1.5`: `Doc R@1 = 0.6667`, `Doc R@3 = 0.9167`, `Doc R@5 = 1.0000`, `Doc MRR = 0.7986` (`12` top-1 cross-doc leaks)

## 3. Three Concrete Failure Examples (from `ablation_results.json`)

1. **`q08` — Cross-document event-pipeline distractor** (`fixed_sliding_window` × `all-MiniLM-L6-v2`)
   - **Query:** `"Ensuring reliable event publication from financial database commits to downstream audit streams"`
   - **Expected match:** `res_03_sr_backend_java` (`EXPERIENCE`, evidence: `"transactional outbox pattern with Debezium CDC"`) — actual rank: `evidence_rank = 4`, `doc_rank = 2`.
   - **Retrieved top-1:** `res_06_data_eng::A::2` (`PROJECTS`/`SKILLS`, similarity `0.4663`): `"...dating YAML dbt schema contracts against upstream JSON event fixtures inside pull-request checks. SKILLS SQL, Python, dbt, Snowflake, Apache Airflow, PySpark, Apache Kafka..."`
   - **Likely cause:** Heavy paraphrase omitted `"outbox"` / `"Debezium"` / `"Java"`, so the dense model gravitated toward the chunk densely packed with `"event"` and `"Kafka"` keywords from a data-engineering resume.

2. **`q24` — Cross-document keyword overlap** (`fixed_sliding_window` × `all-MiniLM-L6-v2`)
   - **Query:** `"Eliminating slow nested API queries using batching loaders and targeted database indexing"`
   - **Expected match:** `res_08_fullstack_node` (`EXPERIENCE`, evidence: `"GraphQL dataloader batching"`) — actual rank: `evidence_rank = 12`, `doc_rank = 12`.
   - **Retrieved top-1:** `res_01_sr_backend_py::A::1` (`EXPERIENCE`, similarity `0.4270`): `"and targeted PostgreSQL composite indexing. - Designed idempotent Kafka consumer groups for settlement ledger events..."`
   - **Likely cause:** The query omitted `"GraphQL"` while sharing the exact phrase `"targeted ... database indexing"` with `res_01_sr_backend_py`, pulling a senior Python backend chunk well ahead of the full-stack GraphQL chunk.

3. **`q17` — Short-`PROJECTS` chunk hubness in `BAAI/bge-small-en-v1.5`** (`section_heading_aware` × `BAAI/bge-small-en-v1.5`)
   - **Query:** `"Real-time clickstream ingestion pipelines landing streaming data into open lakehouse table formats"`
   - **Expected match:** `res_06_data_eng` (`EXPERIENCE`, evidence: `"Apache Iceberg tables"`) — actual rank: `evidence_rank = 8`, `doc_rank = 2`.
   - **Retrieved top-1:** `res_03_sr_backend_java::B::4` (`PROJECTS`, similarity `0.7165`): `"PROJECTS OutboxBench - Benchmark harness comparing Kafka producer acks, batch sizes, and PostgreSQL WAL throughput using Java virtual threads."`
   - **Likely cause:** On 87 short heading-split chunks, CLS-pooled `BAAI/bge-small-en-v1.5` exhibited strong short-chunk hubness: **`19/36` top-1 hits were `PROJECTS` chunks** (and `6/36` were `SUMMARY`), even though only `4/36` queries targeted `PROJECTS`. A diagnostic check confirmed `pooling_mode = "cls"` loaded properly and the official query prefix helped (`0.3611` vs. `0.2222` Ev R@1 without prefix), so this reflects model-to-chunk-length sensitivity rather than a loader misconfiguration.

## 4. Why the Winner Won (and Honest Caveats)

- **Quality:** `fixed_sliding_window` × `sentence-transformers/all-MiniLM-L6-v2` won every primary evidence-level metric (`Recall@1 = 0.6944`, `Recall@3 = 0.8889`, `Recall@5 = 0.9444`, `MRR = 0.8072`). Two structural effects explain why:
  1. **Larger chunks (`649.0` vs. `235.3` chars) keep evidence next to context** without producing standalone `SUMMARY` or 1-bullet `PROJECTS` chunks that outcompete `EXPERIENCE` bullets inside the same resume. In `section_heading_aware` × `all-MiniLM-L6-v2`, `7/36` top-1 results were `SUMMARY` chunks from the *correct* resume—raising `Doc R@5` to `1.0000` (`Doc MRR = 0.9190`) while lowering `Evidence R@1` to `0.6389`.
  2. **`all-MiniLM-L6-v2` handled heterogeneous resume chunks better than `BAAI/bge-small-en-v1.5`** (+`0.1666` Ev R@1 on Config A, +`0.2778` on Config B), avoiding the `PROJECTS` hubness collapse observed with `bge-small-en-v1.5`.
- **Latency & Cost:** Both models run at `$0.00` API cost locally on CPU. `all-MiniLM-L6-v2` was also faster than `bge-small-en-v1.5` (`40.32 ms` vs. `56.12 ms` median; `51.01 ms` vs. `77.46 ms` p95 on Config A). `section_heading_aware` × `all-MiniLM-L6-v2` had a slightly lower median (`30.18 ms`, shorter average input tokens) but higher `p95` (`64.96 ms`).
- **Repo-specific bug patterns observed during audit (no prod code modified):**
  - `app/db/vectorstore.py:chunk_text` can emit a tiny redundant trailing stub chunk when `0 < len(text) % (size - overlap) <= overlap` (not triggered by these 12 resume lengths, so `redundant_stub_chunks = 0`, but worth fixing if changing chunk sizes).
  - `app/graph/pipeline.py:score_node` uses raw substring matching (`w in resume_chunks_text`): on this corpus `"java"` matched `"JavaScript"` (`5` raw vs. `3` word-boundary hits) and `"api"` matched `"APIs"`/`"FastAPI"` (`33` raw vs. `9` word-boundary hits).
  - `app/db/vectorstore.py:retrieve_similar` omits `document_id` filtering (unlike `retrieve_similar_batch`), which is why our corpus-wide run exposes `5–12` top-1 cross-document leaks.
- **Limitations of a 36-pair synthetic eval set:** Each query represents `2.78%` (`1/36`) of Recall@k—a 1–2 query swing is within noise. Resumes here are clean plain text (~1.7 KB) without PDF/OCR layout noise, multi-column formatting, or real candidate phrasing. Results also do **not** reflect production `voyage-3` embeddings or `pgvector` IVFFlat approximate nearest-neighbor recall. Before making production changes, expand to 100+ human-labeled real (anonymized) resume/JD pairs and test a `~500–800` char heading-aware variant (without tiny standalone `PROJECTS`/`SUMMARY` chunks) plus hybrid BM25/reranking.

## 5. Reproduce

```powershell
# 1. Create an isolated virtual environment (Python 3.11+)
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Install CPU-only PyTorch and evaluation dependencies
.\venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2.0"
.\venv\Scripts\python.exe -m pip install -r eval/requirements-eval.txt

# 3. Run the 2x2 ablation on CPU (downloads Hugging Face weights on first run)
.\venv\Scripts\python.exe eval/run_rag_ablation.py
```

Outputs are written to `eval/results/ablation_results.json`.
