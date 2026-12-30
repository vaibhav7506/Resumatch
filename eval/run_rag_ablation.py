"""
Reproducible, CPU-only 2x2 RAG ablation for ResuMatch.

Compares:
  - Chunkers:
      A. fixed_sliding_window  -> reuses app.db.vectorstore.chunk_text (800 chars, 120 overlap)
      B. section_heading_aware -> deterministic resume section/role-heading chunker (max 800 chars)
  - Embedding models (local CPU Hugging Face):
      1. sentence-transformers/all-MiniLM-L6-v2
      2. BAAI/bge-small-en-v1.5

Retrieval path:
  In-memory exact cosine similarity over L2-normalized dense vectors (NumPy matrix multiply),
  returning app.db.vectorstore.RetrievedChunk records. No running PostgreSQL/pgvector instance
  is required for this ablation. Production uses pgvector IVFFlat cosine distance
  (1 - (embedding <=> query_vec)) in app/db/vectorstore.py.

Usage:
  python eval/run_rag_ablation.py
"""

from __future__ import annotations

import json
import os
import platform
import random
import re
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Snapshot whether a real Voyage key was present before injecting import placeholders.
REAL_VOYAGE_KEY_PRESENT = bool(os.environ.get("VOYAGE_API_KEY", "").strip()) and (
    "your-key" not in os.environ.get("VOYAGE_API_KEY", "").lower()
)

# app/core/config.py instantiates Settings() at import time and requires these env vars.
# Populate harmless placeholders strictly when unset so we can reuse production helpers
# (chunk_text, CHUNK_SIZE, CHUNK_OVERLAP, RetrievedChunk) without modifying app/ code
# or calling any external API.
os.environ.setdefault("GROQ_API_KEY", "unused-local-eval-placeholder")
os.environ.setdefault("VOYAGE_API_KEY", "unused-local-eval-placeholder")
os.environ.setdefault("DATABASE_URL", "postgresql://unused:unused@localhost:5432/unused")

from app.core.guardrails import sanitize_input  # noqa: E402
from app.db.vectorstore import CHUNK_OVERLAP, CHUNK_SIZE, RetrievedChunk, chunk_text  # noqa: E402

SEED = 42
EVAL_DIR = Path(__file__).resolve().parent
EVAL_SET_PATH = EVAL_DIR / "rag_eval_set.json"
RESULTS_PATH = EVAL_DIR / "results" / "ablation_results.json"

EMBEDDING_MODELS: list[dict[str, str]] = [
    {
        "id": "sentence-transformers/all-MiniLM-L6-v2",
        "label": "all-MiniLM-L6-v2",
        "query_prefix": "",
        "passage_prefix": "",
        "pricing_note": "$0.00 API cost (local CPU inference; MIT/Apache-2.0 open weights)",
    },
    {
        "id": "BAAI/bge-small-en-v1.5",
        "label": "BAAI/bge-small-en-v1.5",
        "query_prefix": "Represent this sentence for searching relevant passages: ",
        "passage_prefix": "",
        "pricing_note": "$0.00 API cost (local CPU inference; MIT open weights; official BGE query prefix applied)",
    },
]

# Top-level uppercase resume headings recognized by the heading-aware chunker.
SECTION_HEADING_RE = re.compile(
    r"^(SUMMARY|PROFESSIONAL SUMMARY|PROFILE|EXPERIENCE|WORK EXPERIENCE|"
    r"PROJECTS|KEY PROJECTS|SKILLS|TECHNICAL SKILLS|EDUCATION|CERTIFICATIONS|"
    r"PUBLICATIONS|AWARDS)$"
)
# Role headers such as "Senior Backend Engineer | Northstar Ledger | 2022 - Present".
ROLE_SUBHEADING_RE = re.compile(r"^.+\|.+\|.+")
# Pipeline stopwords mirroring app/graph/pipeline.py for the lexical-inflation diagnostic.
PIPELINE_STOPWORDS = {
    "with", "and", "the", "for", "using", "from", "that", "this", "have",
    "experience", "work", "team", "system", "systems", "based", "including",
    "such", "into", "your", "will", "able", "strong", "good", "years",
    "skills", "knowledge", "ability", "various", "some",
}


@dataclass
class IndexedChunk:
    chunk_id: str
    document_id: str
    document_type: str
    chunk_index: int
    section: str
    content: str
    is_redundant_stub: bool = False


def set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(False)
    except Exception:
        pass


def get_system_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count_logical": os.cpu_count(),
        "python_version": platform.python_version(),
        "seed": SEED,
        "device": "cpu",
        "retrieval_path": "in-memory exact cosine similarity (numpy L2-normalized dot product; no Postgres/pgvector required)",
    }
    try:
        import sentence_transformers
        import torch

        info["torch_version"] = torch.__version__
        info["sentence_transformers_version"] = sentence_transformers.__version__
    except Exception:
        pass
    try:
        if platform.system() == "Windows":
            import subprocess

            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                text=True,
                timeout=10,
            ).strip()
            if out:
                info["cpu_model"] = out
            ram_gb = subprocess.check_output(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 2)",
                ],
                text=True,
                timeout=10,
            ).strip()
            if ram_gb:
                info["ram_gb"] = float(ram_gb)
    except Exception:
        pass
    return info


def infer_section_from_text(text: str, full_doc: str) -> str:
    """Best-effort label of the dominant section covered by a fixed-window chunk."""
    headings: list[tuple[int, str]] = []
    pos = 0
    for line in full_doc.splitlines():
        stripped = line.strip()
        if SECTION_HEADING_RE.match(stripped):
            headings.append((pos, stripped))
        pos += len(line) + 1
    idx = full_doc.find(text[:60])
    if idx < 0:
        return "UNKNOWN"
    current = "HEADER"
    for h_pos, h_name in headings:
        if h_pos <= idx:
            current = h_name
        else:
            break
    return current


def chunk_config_a(doc: dict[str, Any], clean_text: str) -> list[IndexedChunk]:
    """Config A: exact production chunker app.db.vectorstore.chunk_text(size=800, overlap=120)."""
    raw_chunks = chunk_text(clean_text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
    indexed: list[IndexedChunk] = []
    prev_content = ""
    for idx, content in enumerate(raw_chunks):
        if not content.strip():
            raise ValueError(f"Empty chunk produced by Config A for {doc['document_id']} idx={idx}")
        is_stub = bool(prev_content) and (content in prev_content)
        indexed.append(
            IndexedChunk(
                chunk_id=f"{doc['document_id']}::A::{idx}",
                document_id=doc["document_id"],
                document_type=doc["document_type"],
                chunk_index=idx,
                section=infer_section_from_text(content, clean_text),
                content=content,
                is_redundant_stub=is_stub,
            )
        )
        prev_content = content
    return indexed


def _split_block_by_lines(heading: str, lines: list[str], max_chars: int) -> list[str]:
    """Split an oversized section/role block at line boundaries while keeping its heading."""
    prefix = f"{heading}\n" if heading else ""
    chunks: list[str] = []
    current: list[str] = []
    current_len = len(prefix)

    for line in lines:
        line_len = len(line) + 1
        if current and current_len + line_len > max_chars:
            chunks.append((prefix + "\n".join(current)).strip())
            # Carry over the last line (1-line overlap) only if it fits cleanly.
            overlap_line = current[-1]
            if len(prefix) + len(overlap_line) + 1 + line_len <= max_chars:
                current = [overlap_line, line]
                current_len = len(prefix) + len(overlap_line) + 1 + line_len
            else:
                current = [line]
                current_len = len(prefix) + line_len
        else:
            current.append(line)
            current_len += line_len

    if current:
        text = (prefix + "\n".join(current)).strip()
        if text and (not chunks or text not in chunks[-1]):
            chunks.append(text)
    return chunks


def chunk_config_b(
    doc: dict[str, Any],
    clean_text: str,
    max_chars: int = CHUNK_SIZE,
) -> list[IndexedChunk]:
    """Config B: section- and role-heading-aware chunker.

    Splits on uppercase resume headings (SUMMARY, EXPERIENCE, PROJECTS, SKILLS, EDUCATION,
    CERTIFICATIONS) and subdivides multi-role EXPERIENCE / multi-entry PROJECTS blocks so each
    role or project stays intact with its parent section heading attached. Never injects
    document IDs or hidden labels.
    """
    raw_lines = clean_text.splitlines()
    blocks: list[tuple[str, list[str]]] = []
    current_heading = "HEADER"
    current_lines: list[str] = []

    def flush() -> None:
        nonlocal current_lines
        trimmed = [ln.rstrip() for ln in current_lines]
        while trimmed and not trimmed[0].strip():
            trimmed.pop(0)
        while trimmed and not trimmed[-1].strip():
            trimmed.pop()
        if trimmed:
            blocks.append((current_heading, trimmed))
        current_lines = []

    for line in raw_lines:
        stripped = line.strip()
        if SECTION_HEADING_RE.match(stripped):
            flush()
            current_heading = stripped
            continue
        if not stripped:
            if current_heading in {"EXPERIENCE", "WORK EXPERIENCE", "PROJECTS", "KEY PROJECTS"} and current_lines:
                current_lines.append("")
            continue
        # Start a new cohesive sub-chunk on each role/project header inside EXPERIENCE or PROJECTS.
        is_new_role = (
            current_heading in {"EXPERIENCE", "WORK EXPERIENCE"}
            and bool(ROLE_SUBHEADING_RE.match(stripped))
            and any(ln.strip() for ln in current_lines)
        )
        is_new_project = (
            current_heading in {"PROJECTS", "KEY PROJECTS"}
            and not stripped.startswith(("-", "•", "*"))
            and bool(current_lines)
            and current_lines[-1].strip() == ""
        )
        if is_new_role or is_new_project:
            flush()
        current_lines.append(stripped)

    flush()

    indexed: list[IndexedChunk] = []
    chunk_idx = 0
    for section, lines in blocks:
        non_empty = [ln for ln in lines if ln.strip()]
        if not non_empty:
            continue
        heading_label = "" if section == "HEADER" else section
        candidate = (f"{heading_label}\n" if heading_label else "") + "\n".join(non_empty)
        pieces = (
            [candidate.strip()]
            if len(candidate) <= max_chars
            else _split_block_by_lines(heading_label, non_empty, max_chars=max_chars)
        )
        for piece in pieces:
            if not piece.strip():
                raise ValueError(f"Empty chunk produced by Config B for {doc['document_id']} idx={chunk_idx}")
            indexed.append(
                IndexedChunk(
                    chunk_id=f"{doc['document_id']}::B::{chunk_idx}",
                    document_id=doc["document_id"],
                    document_type=doc["document_type"],
                    chunk_index=chunk_idx,
                    section=section,
                    content=piece,
                    is_redundant_stub=False,
                )
            )
            chunk_idx += 1
    return indexed


def validate_and_sanitize_corpus(eval_set: dict[str, Any]) -> tuple[dict[str, str], dict[str, Any]]:
    """Run app.core.guardrails.sanitize_input on every resume and verify eval integrity."""
    sanitized_docs: dict[str, str] = {}
    pii_redacted_docs: list[dict[str, Any]] = []
    injection_flagged_docs: list[str] = []
    system_design_intact = True

    for doc in eval_set["documents"]:
        guard = sanitize_input(doc["text"])
        sanitized_docs[doc["document_id"]] = guard.clean_text
        if guard.had_pii:
            pii_redacted_docs.append({"document_id": doc["document_id"], "types": guard.redactions})
        if guard.had_injection_attempt:
            injection_flagged_docs.append(doc["document_id"])
        if "system design" in doc["text"].lower() and "system design" not in guard.clean_text.lower():
            system_design_intact = False

    missing_evidence: list[dict[str, str]] = []
    for q in eval_set["queries"]:
        ev = q["evidence_substring"].lower()
        for doc_id in q["relevant_doc_ids"]:
            if ev not in sanitized_docs[doc_id].lower():
                missing_evidence.append({"query_id": q["query_id"], "doc_id": doc_id, "evidence": q["evidence_substring"]})
    if missing_evidence:
        raise ValueError(f"Evidence substrings missing after sanitization: {missing_evidence}")

    diagnostics = {
        "docs_with_pii_redacted": len(pii_redacted_docs),
        "pii_details": pii_redacted_docs,
        "docs_with_injection_flags": injection_flagged_docs,
        "legitimate_system_design_preserved": system_design_intact,
        "all_evidence_verified_in_sanitized_corpus": True,
    }
    return sanitized_docs, diagnostics


def compute_lexical_inflation_diagnostic(eval_set: dict[str, Any], sanitized_docs: dict[str, str]) -> dict[str, Any]:
    """Check how app/graph/pipeline.py's raw substring matching behaves vs word-boundary matching."""
    examples: list[dict[str, Any]] = []
    probe_terms = ["rest", "react", "java", "api", "node"]
    for term in probe_terms:
        raw_hits = 0
        word_hits = 0
        false_positive_snippets: list[str] = []
        pattern = re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE)
        for doc_id, text in sanitized_docs.items():
            lower = text.lower()
            raw_count = lower.count(term)
            wb_count = len(pattern.findall(text))
            raw_hits += raw_count
            word_hits += wb_count
            if raw_count > wb_count and len(false_positive_snippets) < 3:
                for m in re.finditer(rf"[a-zA-Z0-9-]*{re.escape(term)}[a-zA-Z0-9-]*", text, re.IGNORECASE):
                    word = m.group(0)
                    if word.lower() != term:
                        false_positive_snippets.append(f"{doc_id}: '{word}'")
                        break
        if raw_hits > word_hits:
            examples.append(
                {
                    "term": term,
                    "raw_substring_count": raw_hits,
                    "word_boundary_count": word_hits,
                    "inflated_by": raw_hits - word_hits,
                    "sample_false_matches": false_positive_snippets,
                }
            )
    return {
        "note": "app/graph/pipeline.py score_node uses `w in resume_chunks_text` (raw substring match), which inflates keyword overlap.",
        "examples": examples,
    }


def evaluate_cell(
    chunker_name: str,
    chunks: list[IndexedChunk],
    model_cfg: dict[str, str],
    model: Any,
    queries: list[dict[str, Any]],
) -> dict[str, Any]:
    """Embed corpus once, warm up query path, then measure retrieval metrics and latency."""
    passages = [model_cfg["passage_prefix"] + c.content for c in chunks]
    t0 = time.perf_counter()
    doc_embeddings = model.encode(
        passages,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    ).astype(np.float32)
    corpus_encode_ms = (time.perf_counter() - t0) * 1000.0

    # Extra explicit query warm-up before starting timers.
    _ = model.encode(
        [model_cfg["query_prefix"] + "warm up retrieval query"],
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )

    chunk_split_failures = 0
    for q in queries:
        ev = q["evidence_substring"].lower()
        rel_ids = set(q["relevant_doc_ids"])
        if not any(c.document_id in rel_ids and ev in c.content.lower() for c in chunks):
            chunk_split_failures += 1

    per_query: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    embed_latencies_ms: list[float] = []
    retrieve_latencies_ms: list[float] = []

    ev_r1 = ev_r3 = ev_r5 = 0
    ev_mrr_sum = 0.0
    doc_r1 = doc_r3 = doc_r5 = 0
    doc_mrr_sum = 0.0
    cross_doc_leaks_top1 = 0

    for q in queries:
        rel_ids = set(q["relevant_doc_ids"])
        evidence = q["evidence_substring"].lower()
        q_text = model_cfg["query_prefix"] + q["query"]

        t_start = time.perf_counter()
        q_vec = model.encode(
            [q_text],
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).astype(np.float32)[0]
        t_embed = time.perf_counter()
        scores = doc_embeddings @ q_vec
        order = np.argsort(-scores, kind="stable")
        t_end = time.perf_counter()

        total_ms = (t_end - t_start) * 1000.0
        embed_ms = (t_embed - t_start) * 1000.0
        ret_ms = (t_end - t_embed) * 1000.0
        latencies_ms.append(total_ms)
        embed_latencies_ms.append(embed_ms)
        retrieve_latencies_ms.append(ret_ms)

        if len(order) == 0:
            raise RuntimeError(f"Empty retrieval result for {q['query_id']}")

        first_ev_rank: int | None = None
        first_doc_rank: int | None = None
        for rank_idx, chunk_pos in enumerate(order, start=1):
            c = chunks[int(chunk_pos)]
            is_doc = c.document_id in rel_ids
            if is_doc and first_doc_rank is None:
                first_doc_rank = rank_idx
            if is_doc and evidence in c.content.lower() and first_ev_rank is None:
                first_ev_rank = rank_idx
            if first_ev_rank is not None and first_doc_rank is not None:
                break

        if first_ev_rank is not None:
            if first_ev_rank <= 1:
                ev_r1 += 1
            if first_ev_rank <= 3:
                ev_r3 += 1
            if first_ev_rank <= 5:
                ev_r5 += 1
            ev_mrr_sum += 1.0 / first_ev_rank

        if first_doc_rank is not None:
            if first_doc_rank <= 1:
                doc_r1 += 1
            if first_doc_rank <= 3:
                doc_r3 += 1
            if first_doc_rank <= 5:
                doc_r5 += 1
            doc_mrr_sum += 1.0 / first_doc_rank

        top1_doc = chunks[int(order[0])].document_id
        if top1_doc not in rel_ids:
            cross_doc_leaks_top1 += 1

        top5: list[dict[str, Any]] = []
        for rank_idx, chunk_pos in enumerate(order[:5], start=1):
            c = chunks[int(chunk_pos)]
            rc = RetrievedChunk(
                content=c.content,
                document_id=c.document_id,
                similarity=float(scores[int(chunk_pos)]),
            )
            top5.append(
                {
                    "rank": rank_idx,
                    "chunk_id": c.chunk_id,
                    "document_id": rc.document_id,
                    "section": c.section,
                    "similarity": round(rc.similarity, 4),
                    "is_doc_match": rc.document_id in rel_ids,
                    "is_evidence_match": (rc.document_id in rel_ids) and (evidence in rc.content.lower()),
                    "content_preview": rc.content[:240].replace("\n", " "),
                }
            )

        per_query.append(
            {
                "query_id": q["query_id"],
                "category": q["category"],
                "query": q["query"],
                "expected_doc_ids": q["relevant_doc_ids"],
                "expected_section": q["evidence_section"],
                "expected_evidence": q["evidence_substring"],
                "evidence_rank": first_ev_rank,
                "doc_rank": first_doc_rank,
                "evidence_hit_at_1": first_ev_rank == 1,
                "evidence_hit_at_3": first_ev_rank is not None and first_ev_rank <= 3,
                "evidence_hit_at_5": first_ev_rank is not None and first_ev_rank <= 5,
                "doc_hit_at_1": first_doc_rank == 1,
                "latency_ms": round(total_ms, 3),
                "embed_latency_ms": round(embed_ms, 3),
                "retrieve_latency_ms": round(ret_ms, 3),
                "top_5": top5,
            }
        )

    n = len(queries)
    median_ms = float(np.median(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))
    return {
        "chunker": chunker_name,
        "embedding_model": model_cfg["id"],
        "embedding_label": model_cfg["label"],
        "query_prefix": model_cfg["query_prefix"],
        "num_chunks": len(chunks),
        "avg_chunk_chars": round(float(np.mean([len(c.content) for c in chunks])), 1),
        "redundant_stub_chunks": sum(1 for c in chunks if c.is_redundant_stub),
        "queries_with_split_evidence": chunk_split_failures,
        "corpus_encode_ms": round(corpus_encode_ms, 2),
        "embedding_dim": int(doc_embeddings.shape[1]),
        "metrics_evidence_level": {
            "recall_at_1": round(ev_r1 / n, 4),
            "recall_at_3": round(ev_r3 / n, 4),
            "recall_at_5": round(ev_r5 / n, 4),
            "mrr": round(ev_mrr_sum / n, 4),
            "hits_at_1": ev_r1,
            "hits_at_3": ev_r3,
            "hits_at_5": ev_r5,
        },
        "metrics_document_level": {
            "recall_at_1": round(doc_r1 / n, 4),
            "recall_at_3": round(doc_r3 / n, 4),
            "recall_at_5": round(doc_r5 / n, 4),
            "mrr": round(doc_mrr_sum / n, 4),
            "hits_at_1": doc_r1,
            "hits_at_3": doc_r3,
            "hits_at_5": doc_r5,
        },
        "cross_doc_leaks_top1": cross_doc_leaks_top1,
        "latency_ms": {
            "median": round(median_ms, 2),
            "p95": round(p95_ms, 2),
            "mean": round(float(np.mean(latencies_ms)), 2),
            "embed_median": round(float(np.median(embed_latencies_ms)), 2),
            "retrieve_median": round(float(np.median(retrieve_latencies_ms)), 3),
        },
        "est_cost_per_1k": "$0.00 (local CPU)",
        "est_1k_query_wall_time_s": round((median_ms * 1000.0) / 1000.0, 1),
        "pricing_note": model_cfg["pricing_note"],
        "per_query": per_query,
    }


def main() -> None:
    set_reproducible_seed(SEED)
    eval_set = json.loads(EVAL_SET_PATH.read_text(encoding="utf-8"))
    sanitized_docs, guardrail_diag = validate_and_sanitize_corpus(eval_set)
    lexical_diag = compute_lexical_inflation_diagnostic(eval_set, sanitized_docs)

    chunk_sets: dict[str, list[IndexedChunk]] = {
        "fixed_sliding_window": [],
        "section_heading_aware": [],
    }
    for doc in eval_set["documents"]:
        clean = sanitized_docs[doc["document_id"]]
        chunk_sets["fixed_sliding_window"].extend(chunk_config_a(doc, clean))
        chunk_sets["section_heading_aware"].extend(chunk_config_b(doc, clean))

    chunker_stats = {
        name: {
            "num_chunks": len(clist),
            "min_chars": min(len(c.content) for c in clist),
            "max_chars": max(len(c.content) for c in clist),
            "avg_chars": round(float(np.mean([len(c.content) for c in clist])), 1),
            "redundant_stub_chunks": sum(1 for c in clist if c.is_redundant_stub),
            "stub_examples": [
                {"chunk_id": c.chunk_id, "chars": len(c.content), "preview": c.content[:120]}
                for c in clist
                if c.is_redundant_stub
            ][:3],
        }
        for name, clist in chunk_sets.items()
    }

    from sentence_transformers import SentenceTransformer

    system_info = get_system_info()
    print(f"Python {system_info['python_version']} | Device: {system_info['device']} | Seed: {SEED}")
    print(f"Corpus: {len(eval_set['documents'])} synthetic resumes | Queries: {len(eval_set['queries'])}")
    print(f"Chunker stats: {json.dumps(chunker_stats, indent=2)}")

    cells: list[dict[str, Any]] = []
    model_load_info: list[dict[str, Any]] = []

    for model_cfg in EMBEDDING_MODELS:
        print(f"\nLoading {model_cfg['id']} on CPU...")
        t_load = time.perf_counter()
        model = SentenceTransformer(model_cfg["id"], device="cpu")
        # Full model warm-up BEFORE timing any cell queries.
        _ = model.encode(
            [model_cfg["query_prefix"] + "initial warmup sentence for cpu inference"],
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        load_ms = (time.perf_counter() - t_load) * 1000.0
        model_load_info.append(
            {
                "id": model_cfg["id"],
                "load_and_warmup_ms": round(load_ms, 1),
            }
        )
        print(f"Loaded + warmed up {model_cfg['label']} in {load_ms:.0f} ms")

        for chunker_name, chunks in chunk_sets.items():
            cell = evaluate_cell(chunker_name, chunks, model_cfg, model, eval_set["queries"])
            cells.append(cell)
            em = cell["metrics_evidence_level"]
            dm = cell["metrics_document_level"]
            print(
                f"  [{chunker_name} x {model_cfg['label']}] "
                f"Ev R@1={em['recall_at_1']:.3f} R@3={em['recall_at_3']:.3f} R@5={em['recall_at_5']:.3f} MRR={em['mrr']:.3f} | "
                f"Doc R@1={dm['recall_at_1']:.3f} | "
                f"med={cell['latency_ms']['median']:.2f}ms p95={cell['latency_ms']['p95']:.2f}ms | "
                f"chunks={cell['num_chunks']} stubs={cell['redundant_stub_chunks']} split_ev={cell['queries_with_split_evidence']}"
            )

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "system_info": system_info,
        "dataset_metadata": eval_set["metadata"],
        "api_keys_available": {
            "voyage_api_key_configured": REAL_VOYAGE_KEY_PRESENT,
            "note": (
                "VOYAGE_API_KEY was present in environment, but this CPU-only ablation compares two local Hugging Face models."
                if REAL_VOYAGE_KEY_PRESENT
                else "No VOYAGE_API_KEY configured in environment/.env; ran two local Hugging Face CPU models instead of inventing or mocking API results."
            ),
        },
        "chunker_configs": {
            "fixed_sliding_window": {
                "source": "app.db.vectorstore.chunk_text",
                "chunk_size_chars": CHUNK_SIZE,
                "chunk_overlap_chars": CHUNK_OVERLAP,
                **chunker_stats["fixed_sliding_window"],
            },
            "section_heading_aware": {
                "source": "eval.run_rag_ablation.chunk_config_b",
                "max_chunk_size_chars": CHUNK_SIZE,
                "oversized_section_overlap": "1 line (with section heading prefix preserved)",
                **chunker_stats["section_heading_aware"],
            },
        },
        "guardrail_diagnostics": guardrail_diag,
        "lexical_score_inflation_diagnostic": lexical_diag,
        "model_load_info": model_load_info,
        "cells": cells,
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved full results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
