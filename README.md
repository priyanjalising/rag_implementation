# RAG Pipeline Benchmark

A Retrieval-Augmented Generation (RAG) pipeline that benchmarks two retrieval strategies on a corpus of technical documents: **raw vector search** versus **AI-enhanced retrieval with query expansion**. The pipeline is built on FAISS for similarity search and sentence-transformers for embeddings, with a mocked Vertex AI interface so it runs end-to-end without GCP credentials.

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [How It Works](#how-it-works)
  - [Document Ingestion](#document-ingestion)
  - [Retrieval Strategies](#retrieval-strategies)
  - [Similarity Metric](#similarity-metric)
- [Outputs](#outputs)
- [Testing](#testing)
- [Configuration](#configuration)
- [Production Migration to Vertex AI](#production-migration-to-vertex-ai)
- [Design Decisions](#design-decisions)
- [Troubleshooting](#troubleshooting)

---

## Overview

This repository compares two retrieval approaches for semantic search over a small corpus of technical documents (`data/sample_documents.txt`):

- **Strategy A — Raw Vector Search**: The user query is embedded directly and matched against document embeddings using cosine similarity.
- **Strategy B — AI-Enhanced Retrieval**: The query is first expanded/rewritten by a generative model (mocked) to inject synonyms, related terms, and domain vocabulary. The expanded query is then embedded and searched.

The benchmark runs both strategies against a fixed set of test queries, prints a side-by-side comparison, writes per-rank scores to logs, exports a JSON dump of all results, and produces a markdown report including a migration plan for Vertex AI Vector Search.

## Key Features

- **Two retrieval strategies** with a shared base class for easy extension.
- **FAISS-backed vector store** with cosine similarity (inner product over L2-normalized vectors) and an alternate Euclidean path.
- **Overlapping sentence-aware chunking** to preserve context across chunk boundaries.
- **Mocked Vertex AI** (`MockTextEmbeddingModel`, `MockGenerativeModel`) so the pipeline runs locally without any cloud credentials.
- **Detailed logging**: per-query result tables, per-rank scores, and per-strategy average scores are written to timestamped log files under `logs/`.
- **Reproducible benchmark output**: JSON dump (`benchmarks/benchmark_results.json`) and markdown report (`benchmarks/benchmark_report.md`).
- **Pytest suite** validating retrieval behavior, query expansion, and mock interfaces.

## Architecture

```
                            ┌─────────────────────────┐
                            │       main.py           │
                            │  (benchmark runner)     │
                            └──────────┬──────────────┘
                                       │
                                       ▼
                          ┌────────────────────────────┐
                          │      RAGPipeline           │
                          │  (orchestrates ingest +    │
                          │   strategy comparison)     │
                          └─────┬────────────┬─────────┘
                                │            │
                ┌───────────────┘            └────────────────┐
                ▼                                             ▼
   ┌────────────────────────┐               ┌─────────────────────────────┐
   │   RawVectorSearch      │               │   AIEnhancedRetrieval       │
   │   (Strategy A)         │               │   (Strategy B)              │
   │                        │               │   - MockGenerativeModel     │
   └──────────┬─────────────┘               │     expands query           │
              │                             └──────────────┬──────────────┘
              │                                            │
              └────────────────┬───────────────────────────┘
                               ▼
                  ┌─────────────────────────────┐
                  │      EmbeddingModel         │
                  │  (MockTextEmbeddingModel    │
                  │   wraps sentence-transformer│
                  │   all-MiniLM-L6-v2, 384-d)  │
                  └──────────────┬──────────────┘
                                 ▼
                  ┌─────────────────────────────┐
                  │       VectorStore           │
                  │   FAISS IndexFlatIP (cosine)│
                  │   or IndexFlatL2 (L2)       │
                  └─────────────────────────────┘
```

## Project Structure

```
rag_assessment/
├── main.py                         # Benchmark runner; writes logs, JSON, and markdown report
├── requirements.txt                # Python dependencies
├── data/
│   └── sample_documents.txt        # Technical document corpus (newline-paragraph separated)
├── src/
│   ├── embedding.py                # EmbeddingModel + Mock Vertex AI embedding/generative models
│   ├── vector_store.py             # FAISS-backed VectorStore with cosine/Euclidean support
│   ├── retrieval.py                # RawVectorSearch and AIEnhancedRetrieval strategies
│   └── rag_pipeline.py             # RAGPipeline orchestrator (chunking, ingest, compare)
├── tests/
│   └── test_retrieval.py           # Pytest suite for retrieval strategies and mocks
├── benchmarks/
│   ├── benchmark_results.json      # Raw per-query, per-rank results (generated)
│   ├── benchmark_report.md         # Human-readable benchmark report (generated)
│   └── retrieval_benchmark.md      # Companion analysis document
└── logs/                           # Timestamped per-run log files (generated)
```

## Installation

### Requirements

- Python 3.10+ (tested on 3.14)
- Windows, macOS, or Linux
- ~500 MB free disk for `sentence-transformers` model weights (downloaded on first run)

### Setup

```powershell
# From the project root
python -m venv .venv
.\.venv\Scripts\Activate.ps1            # PowerShell on Windows
# source .venv/bin/activate             # macOS / Linux

pip install -r requirements.txt
```

The first run downloads the `all-MiniLM-L6-v2` sentence-transformer weights (~80 MB) into the Hugging Face cache.

## Quick Start

Run the full benchmark:

```powershell
python main.py
```

This will:

1. Initialize the pipeline with the mocked Vertex AI embedding model.
2. Load and chunk the documents in `data/sample_documents.txt`.
3. Run three test queries against both strategies.
4. Print a per-query comparison table to the console.
5. Write detailed per-rank scores and averages to a timestamped log file in `logs/`.
6. Persist all results to `benchmarks/benchmark_results.json`.
7. Generate the markdown report at `benchmarks/benchmark_report.md`.

## How It Works

### Document Ingestion

Documents are read from `data/sample_documents.txt`, split on blank lines into paragraphs, then passed through **overlapping sentence-aware chunking** (`RAGPipeline.chunk_documents_overlapping`):

- Sentences are split on `". "` and periods are restored.
- Chunks accumulate sentences until they exceed `chunk_size` (default 500 chars).
- Each new chunk inherits the last `overlap_sentences` (default 2) from the previous chunk, preserving context across boundaries.

Chunks are embedded in a single batch (`EmbeddingModel.embed`) and added to the FAISS index. Embeddings are L2-normalized at insertion time when cosine similarity is in use.

### Retrieval Strategies

Both strategies share the `RetrievalStrategy` base class (`src/retrieval.py:13`) and return `List[Tuple[text, score, metadata]]`.

**Strategy A — `RawVectorSearch` (`src/retrieval.py:25`)**

1. Embed the raw query.
2. Search the FAISS index for the top-`k` nearest neighbors.

**Strategy B — `AIEnhancedRetrieval` (`src/retrieval.py:40`)**

1. Pass the query through `MockGenerativeModel.generate_content`, which returns a deterministic expanded query for known inputs (and a generic expansion otherwise).
2. Embed the *expanded* query.
3. Search the FAISS index for the top-`k` nearest neighbors.

The expansion is mocked but mirrors the shape of a real Vertex AI generative call — swap `MockGenerativeModel` for the real `GenerativeModel` to go live.

### Similarity Metric

**Cosine similarity** is the default, implemented as inner product over L2-normalized vectors (FAISS `IndexFlatIP`). The raw inner product (range `[-1, 1]`) is rescaled to `[0, 1]` for readability in the output.

Rationale:

- **Magnitude invariance** — captures direction, not vector length.
- **Semantic orientation** — angle between sentence embeddings correlates with semantic relatedness.
- **Normalized space** — sentence-transformers already produce comparable-magnitude embeddings.
- **Interpretable** — `0` (orthogonal) to `1` (identical), easy to read.

Euclidean distance is available via `VectorStore(similarity_metric="euclidean")` and is converted to a similarity score via `1 / (1 + distance)`.

## Outputs

### Console

A per-query side-by-side table with the top-3 results from each strategy.

### Logs (`logs/rag_YYYYMMDD_HHMMSS.log`)

Every run writes a timestamped log file containing:

- Pipeline lifecycle events (ingestion, chunk counts, model selection).
- Per-query results table (same as console).
- Per-rank similarity scores for both Strategy A and Strategy B.
- Per-strategy average scores per query.

### Benchmark Artifacts (`benchmarks/`)

- `benchmark_results.json` — full structured results: query, per-strategy results array with rank, truncated text, similarity score, and full text.
- `benchmark_report.md` — human-readable report including methodology, per-query tables, average scores, percent improvement, and a Vertex AI Vector Search migration plan.

## Testing

```powershell
pytest tests/ -v
```

The suite covers:

- `TestRetrievalStrategies` — verifies both strategies return well-shaped results, that AI expansion grows the query, that the generative model is invoked, and that all returned scores lie in `[0, 1]`.
- `TestMockGCPBehavior` — verifies the mock embedding model produces 384-dim numpy arrays and that the mock generative model returns string expansions.

## Configuration

Most knobs live on the constructors and are easy to override:

| Component | Parameter | Default | Notes |
|-----------|-----------|---------|-------|
| `RAGPipeline` | `use_mock` | `True` | Set `False` to use the real `sentence-transformers` model directly (still local; no GCP needed). |
| `RAGPipeline.chunk_documents_overlapping` | `chunk_size` | `500` | Max characters per chunk. |
| `RAGPipeline.chunk_documents_overlapping` | `overlap_sentences` | `2` | Sentences carried into the next chunk. |
| `VectorStore` | `dimension` | `384` | Must match the embedding model (384 for `all-MiniLM-L6-v2`). |
| `VectorStore` | `similarity_metric` | `"cosine"` | Or `"euclidean"`. |
| `RAGPipeline.compare_strategies` | `k` | `3` | Top-k neighbors returned per strategy. |

To benchmark a different corpus, replace `data/sample_documents.txt` (paragraphs separated by blank lines) or pass a different path to `load_sample_data`.

## Production Migration to Vertex AI Vector Search

The mock layer is designed for one-line swaps:

| Mock | Production replacement |
|------|------------------------|
| `MockTextEmbeddingModel` | `vertexai.language_models.TextEmbeddingModel` |
| `MockGenerativeModel` | `vertexai.generative_models.GenerativeModel` |
| Local FAISS `VectorStore` | Vertex AI Vector Search (`MatchingEngineIndex` + `MatchingEngineIndexEndpoint`) |

### Migration Strategy

Vertex AI Vector Search (formerly Matching Engine) is a managed ANN service. Migration is a three-step process:

1. **Upload embeddings to Cloud Storage** as a JSONL file (one record per line, each with an `id` and an `embedding` array). FAISS holds embeddings in process memory; Vector Search ingests them from GCS.
2. **Create and deploy the index.** Choose `create_tree_ah_index` for approximate search (recommended for >10k vectors) or `create_brute_force_index` for exact search on small corpora.
3. **Query the deployed endpoint** with `find_neighbors`, passing the query embedding as a list of floats.

### Worked Example

```python
import json
from google.cloud import aiplatform, storage

class VertexAIVectorStore:
    """Production replacement for the local FAISS VectorStore."""

    def __init__(self, project_id: str, location: str, index_name: str):
        self.project_id = project_id
        self.location = location
        self.index_name = index_name
        aiplatform.init(project=project_id, location=location)

    def upload_embeddings(self, embeddings, ids, gcs_bucket: str, gcs_prefix: str) -> str:
        """Write embeddings to GCS as JSONL — required input format for Vector Search."""
        client = storage.Client(project=self.project_id)
        bucket = client.bucket(gcs_bucket)
        blob = bucket.blob(f"{gcs_prefix}/embeddings.json")

        lines = [
            json.dumps({"id": str(doc_id), "embedding": vec.tolist()})
            for doc_id, vec in zip(ids, embeddings)
        ]
        blob.upload_from_string("\n".join(lines))
        return f"gs://{gcs_bucket}/{gcs_prefix}"

    def create_index(self, contents_delta_uri: str, dimensions: int = 384):
        """Create a tree-AH (ANN) index. Use dimensions=384 for all-MiniLM-L6-v2."""
        return aiplatform.MatchingEngineIndex.create_tree_ah_index(
            display_name=self.index_name,
            contents_delta_uri=contents_delta_uri,
            dimensions=dimensions,
            approximate_neighbors_count=10,
            distance_measure_type="DOT_PRODUCT_DISTANCE",  # cosine over normalized vectors
        )

    def deploy_index(self, index):
        endpoint = aiplatform.MatchingEngineIndexEndpoint.create(
            display_name=f"{self.index_name}-endpoint",
            public_endpoint_enabled=True,
        )
        endpoint.deploy_index(
            index=index,
            deployed_index_id="production_deployment",
            display_name=f"{self.index_name}-deployed",
            min_replica_count=1,
            max_replica_count=3,
        )
        return endpoint

    def search(self, endpoint, query_embedding, num_neighbors: int = 10):
        return endpoint.find_neighbors(
            deployed_index_id="production_deployment",
            queries=[query_embedding.tolist()],  # numpy → list[float]
            num_neighbors=num_neighbors,
        )
```

### Notes on Correctness

- **Distance measure.** Valid values are `SQUARED_L2_DISTANCE`, `L1_DISTANCE`, `COSINE_DISTANCE`, and `DOT_PRODUCT_DISTANCE`. With L2-normalized vectors (as the FAISS store does), `DOT_PRODUCT_DISTANCE` is mathematically equivalent to cosine similarity and tends to be faster on the Vector Search backend.
- **Dimensions must match the embedding model.** This project's 384 is correct for `all-MiniLM-L6-v2`; Vertex's `textembedding-gecko` is 768; `text-embedding-004` is 768. Mixing dimensions silently fails at query time.
- **Index updates are not real-time.** Streaming updates are supported but propagate within minutes; batch updates via a new `contents_delta_uri` take longer. FAISS adds are immediate — plan ingest cadence accordingly.

### Trade-offs vs. Local FAISS

| Concern | Local FAISS | Vertex Vector Search |
|---------|-------------|---------------------|
| Setup | `pip install faiss-cpu` | GCP project, GCS bucket, IAM, billing |
| Index update latency | Immediate (in-process) | Minutes (streaming) to hours (batch) |
| Scalability | Bounded by host RAM | Horizontal; multi-billion vectors |
| Operational burden | Self-managed persistence | Fully managed, autoscaling |
| Cost | Free (compute only) | Per-query + per-hour endpoint cost |
| Best for | Dev, small corpora, CI | Production, large corpora, multi-tenant |

## Design Decisions

- **Mock-first development.** Both Vertex AI surfaces are mocked so contributors can run, test, and benchmark the pipeline with zero cloud setup. The mocks return realistic shapes (384-dim embeddings, string expansions) so swapping in the real SDK is mechanical.
- **Cosine over Euclidean.** Sentence embeddings are normalized and semantically oriented; Euclidean distance is more appropriate for physical/geometric vectors. Both are implemented, but cosine is the default.
- **Overlapping chunking.** Hard-cut chunking loses context at boundaries (the query and the answer can end up in different chunks). A two-sentence overlap is a low-cost mitigation that meaningfully improves recall on boundary-spanning queries.
- **FAISS `IndexFlatIP` rather than an approximate index.** The corpus is small; exhaustive inner product is fast enough and avoids the recall trade-offs of IVF/HNSW. For production with millions of vectors, swap to Vertex Matching Engine (or local HNSW) as described above.
- **Deterministic query expansion in the mock.** The test queries map to hand-written expansions so benchmark results are stable across runs — useful for CI and for comparing pipeline changes without noise from a stochastic LLM.

## Troubleshooting

**`UnicodeEncodeError` on Windows when printing emoji**
`main.py` reconfigures `sys.stdout` to UTF-8 at startup. If you still see encoding errors, run with `PYTHONIOENCODING=utf-8` or use Windows Terminal instead of the legacy console.

**FAISS install fails on Windows**
Use `faiss-cpu` (already pinned in `requirements.txt`). Do not install `faiss-gpu` on Windows — it has no wheels.

**First run is slow**
`sentence-transformers` downloads the `all-MiniLM-L6-v2` weights on first use (~80 MB). Subsequent runs hit the local Hugging Face cache.

**Empty results for every query**
Check that `data/sample_documents.txt` is non-empty and that paragraphs are blank-line separated. The ingestion log line `Created N chunks from M documents` confirms chunking ran.
