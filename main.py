"""Main execution script for RAG pipeline benchmarking"""

import json
import logging
import os
import sys
from datetime import datetime
from tabulate import tabulate
from src.rag_pipeline import RAGPipeline

# Ensure stdout can render non-ASCII output on Windows consoles (cp1252 default).
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

os.makedirs("logs", exist_ok=True)
log_filename = os.path.join("logs", f"rag_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(log_filename, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
    force=True,
)
logger = logging.getLogger(__name__)
logger.info(f"Logging to {log_filename}")


def load_sample_data(filepath: str = "data/sample_documents.txt"):
    """Load sample documents from file"""
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Split into paragraphs
    documents = [para.strip() for para in content.split('\n\n') if para.strip()]
    return documents


def run_benchmark():
    """Run benchmark comparing both retrieval strategies"""
    
    # Initialize pipeline
    logger.info("Initializing RAG Pipeline...")
    pipeline = RAGPipeline(use_mock=True)
    
    # Load and ingest documents
    logger.info("Loading sample documents...")
    documents = load_sample_data()
    
    logger.info("Ingesting documents...")
    pipeline.ingest(documents)
    
    # Test queries
    test_queries = [
        "How does the system handle peak load?",
        "What are the security implications of the architecture?",
        "How does the caching mechanism improve performance?"
    ]
    
    # Run comparisons
    results = []
    for query in test_queries:
        logger.info(f"\n{'='*30}")
        logger.info(f"Benchmarking query: {query}")
        logger.info(f"{'='*30}")
        
        comparison = pipeline.compare_strategies(query, k=3)
        results.append(comparison)
        
        # Print formatted results
        print(f"\n📊 Results for: {query}\n")

        # Prepare table data
        table_data = []
        for i in range(3):
            result_a = comparison['strategy_a']['results'][i] if i < len(comparison['strategy_a']['results']) else None
            result_b = comparison['strategy_b']['results'][i] if i < len(comparison['strategy_b']['results']) else None

            table_data.append([
                i+1,
                result_a['text'][:100] + "..." if result_a else "N/A",
                result_a['similarity_score'] if result_a else "N/A",
                result_b['text'][:100] + "..." if result_b else "N/A",
                result_b['similarity_score'] if result_b else "N/A"
            ])

        results_table = tabulate(
            table_data,
            headers=["Rank", "Strategy A (Raw)", "Score A", "Strategy B (AI-Enhanced)", "Score B"],
            tablefmt="grid"
        )
        print(results_table)
        print("\n" + "="*30 + "\n")

        logger.info(f"Results for: {query}\n{results_table}")
        for i, result in enumerate(comparison['strategy_a']['results'], start=1):
            logger.info(f"Strategy A rank {i} score: {result['similarity_score']}")
        for i, result in enumerate(comparison['strategy_b']['results'], start=1):
            logger.info(f"Strategy B rank {i} score: {result['similarity_score']}")

        results_a = comparison['strategy_a']['results']
        results_b = comparison['strategy_b']['results']
        avg_a = sum(r['similarity_score'] for r in results_a) / len(results_a) if results_a else 0.0
        avg_b = sum(r['similarity_score'] for r in results_b) / len(results_b) if results_b else 0.0
        logger.info(f"Average score - Strategy A: {avg_a:.4f}, Strategy B: {avg_b:.4f}")
    
    # Save detailed results to JSON
    os.makedirs("benchmarks", exist_ok=True)
    with open("benchmarks/benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    
    return results


def generate_benchmark_markdown(results):
    """Generate markdown report from results"""
    
    markdown = """# Retrieval Benchmark Report

## Overview

This report compares two retrieval strategies for semantic search:

- **Strategy A (Raw Vector Search)**: Direct embedding-based similarity search
- **Strategy B (AI-Enhanced Retrieval)**: Query expansion using generative AI before embedding

## Similarity Metric Choice

**Selected Metric: Cosine Similarity**

### Rationale:
- **Magnitude invariance**: Cosine similarity focuses on direction, not magnitude of vectors
- **Better for semantic meaning**: Text embeddings capture semantic orientation; angle between vectors represents semantic similarity
- **Normalized space**: Works well with normalized embeddings common in sentence transformers
- **Interpretability**: Results range from -1 to 1 (mapped to 0-1), making comparison intuitive

### Alternative Considered: Euclidean Distance
- Sensitive to vector magnitudes
- Less effective for high-dimensional semantic spaces
- Would be preferred for geographic or physical measurements

## Benchmark Results

"""

    for result in results:
        markdown += f"""
### Query: "{result['query']}"

| Rank | Strategy A (Raw Vector Search) | Score A | Strategy B (AI-Enhanced Retrieval) | Score B |
|------|-------------------------------|---------|-------------------------------------|---------|
"""
        for i in range(3):
            res_a = result['strategy_a']['results'][i] if i < len(result['strategy_a']['results']) else None
            res_b = result['strategy_b']['results'][i] if i < len(result['strategy_b']['results']) else None
            
            text_a = res_a['text'][:80] + "..." if res_a else "N/A"
            score_a = res_a['similarity_score'] if res_a else "N/A"
            text_b = res_b['text'][:80] + "..." if res_b else "N/A"
            score_b = res_b['similarity_score'] if res_b else "N/A"
            
            markdown += f"| {i+1} | {text_a} | {score_a} | {text_b} | {score_b} |\n"
        
        markdown += f"""
**Analysis:**
"""
        
        # Add analysis
        results_a = result['strategy_a']['results']
        results_b = result['strategy_b']['results']
        avg_score_a = sum(r['similarity_score'] for r in results_a) / len(results_a) if results_a else 0.0
        avg_score_b = sum(r['similarity_score'] for r in results_b) / len(results_b) if results_b else 0.0
        improvement = ((avg_score_b - avg_score_a) / avg_score_a * 100) if avg_score_a else 0.0

        markdown += "\n**Per-Rank Scores:**\n\n"
        for i, res in enumerate(results_a, start=1):
            markdown += f"- Strategy A rank {i} score: {res['similarity_score']}\n"
        for i, res in enumerate(results_b, start=1):
            markdown += f"- Strategy B rank {i} score: {res['similarity_score']}\n"

        markdown += f"""
- **Average score - Strategy A**: {avg_score_a:.4f}
- **Average score - Strategy B**: {avg_score_b:.4f}
- **Improvement**: {improvement:.1f}% higher relevance scores
"""

    return markdown


if __name__ == "__main__":
    benchmark_results = run_benchmark()
    report = generate_benchmark_markdown(benchmark_results)

    os.makedirs("benchmarks", exist_ok=True)
    with open("benchmarks/benchmark_report.md", "w", encoding="utf-8") as f:
        f.write(report)

    logger.info("Benchmark complete. Report written to benchmarks/benchmark_report.md")