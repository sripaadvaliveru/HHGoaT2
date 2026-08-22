from __future__ import annotations

import json
import time
from pathlib import Path

import pyarrow.parquet as pq

from backend.config import cfg
from backend.datasources.base import PipelineInput
from backend.pipeline.harness import RAGPipeline


def _load_queries(num: int) -> list[str]:
    """Load unique queries from the cached Hindi parquet file using PyArrow."""
    cache_path = "./hintrain.parquet"
    if not Path(cache_path).exists():
        raise FileNotFoundError(
            f"{cache_path} not found. Run offline indexing first to download it."
        )

    parquet_file = pq.ParquetFile(cache_path)
    batches = parquet_file.iter_batches(batch_size=1000, columns=["query"])

    queries: list[str] = []
    seen: set[str] = set()

    for batch in batches:
        df = batch.to_pandas()
        for _, row in df.iterrows():
            q = row["query"]
            if q not in seen:
                seen.add(q)
                queries.append(q)
            if len(queries) >= num + 100:
                return queries[:num]

    return queries[:num]


def run_benchmark(
    strategy: str = "fixed_size",
    num_queries: int | None = None,
    output_path: str | None = None,
    retrieval_only: bool = False,
) -> dict:
    """Run a batch of test queries and report P50/P70/P100 latency."""
    limit = num_queries or cfg.BENCHMARK_BATCH_SIZE
    output_path = output_path or "benchmark_results.json"

    queries = _load_queries(limit)
    print(f"Benchmarking {len(queries)} queries with strategy: {strategy}")

    pipeline = RAGPipeline(strategy=strategy)
    latencies: list[float] = []
    results: list[dict] = []

    for i, query in enumerate(queries):
        print(f"  [{i+1}/{len(queries)}] {query[:60]}...")
        pipeline_input = PipelineInput(query=query, retrieval_only=retrieval_only)

        t0 = time.perf_counter()
        output = pipeline.run(pipeline_input)
        elapsed = time.perf_counter() - t0

        latencies.append(elapsed)
        results.append({
            "query": query,
            "latency_ms": round(elapsed * 1000, 1),
            "answer_preview": (output.answer or "")[:100],
            "rejected": output.rejected,
            "grounded": output.grounded,
            "num_passages": len(output.passages),
            "timings": {k: round(v * 1000, 1) for k, v in output.timings.items()},
        })

        print(f"    → {elapsed*1000:.0f}ms  {'REJECTED' if output.rejected else 'OK'}")

    # Compute percentiles
    latencies_sorted = sorted(latencies)
    n = len(latencies_sorted)

    p50 = latencies_sorted[int(n * 0.5)]
    p70 = latencies_sorted[int(n * 0.7)]
    p100 = latencies_sorted[-1]
    avg = sum(latencies) / n

    report = {
        "strategy": strategy,
        "num_queries": n,
        "p50_ms": round(p50 * 1000, 1),
        "p70_ms": round(p70 * 1000, 1),
        "p100_ms": round(p100 * 1000, 1),
        "avg_ms": round(avg * 1000, 1),
        "rejected_count": sum(1 for r in results if r["rejected"]),
        "grounded_count": sum(1 for r in results if r["grounded"]),
        "results": results,
    }

    Path(output_path).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nBenchmark report saved to {output_path}")

    print("\n" + "=" * 50)
    print(f"BENCHMARK RESULTS — {strategy}")
    print("=" * 50)
    print(f"  Queries:  {n}")
    print(f"  P50:      {report['p50_ms']}ms")
    print(f"  P70:      {report['p70_ms']}ms")
    print(f"  P100:     {report['p100_ms']}ms")
    print(f"  Average:  {report['avg_ms']}ms")
    print(f"  Rejected: {report['rejected_count']}")
    print(f"  Grounded: {report['grounded_count']}")
    print("=" * 50)

    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="RAG Pipeline Latency Benchmark")
    parser.add_argument("--strategy", default="fixed_size", choices=["fixed_size", "semantic", "metadata_aware"])
    parser.add_argument("--num-queries", type=int, default=30)
    parser.add_argument("--output", default="benchmark_results.json")
    parser.add_argument("--retrieval-only", action="store_true", help="Skip LLM generation, measure retrieval only")
    args = parser.parse_args()

    run_benchmark(args.strategy, args.num_queries, args.output, args.retrieval_only)
