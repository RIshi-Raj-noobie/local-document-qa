import argparse
import json
import time
from pathlib import Path

from app.db import get_connection
from app.retrieval import retrieve_chunks
from app.schemas import SourceChunk


def is_hit(chunk: SourceChunk, expected_filename: str, expected_keywords: list[str]) -> bool:
    """Return True if chunk matches expected_filename and contains at least one keyword."""
    if chunk.filename != expected_filename:
        return False
    snippet_lower = chunk.snippet.lower()
    return any(kw.lower() in snippet_lower for kw in expected_keywords)


def evaluate_mode(
    conn,
    questions: list[dict],
    mode: str,
    top_k: int,
) -> dict:
    """Run retrieval benchmark for a single mode and compute metrics."""
    total = len(questions)
    top1_hits = 0
    top3_hits = 0
    mrr_sum = 0.0
    total_latency_ms = 0.0

    for item in questions:
        query = item["question"]
        expected_filename = item["expected_filename"]
        expected_keywords = item["expected_keywords"]

        start = time.perf_counter()
        chunks = retrieve_chunks(conn, query, role="admin", top_k=top_k, mode=mode)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        total_latency_ms += elapsed_ms

        top3_chunks = chunks[:3]
        first_hit_rank = None
        for rank, chunk in enumerate(top3_chunks, start=1):
            if is_hit(chunk, expected_filename, expected_keywords):
                first_hit_rank = rank
                break

        if first_hit_rank == 1:
            top1_hits += 1
        if first_hit_rank is not None:
            top3_hits += 1
            mrr_sum += 1.0 / first_hit_rank

    return {
        "total_questions": total,
        "top1_accuracy": round((top1_hits / total) * 100.0, 2) if total else 0.0,
        "top3_accuracy": round((top3_hits / total) * 100.0, 2) if total else 0.0,
        "mrr_at_3": round(mrr_sum / total, 4) if total else 0.0,
        "avg_latency_ms": round(total_latency_ms / total, 2) if total else 0.0,
    }


def load_results(output_path: Path) -> dict:
    """Load existing results JSON if present, otherwise return empty dict."""
    if not output_path.exists():
        return {}
    with output_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def save_results(output_path: Path, results: dict) -> None:
    """Write results dictionary to JSON file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


def print_markdown_table(label: str, mode_metrics: dict[str, dict]) -> None:
    """Print a Markdown comparison table of benchmark metrics."""
    print(f"\n### Retrieval Benchmark ({label})\n")
    print("| Mode | Top-1 Acc (%) | Top-3 Acc (%) | MRR@3 | Avg Latency (ms) |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for mode, metrics in mode_metrics.items():
        print(
            f"| {mode} "
            f"| {metrics['top1_accuracy']:.2f} "
            f"| {metrics['top3_accuracy']:.2f} "
            f"| {metrics['mrr_at_3']:.4f} "
            f"| {metrics['avg_latency_ms']:.2f} |"
        )
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run retrieval evaluation benchmark.")
    parser.add_argument("--label", required=True, help="Experiment label (e.g. 400_tokens).")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["vector", "keyword"],
        choices=["vector", "keyword", "hybrid"],
        help="Retrieval modes to evaluate.",
    )
    parser.add_argument("--top-k", type=int, default=3, help="Number of chunks to retrieve.")
    parser.add_argument(
        "--output",
        default="eval/results.json",
        help="Path to output JSON file.",
    )
    args = parser.parse_args()

    questions_path = Path("eval/questions.json")
    with questions_path.open("r", encoding="utf-8") as f:
        questions = json.load(f)

    output_path = Path(args.output)
    all_results = load_results(output_path)
    run_metrics: dict[str, dict] = {}

    with get_connection() as conn:
        for mode in args.modes:
            metrics = evaluate_mode(conn, questions, mode=mode, top_k=args.top_k)
            run_metrics[mode] = metrics
            all_results[f"{args.label}:{mode}"] = {
                "label": args.label,
                "mode": mode,
                "top_k": args.top_k,
                **metrics,
            }

    save_results(output_path, all_results)
    print_markdown_table(args.label, run_metrics)


if __name__ == "__main__":
    main()
