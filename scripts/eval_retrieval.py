"""Measure retrieval relevance and query latency on labeled career queries."""

import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pathfinder.config import settings
from pathfinder.ingest import ingest_path
from pathfinder.store import LocalVectorStore

EVAL_QUERIES = [
    ("Where can I get resume critiques at McMaster?", ["resume critiques", "resume"]),
    ("How should I tailor my resume to a job description?", ["job description", "keywords"]),
    ("What should I include in a LinkedIn headline?", ["LinkedIn", "headline"]),
    ("How do I ask for a LinkedIn recommendation?", ["recommendation", "LinkedIn"]),
    (
        "What are behavioural interview questions?",
        ["Behavioural based questions", "Tell me about a time"],
    ),
    ("How should I answer 'why should I hire you'?", ["should I hire you", "unique candidate"]),
    ("How do I prepare for stress questions?", ["Stress Questions", "stress"]),
    ("What tools help with salary research?", ["Payscale", "salary research", "Opportunext"]),
    (
        "When should salary negotiations begin?",
        ["Negotiations usually begin", "salary negotiations"],
    ),
    (
        "What non-salary benefits should I evaluate?",
        ["vacation", "retirement savings", "total value"],
    ),
    (
        "Who can I contact for one-on-one job search coaching?",
        ["Job search coaching", "Career drop-in"],
    ),
    ("What is OSCARplus used for?", ["OSCARplus"]),
    ("How does the McMaster Work Program eligibility work?", ["work program", "full-time"]),
    (
        "Can I hold more than one work program job?",
        ["one work program position", "work program job"],
    ),
    (
        "What is the minimum wage for work program positions?",
        ["Ontario Minimum Wage", "hourly wage"],
    ),
    ("How do career conversations with alumni work?", ["Career Conversations", "alumni"]),
    ("What happens at the Career Fair?", ["fair", "network", "on-campus jobs"]),
    ("How do I set up an informational interview?", ["informational interview", "informational"]),
    ("What are even more ways to gain experience on campus?", ["campus", "gain experience"]),
    (
        "Where can I find upcoming employment events for new grads?",
        ["Employment Connections", "Final-Year"],
    ),
]


def main() -> None:
    if not Path(settings.store_path).exists():
        ingest_path(settings.data_dir, settings.store_path)
    store = LocalVectorStore(settings.store_path)
    store.load()

    latencies = []
    relevant = 0
    for query, expected in EVAL_QUERIES:
        start = time.perf_counter()
        hits = store.search(query, top_k=3)
        latencies.append((time.perf_counter() - start) * 1000)
        joined = " ".join(str(hit["text"]).lower() for hit in hits).lower()
        if any(term.lower() in joined for term in expected):
            relevant += 1
        else:
            print(f"MISS: {query}")

    relevance = relevant / len(EVAL_QUERIES)
    report = {
        "queries": len(EVAL_QUERIES),
        "relevant_at_3": relevant,
        "relevance_at_3": round(relevance, 3),
        "mean_latency_ms": round(statistics.mean(latencies), 2),
        "p95_latency_ms": round(sorted(latencies)[int(len(latencies) * 0.95) - 1], 2),
        "chunks_indexed": len(store.chunks),
    }
    print(json.dumps(report, indent=2))
    if relevance < 0.95:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
