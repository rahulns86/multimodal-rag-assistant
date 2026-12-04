"""Evaluation: measure quality with numbers instead of "it looks good".

Dataset: one JSON object per line
  {"question": "...", "expected_source": "hr_policy.md", "expected_keywords": ["22", "days"]}
  Use "expected_source": null for questions that are NOT in the knowledge base.

Metrics
  Hit@k            did the right source appear in the retrieved top-k?          (retrieval)
  MRR              how high did it rank? 1.0 = first place, 0.5 = second ...   (retrieval)
  Keyword recall   share of expected facts present in the answer                (answer correctness)
  Refusal accuracy for out-of-scope questions, did it say "not found"?          (hallucination)
  Faithfulness     LLM-as-judge: is every claim supported by the sources? 0..1  (groundedness)
"""

import json
import re
import time
from pathlib import Path

from rag.prompts import NOT_FOUND, format_sources

JUDGE_PROMPT = """You grade answers for factual grounding.
Sources:
{sources}

Answer to grade:
{answer}

Is every factual claim in the answer supported by the sources? Reply with only a number
between 0 and 1 (1 = fully supported, 0 = mostly unsupported)."""


def load_dataset(path: str) -> list[dict]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _judge(pipeline, answer_text: str, chunks) -> float | None:
    reply = pipeline.llm.chat(
        [{"role": "user", "content": JUDGE_PROMPT.format(sources=format_sources(chunks), answer=answer_text)}]
    )
    match = re.search(r"\d*\.?\d+", reply)
    return min(1.0, max(0.0, float(match.group()))) if match else None


def run_evaluation(pipeline, dataset_path: str, use_llm: bool = True, out_path: str = "eval_report.json") -> dict:
    rows = load_dataset(dataset_path)
    results = []
    for row in rows:
        q, expected = row["question"], row.get("expected_source")
        start = time.perf_counter()
        chunks, _ = pipeline.retrieve(q)
        sources = [c.chunk.source for c in chunks]
        rank = next((i for i, s in enumerate(sources, 1) if expected and expected in s), None)
        item = {"question": q, "expected_source": expected, "retrieved": sources, "rank": rank}
        if use_llm:
            answer = pipeline.answer(q)
            text = answer.text
            item["answer"] = text
            if expected is None:
                item["refused"] = NOT_FOUND.lower()[:30] in text.lower()
            else:
                kws = row.get("expected_keywords", [])
                item["keyword_recall"] = sum(k.lower() in text.lower() for k in kws) / len(kws) if kws else None
                item["faithfulness"] = _judge(pipeline, text, chunks) if chunks else None
        item["ms"] = int((time.perf_counter() - start) * 1000)
        results.append(item)

    in_scope = [r for r in results if r["expected_source"]]
    out_scope = [r for r in results if not r["expected_source"]]

    def avg(values):
        values = [v for v in values if v is not None]
        return round(sum(values) / len(values), 3) if values else None

    summary = {
        "questions": len(results),
        "hit_rate": avg([1.0 if r["rank"] else 0.0 for r in in_scope]),
        "mrr": avg([1 / r["rank"] if r["rank"] else 0.0 for r in in_scope]),
        "keyword_recall": avg([r.get("keyword_recall") for r in in_scope]),
        "faithfulness": avg([r.get("faithfulness") for r in in_scope]),
        "refusal_accuracy": avg([1.0 if r.get("refused") else 0.0 for r in out_scope]) if use_llm else None,
        "avg_latency_ms": avg([r["ms"] for r in results]),
    }
    Path(out_path).write_text(json.dumps({"summary": summary, "results": results}, indent=2), encoding="utf-8")

    print("\n=== Evaluation summary ===")
    for key, value in summary.items():
        print(f"{key:<18} {value}")
    misses = [r["question"] for r in in_scope if not r["rank"]]
    if misses:
        print("\nRetrieval misses (improve chunking, add synonyms, or check ingestion):")
        for m in misses:
            print(f"  - {m}")
    print(f"\nFull report written to {out_path}")
    return summary
