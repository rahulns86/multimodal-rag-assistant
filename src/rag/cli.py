"""Command-line interface.

python -m rag.cli ingest data/knowledge         # load every file in a folder
python -m rag.cli ingest-urls data/web_sources.txt  # load web pages (one URL per line)
python -m rag.cli ask "What is the warranty period?"
python -m rag.cli sources
python -m rag.cli eval                          # run the evaluation set
"""

import argparse
import logging
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag", description="Multimodal RAG assistant")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("ingest", help="ingest a file or folder")
    p.add_argument("path")
    p = sub.add_parser("ingest-urls", help="ingest URLs listed in a text file")
    p.add_argument("file")
    p = sub.add_parser("ask", help="ask a question")
    p.add_argument("question")
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--types", nargs="*", default=None, help="filter: text pdf pdf-image image web")
    sub.add_parser("sources", help="list ingested sources")
    p = sub.add_parser("eval", help="evaluate retrieval and answers")
    p.add_argument("--dataset", default="data/eval/questions.jsonl")
    p.add_argument("--no-llm", action="store_true", help="only measure retrieval (fast, no LLM calls)")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    from rag.pipeline import RAGPipeline

    print("Loading models (the first run downloads them, please wait)...")
    pipeline = RAGPipeline.from_settings()

    if args.command == "ingest":
        report = pipeline.ingest_path(args.path)
        print(f"Ingested {report.documents} documents -> {report.chunks} chunks from {len(report.sources)} sources")
        for s in report.skipped:
            print(f"  skipped: {s}")
    elif args.command == "ingest-urls":
        urls = [u.strip() for u in Path(args.file).read_text().splitlines() if u.strip() and not u.startswith("#")]
        for url in urls:
            try:
                r = pipeline.ingest_url(url)
                print(f"OK   {url} -> {r.chunks} chunks")
            except Exception as exc:
                print(f"FAIL {url}: {exc}")
    elif args.command == "ask":
        answer = pipeline.answer(args.question, args.top_k, args.types)
        print("\n" + answer.text + "\n")
        for c in answer.citations:
            page = f", page {c.page}" if c.page else ""
            print(f"  [{c.number}] {c.source}{page} ({c.source_type}, score {c.score})")
        for w in answer.warnings:
            print(f"  warning: {w}")
        print(f"\n({answer.latency_ms} ms)")
    elif args.command == "sources":
        for s in pipeline.store.list_sources():
            print(f"{s['chunks']:>5} chunks  {s['source_type']:<10} {s['source']}")
    elif args.command == "eval":
        from rag.evaluation import run_evaluation

        run_evaluation(pipeline, args.dataset, use_llm=not args.no_llm)
    return 0


if __name__ == "__main__":
    sys.exit(main())
