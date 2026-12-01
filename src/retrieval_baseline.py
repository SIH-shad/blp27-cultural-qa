"""
Retrieval-only system (no LLM): answer each question with the answer of the most similar
question in the knowledge base. Useful (1) as a cheap baseline and (2) to tune the retriever
(backend, topic/region boost) before plugging it into the LLM.

Writes a submission-format task.jsonl (subtask 2B: one shared system for all languages)
and prints quick CPU proxy scores against the gold file.

    python src/retrieval_baseline.py --kb data/train/all.jsonl data/dev/all.jsonl \
        --eval data/dev_test/all.jsonl --out results/retrieval_task.jsonl
"""

import argparse
import json
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from common import LANGUAGES, read_jsonl, write_jsonl  # noqa: E402
from knowledge_base import KnowledgeBase  # noqa: E402
import proxy_metrics  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="blp27_task2/data")
    ap.add_argument("--kb", nargs="+", default=None, help="KB files (default: train + dev)")
    ap.add_argument("--eval", default=None, help="questions to answer (default: dev_test)")
    ap.add_argument("--backend", default="tfidf", choices=["tfidf", "dense", "hybrid"])
    ap.add_argument("--topic-boost", type=float, default=0.10)
    ap.add_argument("--region-boost", type=float, default=0.05)
    ap.add_argument("--out", default="results/retrieval_task.jsonl")
    ap.add_argument("--model-name", default="tfidf-topic-retrieval")
    args = ap.parse_args()

    kb_files = args.kb or [f"{args.data_dir}/train/all.jsonl", f"{args.data_dir}/dev/all.jsonl"]
    kb_rows = [r for f in kb_files for r in read_jsonl(f)]
    eval_rows = read_jsonl(args.eval or f"{args.data_dir}/dev_test/all.jsonl")

    kb = KnowledgeBase(kb_rows, backend=args.backend,
                       topic_boost=args.topic_boost, region_boost=args.region_boost)
    hits = kb.search_batch(eval_rows, k=1, exclude_self=True)

    preds = []
    for r, h in zip(eval_rows, hits):
        preds.append({"id": r["id"], "subtask": "2B", "lang": r["lang"],
                      "answer": h[0][1]["answer"] if h else "", "model": args.model_name})
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    write_jsonl(args.out, preds)

    if all("answer" in r for r in eval_rows):
        report = {}
        for lang in LANGUAGES:
            pairs = [(p["answer"], r["answer"]) for p, r in zip(preds, eval_rows) if r["lang"] == lang]
            if pairs:
                report[lang] = proxy_metrics.score(*zip(*pairs))
        report["macro"] = {m: sum(v[m] for v in report.values()) / len(report)
                           for m in ["token_f1", "rouge_l"]}
        print(json.dumps({"backend": args.backend, "topic_boost": args.topic_boost,
                          "region_boost": args.region_boost, "proxy": report}, indent=1))


if __name__ == "__main__":
    main()
