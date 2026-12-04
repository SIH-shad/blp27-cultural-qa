"""
Smart switch (no training): for each question, if the knowledge base contains a near-identical
question (similarity >= threshold), copy that question's answer; otherwise keep the RAG model's
answer.

    python src/hybrid.py --pred runs/rag/task.jsonl --threshold 0.9 --out runs/hybrid/task.jsonl
    python src/hybrid.py --pred runs/rag/task.jsonl --sweep        # proxy scores for many thresholds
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
    ap.add_argument("--pred", required=True, help="RAG model predictions (task.jsonl)")
    ap.add_argument("--questions", default=None, help="question file (default: dev_test)")
    ap.add_argument("--threshold", type=float, default=0.9)
    ap.add_argument("--out", default="runs/hybrid/task.jsonl")
    ap.add_argument("--sweep", action="store_true")
    args = ap.parse_args()

    preds = read_jsonl(args.pred)
    pred_by_id = {p["id"]: p for p in preds}
    qrows = {r["id"]: r for r in read_jsonl(args.questions or f"{args.data_dir}/dev_test/all.jsonl")}
    rows = [qrows[p["id"]] for p in preds]

    kb = KnowledgeBase(read_jsonl(f"{args.data_dir}/train/all.jsonl") + read_jsonl(f"{args.data_dir}/dev/all.jsonl"))
    hits = kb.search_batch(rows, k=1)
    sim = [h[0][0] if h else 0.0 for h in hits]
    copied = [h[0][1]["answer"] if h else "" for h in hits]

    def combine(thr):
        out = []
        for r, s, c in zip(rows, sim, copied):
            p = dict(pred_by_id[r["id"]])
            if s >= thr or not p["answer"].strip():
                p["answer"] = c
            out.append(p)
        return out

    if args.sweep:
        if not all("answer" in r for r in rows):
            sys.exit("sweep needs gold answers")
        for thr in [9.0, 1.05, 1.0, 0.95, 0.9, 0.85, 0.8, 0.7, 0.0]:
            out = combine(thr)
            share = sum(s >= thr for s in sim) / len(sim)
            per = {}
            for lang in LANGUAGES:
                pairs = [(o["answer"], r["answer"]) for o, r in zip(out, rows) if r["lang"] == lang]
                per[lang] = proxy_metrics.score(*zip(*pairs))["rouge_l"]
            macro = sum(per.values()) / len(per)
            label = "RAG only" if thr > 2 else ("copy only" if thr == 0 else f">= {thr}")
            print(f"{label:<10} copied {share:5.1%}  " +
                  "  ".join(f"{l} {v:.4f}" for l, v in per.items()) + f"  macro {macro:.4f}")
        return

    out = combine(args.threshold)
    for o in out:
        o["model"] = o["model"].replace("-2B", "") + "-hybrid-2B" if o["model"].endswith("-2B") else o["model"]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    write_jsonl(args.out, out)
    print(f"copied {sum(s >= args.threshold for s in sim)}/{len(sim)} answers; wrote {args.out}")


if __name__ == "__main__":
    main()
