"""
Translate-test pipeline for Assamese (as).

    Assamese question --NLLB--> Bangla question
      -> search the large Bangla knowledge base (same topic/region boosts)
      -> RAG model writes a Bangla answer
      --NLLB--> Assamese answer

Writes four systems for the same Assamese questions, so they can be compared directly:
    native      : RAG model answers in Assamese with the Assamese knowledge base (current system)
    native_sw   : native + smart switch (copy near-identical Assamese answer, sim >= --threshold)
    trans       : translate pipeline
    trans_sw    : translate pipeline + smart switch
plus gold.jsonl with the matching Assamese questions for the official scorer.

    python src/translate_pipeline.py --adapter runs/rag/adapter --output-dir runs/as_translate
"""

import argparse
import gc
import os
import re
import sys
import time
from types import SimpleNamespace

import torch
from peft import PeftModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from common import read_jsonl, write_jsonl  # noqa: E402
from knowledge_base import KnowledgeBase  # noqa: E402
import rag_finetune as R  # noqa: E402

NLLB_CODE = {"as": "asm_Beng", "bn": "ben_Beng", "en": "eng_Latn"}
_SENT = re.compile(r"(?<=[।?!.])\s+")


class Translator:
    def __init__(self, model_name, device):
        self.name = model_name
        self.toks = {}
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name, dtype=dtype).to(device).eval()
        self.device = device

    @torch.no_grad()
    def _batch(self, texts, src, tgt, batch_size, beams):
        if src not in self.toks:  # one tokenizer per source language (sets the source-language token)
            self.toks[src] = AutoTokenizer.from_pretrained(self.name, src_lang=NLLB_CODE[src])
        tok = self.toks[src]
        bos = tok.convert_tokens_to_ids(NLLB_CODE[tgt])
        out = [None] * len(texts)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for b in range(0, len(order), batch_size):
            idx = order[b:b + batch_size]
            enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, truncation=True,
                           max_length=256).to(self.device)
            gen = self.model.generate(**enc, forced_bos_token_id=bos, num_beams=beams, max_new_tokens=256)
            for i, t in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)):
                out[i] = t.strip()
        return out

    def translate(self, texts, src, tgt, batch_size=16, beams=4):
        """Translate sentence by sentence (NLLB is trained on sentences; avoids cutting long answers)."""
        pieces, owner = [], []
        for n, t in enumerate(texts):
            sents = [s for s in _SENT.split(t.strip()) if s.strip()] or [""]
            pieces += sents
            owner += [n] * len(sents)
        done = self._batch(pieces, src, tgt, batch_size, beams) if pieces else []
        joined = [[] for _ in texts]
        for n, t in zip(owner, done):
            if t:
                joined[n].append(t)
        return [" ".join(j) for j in joined]


def switch(rows, answers, kb_hits, threshold):
    out = {}
    for r in rows:
        s, e = kb_hits[r["id"]]
        out[r["id"]] = e["answer"] if (s >= threshold or not answers[r["id"]].strip()) else answers[r["id"]]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="blp27_task2/data")
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--adapter", required=True, help="trained RAG LoRA adapter folder")
    p.add_argument("--translator", default="facebook/nllb-200-distilled-1.3B")
    p.add_argument("--pivot", default="bn", choices=["bn", "en"])
    p.add_argument("--eval-per-lang", type=int, default=250, help="same subset as earlier runs (seed 42)")
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--ref-chars", type=int, default=250)
    p.add_argument("--max-length", type=int, default=768)
    p.add_argument("--max-new-tokens", type=int, default=150)
    p.add_argument("--gen-batch-size", type=int, default=8)
    p.add_argument("--threshold", type=float, default=0.9)
    p.add_argument("--output-dir", default="runs/as_translate")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()

    # the same Assamese questions as in the earlier runs
    test_all = R.subsample(read_jsonl(f"{args.data_dir}/dev_test/all.jsonl"), args.eval_per_lang, args.seed)
    rows = [r for r in test_all if r["lang"] == "as"]
    print(f"{len(rows)} Assamese questions")

    kb = KnowledgeBase(read_jsonl(f"{args.data_dir}/train/all.jsonl") + read_jsonl(f"{args.data_dir}/dev/all.jsonl"))
    as_hits = {r["id"]: h[0] for r, h in zip(rows, kb.search_batch(rows, k=1))}
    native_refs = kb.search_batch(rows, k=args.k)

    # 1) translate questions as -> pivot
    tr = Translator(args.translator, device)
    q_piv = tr.translate([r["question"] for r in rows], "as", args.pivot)
    piv_rows = [dict(r, lang=args.pivot, question=q) for r, q in zip(rows, q_piv)]
    piv_refs = kb.search_batch(piv_rows, k=args.k)  # search the big pivot-language knowledge base
    print(f"questions translated ({time.time() - t0:.0f}s). example:\n  as: {rows[0]['question']}\n  {args.pivot}: {q_piv[0]}")
    del tr
    gc.collect()
    torch.cuda.empty_cache()

    # 2) RAG model: native Assamese answers and pivot-language answers
    gen_args = SimpleNamespace(model=args.model, ref_chars=args.ref_chars, max_length=args.max_length,
                               max_new_tokens=args.max_new_tokens, gen_batch_size=args.gen_batch_size)
    tok, model, _ = R.load_model(gen_args)
    model = PeftModel.from_pretrained(model, args.adapter)
    native = R.generate(gen_args, tok, model, rows, native_refs)
    pivot_ans = R.generate(gen_args, tok, model, piv_rows, piv_refs)
    print(f"answers generated ({time.time() - t0:.0f}s)")
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # 3) translate pivot answers back to Assamese
    tr = Translator(args.translator, device)
    back = tr.translate([pivot_ans[r["id"]] for r in rows], args.pivot, "as")
    trans = {r["id"]: a for r, a in zip(rows, back)}
    print(f"answers translated back ({time.time() - t0:.0f}s). example:\n  {args.pivot}: "
          f"{pivot_ans[rows[0]['id']][:150]}\n  as: {trans[rows[0]['id']][:150]}")

    systems = {"native": native, "native_sw": switch(rows, native, as_hits, args.threshold),
               "trans": trans, "trans_sw": switch(rows, trans, as_hits, args.threshold)}
    write_jsonl(os.path.join(args.output_dir, "gold.jsonl"), rows)
    write_jsonl(os.path.join(args.output_dir, "pivot_answers.jsonl"),
                [{"id": r["id"], "question_as": r["question"], "question_pivot": q, "answer_pivot": pivot_ans[r["id"]],
                  "answer_as": trans[r["id"]]} for r, q in zip(rows, q_piv)])
    for name, ans in systems.items():
        write_jsonl(os.path.join(args.output_dir, f"{name}.jsonl"),
                    [{"id": r["id"], "subtask": "2B", "lang": "as", "answer": ans[r["id"]],
                      "model": f"qwen-rag-{name}-2B"} for r in rows])
    print(f"done in {time.time() - t0:.0f}s; wrote {', '.join(systems)} to {args.output_dir}")


if __name__ == "__main__":
    main()
