"""
RAG + LoRA fine-tuning for BLP-2027 Task 2 (Multilingual Cultural QA).

For every question we look up the k most similar Q&A pairs in the topic-aware knowledge
base (same language, boosted for same topic/region) and put them in the prompt. The LLM is
then LoRA-fine-tuned to write the answer using that reference material.

--k 0 turns retrieval off, which reproduces the organisers' LoRA baseline with the same
code, so "baseline vs RAG" is a fair comparison.

Knowledge base contents (no leakage):
  * training      : train split (each question's own entry is excluded)
  * dev-test eval : train + dev   (dev_test is never put in the KB or trained on)

Examples
  # quick comparison on Kaggle (subset), 2B multilingual
  python src/rag_finetune.py --k 0 --train-per-lang 3000 --eval-per-lang 250 --output-dir runs/base
  python src/rag_finetune.py --k 3 --train-per-lang 3000 --eval-per-lang 250 --output-dir runs/rag
  # full run
  python src/rag_finetune.py --k 3 --output-dir runs/rag_full
"""

import argparse
import inspect
import math
import os
import random
import sys
import time

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from common import LANGUAGE_NAMES, LANGUAGES, REGION_NAMES, read_jsonl, write_jsonl  # noqa: E402
from knowledge_base import KnowledgeBase  # noqa: E402

SYSTEM = ("You are a helpful assistant with deep knowledge of South Asian and Gulf culture. "
          "Answer the user's question concisely and accurately, in the same language and script "
          "as the question.")


def clip(text, max_chars):
    return text if len(text) <= max_chars else text[:max_chars].rsplit(" ", 1)[0] + " …"


def build_messages(row, refs, ref_chars):
    lang = LANGUAGE_NAMES[row["lang"]]
    head = (f"Language: {lang}\nRegion: {REGION_NAMES.get(row['region'], row['region'])}\n"
            f"Topic: {row['category'].replace('_', ' ')}\n")
    if refs:
        ctx = "\n".join(f"[{i + 1}] Q: {e['question']}\n    A: {clip(e['answer'], ref_chars)}"
                        for i, (_, e) in enumerate(refs))
        head += ("\nRelated questions and answers from the knowledge base "
                 "(use them if relevant, ignore them if not):\n" + ctx + "\n")
    user = head + f"\nQuestion: {row['question']}\nAnswer in {lang}:"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def fit_prompt(tok, row, refs, ref_chars, limit):
    """Chat prompt whose length is <= limit tokens. If too long, use fewer / shorter references;
    the system message, the question and 'Answer in <lang>:' are never cut."""
    for n in range(len(refs), -1, -1):
        for chars in ([ref_chars, ref_chars // 2] if n else [ref_chars]):
            prompt = tok.apply_chat_template(build_messages(row, refs[:n], chars), tokenize=False,
                                             add_generation_prompt=True)
            ids = tok(prompt, add_special_tokens=False)["input_ids"]
            if len(ids) <= limit:
                return prompt, ids
    return prompt, ids  # question alone is longer than the limit (very rare)


def subsample(rows, per_lang, seed):
    if not per_lang:
        return rows
    rng = random.Random(seed)
    out = []
    for lang in LANGUAGES:
        lr = [r for r in rows if r["lang"] == lang]
        rng.shuffle(lr)
        out += lr[:per_lang]
    return out


def load_model(args):
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else (torch.float16 if torch.cuda.is_available() else torch.float32)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=dtype, device_map={"": 0} if torch.cuda.is_available() else None)
    return tok, model, dtype


def train(args, tok, model, dtype, train_rows, train_refs, dev_rows, dev_refs):
    def encode(item):
        row, refs = item
        a_ids = tok(row["answer"] + tok.eos_token, add_special_tokens=False)["input_ids"][:args.max_answer_tokens]
        _, p_ids = fit_prompt(tok, row, refs, args.ref_chars, args.max_length - len(a_ids))
        return {"input_ids": p_ids + a_ids, "labels": [-100] * len(p_ids) + a_ids}

    def collate(feats):
        n = max(len(f["input_ids"]) for f in feats)
        pad = tok.pad_token_id
        return {"input_ids": torch.tensor([f["input_ids"] + [pad] * (n - len(f["input_ids"])) for f in feats]),
                "labels": torch.tensor([f["labels"] + [-100] * (n - len(f["labels"])) for f in feats]),
                "attention_mask": torch.tensor([[1] * len(f["input_ids"]) + [0] * (n - len(f["input_ids"]))
                                                for f in feats])}

    train_ds = Dataset.from_list([encode(x) for x in zip(train_rows, train_refs)])
    dev_ds = Dataset.from_list([encode(x) for x in zip(dev_rows, dev_refs)])
    print(f"train examples {len(train_ds)}, dev examples {len(dev_ds)}, "
          f"mean train length {sum(map(len, train_ds['input_ids'])) / len(train_ds):.0f} tokens")

    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()
    steps = math.ceil(len(train_ds) / (args.batch_size * args.grad_accum)) * args.epochs

    ta_kwargs = dict(
        output_dir=args.output_dir, per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size, gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr, num_train_epochs=args.epochs, lr_scheduler_type="cosine",
        warmup_steps=int(0.03 * steps), eval_strategy="epoch", save_strategy="epoch",
        save_total_limit=1, load_best_model_at_end=True, metric_for_best_model="eval_loss",
        logging_steps=20, bf16=dtype == torch.bfloat16, fp16=dtype == torch.float16,
        report_to="none", seed=args.seed, remove_unused_columns=False, gradient_checkpointing=True)
    # transformers versions differ in which options exist: drop any this version doesn't know
    known = set(inspect.signature(TrainingArguments.__init__).parameters)
    dropped = [k for k in ta_kwargs if k not in known]
    if dropped:
        print("note: this transformers version has no", dropped, "- skipped")
    trainer = Trainer(
        model=model, data_collator=collate, train_dataset=train_ds, eval_dataset=dev_ds,
        args=TrainingArguments(**{k: v for k, v in ta_kwargs.items() if k in known}))
    trainer.train()
    model.save_pretrained(os.path.join(args.output_dir, "adapter"))
    return model


@torch.no_grad()
def generate(args, tok, model, rows, refs):
    model.eval()
    model.config.use_cache = True
    tok.padding_side = "left"
    prompts = [fit_prompt(tok, r, f, args.ref_chars, args.max_length)[0] for r, f in zip(rows, refs)]
    order = sorted(range(len(rows)), key=lambda i: len(prompts[i]))  # similar lengths together = faster
    answers, t0 = {}, time.time()
    for b in range(0, len(order), args.gen_batch_size):
        idx = order[b:b + args.gen_batch_size]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        out = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                             repetition_penalty=1.1, pad_token_id=tok.pad_token_id)
        for i, text in zip(idx, tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)):
            answers[rows[i]["id"]] = text.strip()
        if (b // args.gen_batch_size) % 10 == 0:
            print(f"generated {len(answers)}/{len(rows)}  ({time.time() - t0:.0f}s)", flush=True)
    return answers


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="blp27_task2/data")
    p.add_argument("--test-file", default=None, help="questions to answer (default: dev_test)")
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--output-dir", default="runs/rag")
    p.add_argument("--team-model-name", default=None)
    # retrieval
    p.add_argument("--k", type=int, default=3, help="retrieved Q&As per question (0 = no retrieval)")
    p.add_argument("--backend", default="tfidf", choices=["tfidf", "dense", "hybrid"])
    p.add_argument("--topic-boost", type=float, default=0.10)
    p.add_argument("--region-boost", type=float, default=0.05)
    p.add_argument("--ref-chars", type=int, default=400, help="max characters per retrieved answer")
    # data size (for quick runs)
    p.add_argument("--train-per-lang", type=int, default=None)
    p.add_argument("--eval-per-lang", type=int, default=None)
    # training
    p.add_argument("--zero-shot", action="store_true")
    p.add_argument("--adapter", default=None, help="load a trained adapter instead of training")
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--max-answer-tokens", type=int, default=256)
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--epochs", type=float, default=1)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--gen-batch-size", type=int, default=16)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    train_rows = subsample(read_jsonl(f"{args.data_dir}/train/all.jsonl"), args.train_per_lang, args.seed)
    dev_all = read_jsonl(f"{args.data_dir}/dev/all.jsonl")
    dev_rows = subsample(dev_all, 100, args.seed)  # small dev set for eval loss
    test_path = args.test_file or f"{args.data_dir}/dev_test/all.jsonl"
    test_rows = subsample(read_jsonl(test_path), args.eval_per_lang, args.seed)

    # knowledge bases (see docstring for why they differ)
    none = lambda rows: [[] for _ in rows]  # noqa: E731
    if args.k > 0:
        kb_kw = dict(backend=args.backend, topic_boost=args.topic_boost, region_boost=args.region_boost)
        print("building knowledge bases ...")
        kb_train = KnowledgeBase(read_jsonl(f"{args.data_dir}/train/all.jsonl"), **kb_kw)
        kb_full = KnowledgeBase(read_jsonl(f"{args.data_dir}/train/all.jsonl") + dev_all, **kb_kw)
        train_refs = kb_train.search_batch(train_rows, k=args.k, exclude_self=True)
        dev_refs = kb_train.search_batch(dev_rows, k=args.k, exclude_self=True)
        test_refs = kb_full.search_batch(test_rows, k=args.k, exclude_self=True)
    else:
        train_refs, dev_refs, test_refs = none(train_rows), none(dev_rows), none(test_rows)

    tok, model, dtype = load_model(args)
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    elif not args.zero_shot:
        model = train(args, tok, model, dtype, train_rows, train_refs, dev_rows, dev_refs)

    answers = generate(args, tok, model, test_rows, test_refs)
    tag = args.team_model_name or (f"{os.path.basename(args.model.rstrip('/'))}"
                                   f"-{'zeroshot' if args.zero_shot else 'lora'}-k{args.k}")
    preds = [{"id": r["id"], "subtask": "2B", "lang": r["lang"], "answer": answers[r["id"]],
              "model": f"{tag}-2B"} for r in test_rows]
    write_jsonl(os.path.join(args.output_dir, "task.jsonl"), preds)
    # gold file matching the questions answered, so the official scorer can be run on a subset
    write_jsonl(os.path.join(args.output_dir, "gold.jsonl"), test_rows)
    print(f"wrote {len(preds)} predictions to {args.output_dir}/task.jsonl")


if __name__ == "__main__":
    main()
