# blp27-cultural-qa: Topic-aware RAG for BLP-2027 Task 2 (Multilingual Cultural QA)

Our system for the [BLP-2027 Shared Task 2](https://multilingual-qa.github.io/): answer culturally grounded questions in Bangla, English, Assamese and Hindi, in the language of the question.

## Idea

A plain LLM has general language skill but little local knowledge (e.g. Dhaka, Kolkata, Assam, Delhi, Doha). We add a **knowledge base** next to the model:

```
question ─► ① topic (category) + language + region   (given with every question)
         ─► ② search the knowledge base: same language, boosted for same topic & region
         ─► ③ top-k similar Q&A pairs go into the prompt
         ─► ④ LoRA-fine-tuned LLM writes the answer in the question's language
```

The knowledge base holds the known Q&A pairs from the training data (train + dev; **dev_test is never used**). The topic and region act as a *soft* filter: they boost matching entries rather than excluding everything else, so a strong match from another topic can still be used.

## Files

| Path | What it does |
|---|---|
| `src/knowledge_base.py` | Topic-aware retriever (TF-IDF char n-grams on CPU; dense multilingual-E5 or hybrid on GPU) |
| `src/retrieval_baseline.py` | Retrieval-only system: copies the answer of the most similar known question. Also quick CPU scores. |
| `src/rag_finetune.py` | RAG + LoRA fine-tuning and answer generation. `--k 0` = organisers' baseline setup, `--k 3` = ours |
| `src/proxy_metrics.py` | Fast CPU metrics (token F1, ROUGE-L) for tuning; **not** the official metric |
| `kaggle/blp27_rag_kaggle.ipynb` | Runs everything on Kaggle and scores it with the official BERTScore scorer |

## How to run on Kaggle

1. Create a new Kaggle notebook, then use **File → Import Notebook** to load `kaggle/blp27_rag_kaggle.ipynb`.
2. Under **Settings**, set **Accelerator: GPU T4** and **Internet: On**.
3. Click **Run All** (repo: `SIH-shad/blp27-cultural-qa`). Quick mode takes about 2–3 hours.
4. The last cell compares the retrieval-only system, the baseline and RAG against the organisers' numbers.

## Results so far

### Retriever tuning (CPU, full dev-test, proxy ROUGE-L of the copied answer, *not* official)

| topic boost | region boost | bn | en | as | hi | macro |
|---|---|---|---|---|---|---|
| 0 | 0 | 0.3337 | 0.2471 | 0.2233 | 0.2570 | 0.2653 |
| 0.1 | 0 | 0.3351 | 0.2502 | 0.2239 | 0.2599 | 0.2673 |
| **0.1** | **0.05** | 0.3346 | **0.2522** | 0.2239 | 0.2599 | **0.2677** |
| 0.2 | 0.05 | 0.3303 | 0.2434 | 0.2190 | 0.2595 | 0.2630 |

The topic and region boost helps a little, and only when kept small. A large boost hurts.

**Knowledge-base coverage of dev-test** (similarity of the best match):

| similarity | share of questions | ROUGE-L of copied answer |
|---|---|---|
| ≥ 0.9 (near-duplicate) | 34.4 % | 0.373 |
| 0.7–0.9 | 44.4 % | 0.251 |
| 0.5–0.7 | 19.3 % | 0.199 |
| < 0.5 | 2.0 % | 0.183 |

About a third of the test questions have a near-identical question in the knowledge base, so retrieval should help the LLM considerably on those.

### Official metric (BERTScore F1, dev-test). Run on Kaggle.

| System | bn | en | as | hi | macro |
|---|---|---|---|---|---|
| Organisers mT5-base (2B) | 0.5086 | 0.5465 | 0.5272 | 0.4699 | 0.5130 |
| Retrieval only | _todo_ | | | | |
| Qwen2.5-1.5B LoRA, k=0 | _todo_ | | | | |
| Qwen2.5-1.5B LoRA + RAG, k=3 | _todo_ | | | | |

## Rules we follow

- `dev_test` (the MultiNativQA test split) is never trained on and never put in the knowledge base.
- Subtask 2B: one multilingual model for all four languages.

## Next ideas

- Dense or hybrid retriever (`--backend hybrid`)
- Bigger model (Qwen3-8B / Gemma 3 / Aya Expanse) with 4-bit loading
- Up-weight Assamese
- Enforce the answer script (Bangla vs Assamese letters)
- Add public Wikipedia text to the knowledge base
