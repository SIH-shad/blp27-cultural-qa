"""
Topic-aware knowledge base for BLP-2027 Task 2.

Idea: every question already carries its topic (`category`, one of 18) and `region`.
The knowledge base stores known question-answer pairs. For a new question we
  1. keep only entries in the same language,
  2. score them by meaning/word similarity to the question,
  3. boost entries from the same topic and the same region (soft filter, so a good
     match from another topic can still win),
and return the top-k entries. These are then shown to the LLM as reference material.

Backends
  tfidf : character n-gram TF-IDF. Runs on CPU in seconds, handles spelling variants.
  dense : multilingual sentence embeddings (default intfloat/multilingual-e5-base);
          matches by meaning across paraphrases. Needs sentence-transformers + GPU ideally.
  hybrid: average of both.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class KnowledgeBase:
    def __init__(self, rows, backend="tfidf", topic_boost=0.10, region_boost=0.05,
                 dense_model="intfloat/multilingual-e5-base", device=None):
        self.backend = backend
        self.topic_boost = topic_boost
        self.region_boost = region_boost
        self.by_lang = {}
        self._dense = None
        if backend in ("dense", "hybrid"):
            from sentence_transformers import SentenceTransformer
            self._dense = SentenceTransformer(dense_model, device=device)
            self._e5 = "e5" in dense_model.lower()

        for lang in sorted({r["lang"] for r in rows}):
            entries = [r for r in rows if r["lang"] == lang]
            qs = [r["question"] for r in entries]
            index = {"entries": entries,
                     "ids": np.array([r["id"] for r in entries]),
                     "cat": np.array([r["category"] for r in entries]),
                     "reg": np.array([r["region"] for r in entries])}
            if backend in ("tfidf", "hybrid"):
                vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True,
                                      min_df=1, lowercase=True)
                index["vec"] = vec
                index["tfidf"] = vec.fit_transform(qs)
            if self._dense is not None:
                index["emb"] = self._encode(qs, is_query=False)
            self.by_lang[lang] = index

    def _encode(self, texts, is_query):
        if self._e5:
            texts = [("query: " if is_query else "passage: ") + t for t in texts]
        return self._dense.encode(texts, batch_size=64, normalize_embeddings=True,
                                  convert_to_numpy=True, show_progress_bar=False)

    def _similarity(self, index, questions):
        sims = []
        if "tfidf" in index:
            sims.append((index["vec"].transform(questions) @ index["tfidf"].T).toarray())
        if "emb" in index:
            sims.append(self._encode(questions, is_query=True) @ index["emb"].T)
        return sum(sims) / len(sims)

    def search_batch(self, queries, k=3, exclude_self=True):
        """queries: rows with lang/category/region/question (and id).
        Returns one list of (score, entry) per query, best first."""
        results = [None] * len(queries)
        for lang in {q["lang"] for q in queries}:
            idx = [i for i, q in enumerate(queries) if q["lang"] == lang]
            index = self.by_lang.get(lang)
            if index is None:
                for i in idx:
                    results[i] = []
                continue
            for start in range(0, len(idx), 512):
                chunk = idx[start:start + 512]
                sims = self._similarity(index, [queries[i]["question"] for i in chunk])
                for row, i in zip(sims, chunk):
                    q = queries[i]
                    score = row.copy()
                    score += self.topic_boost * (index["cat"] == q.get("category"))
                    score += self.region_boost * (index["reg"] == q.get("region"))
                    if exclude_self and "id" in q:
                        score[index["ids"] == q["id"]] = -np.inf
                    top = np.argpartition(-score, min(k, len(score) - 1))[:k]
                    top = top[np.argsort(-score[top])]
                    results[i] = [(float(score[j]), index["entries"][j]) for j in top
                                  if np.isfinite(score[j])]
        return results
