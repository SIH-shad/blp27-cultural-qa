"""
Quick CPU-only metrics for fast iteration (NOT the official metric).
The official ranking metric is BERTScore F1 -> run the official scorer on Kaggle/GPU.
"""

import re

_TOK = re.compile(r"\w+", re.UNICODE)


def tokens(text):
    return _TOK.findall(text.lower())


def token_f1(pred, ref):
    p, r = tokens(pred), tokens(ref)
    if not p or not r:
        return 0.0
    from collections import Counter
    common = sum((Counter(p) & Counter(r)).values())
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(r)
    return 2 * prec * rec / (prec + rec)


def rouge_l(pred, ref):
    p, r = tokens(pred), tokens(ref)
    if not p or not r:
        return 0.0
    prev = [0] * (len(r) + 1)
    for a in p:
        cur = [0]
        for j, b in enumerate(r):
            cur.append(prev[j] + 1 if a == b else max(prev[j + 1], cur[j]))
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    prec, rec = lcs / len(p), lcs / len(r)
    return 2 * prec * rec / (prec + rec)


def score(preds, refs):
    n = len(refs)
    return {"token_f1": sum(token_f1(p, r) for p, r in zip(preds, refs)) / n,
            "rouge_l": sum(rouge_l(p, r) for p, r in zip(preds, refs)) / n}
