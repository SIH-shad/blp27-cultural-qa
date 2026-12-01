"""Shared helpers: constants and JSONL I/O."""

import json

LANGUAGES = ["bn", "en", "as", "hi"]
LANGUAGE_NAMES = {"bn": "Bangla", "en": "English", "as": "Assamese", "hi": "Hindi"}
REGION_NAMES = {"bd": "Bangladesh", "in": "India", "qa": "Qatar"}


def read_jsonl(path, langs=None, limit_per_lang=None):
    rows, seen = [], {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if langs and r["lang"] not in langs:
                continue
            if limit_per_lang:
                seen[r["lang"]] = seen.get(r["lang"], 0) + 1
                if seen[r["lang"]] > limit_per_lang:
                    continue
            rows.append(r)
    return rows


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
