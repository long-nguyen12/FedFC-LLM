import argparse
import json
import sys
from pathlib import Path

from tqdm import tqdm

MAX_CHAR_NGRAM = 16
MAX_WORD_NGRAM = 25
MIN_RAW_CHARS = 40
PURE_LOOP_RATIO = 0.2
PURE_LOOP_MAX_CHARS = 60


def _collapse(items, keys, max_n):
    while True:
        out_items, out_keys, index, total = [], [], 0, len(items)
        while index < total:
            matched = False
            limit = min(max_n, (total - index) // 2)
            for width in range(1, limit + 1):
                if keys[index:index + width] == keys[index + width:index + 2 * width]:
                    repeats = 2
                    while (index + (repeats + 1) * width <= total
                           and keys[index:index + width] == keys[index + repeats * width:index + (repeats + 1) * width]):
                        repeats += 1
                    if repeats >= 3 or (repeats >= 2 and width >= 4):
                        out_items.extend(items[index:index + width])
                        out_keys.extend(keys[index:index + width])
                        index += repeats * width
                        matched = True
                        break
            if not matched:
                out_items.append(items[index])
                out_keys.append(keys[index])
                index += 1
        if len(out_items) == len(items):
            return out_items
        items, keys = out_items, out_keys


def clean_text(text):
    raw_words = text.split()
    if not raw_words:
        return ""
    words = ["".join(_collapse(list(word), list(word.lower()), MAX_CHAR_NGRAM)) if len(word) >= 6 else word
             for word in raw_words]
    words = _collapse(words, [word.lower() for word in words], MAX_WORD_NGRAM)
    cleaned = " ".join(words).strip()
    if not any(char.isalnum() for char in cleaned):
        return ""
    raw_chars = sum(len(word) for word in raw_words)
    clean_chars = sum(len(word) for word in words)
    if raw_chars >= MIN_RAW_CHARS and clean_chars < PURE_LOOP_RATIO * raw_chars and clean_chars <= PURE_LOOP_MAX_CHARS:
        return ""
    return cleaned


def clean_map(transcripts):
    cleaned = {}
    unchanged = collapsed = emptied = already_empty = 0
    for key, text in tqdm(transcripts.items(), desc="clean transcripts"):
        if not text.strip():
            cleaned[key] = ""
            already_empty += 1
            continue
        result = clean_text(text)
        cleaned[key] = result
        if result == " ".join(text.split()):
            unchanged += 1
        elif not result:
            emptied += 1
        else:
            collapsed += 1
    summary = {
        "total": len(transcripts),
        "already_empty": already_empty,
        "unchanged": unchanged,
        "collapsed_kept": collapsed,
        "emptied_pure_loop": emptied,
        "raw_words": sum(len(text.split()) for text in transcripts.values()),
        "clean_words": sum(len(text.split()) for text in cleaned.values()),
    }
    return cleaned, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="source", type=Path, default=Path("cache/veritas_transcripts.json"))
    parser.add_argument("--out", type=Path, default=Path("cache/veritas_transcripts_clean.json"))
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    transcripts = json.loads(args.source.read_text(encoding="utf-8"))
    cleaned, summary = clean_map(transcripts)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(".tmp")
    temporary.write_text(json.dumps(cleaned, ensure_ascii=False), encoding="utf-8")
    temporary.replace(args.out)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
