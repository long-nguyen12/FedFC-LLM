import argparse
import contextlib
import json
import random
import re
import statistics
import sys
from pathlib import Path

import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from perceptual_llm import permuted  # noqa: E402
from src.federated.fedavg_lora import load_run, write_json  # noqa: E402
from src.model.qwen_video import QUESTION, answer_logits, claim_loader, explain  # noqa: E402

SEED = 42
GRAM = 8
SWAPS = {"video": "videos", "transcript": "transcript"}
OUTSIDE = re.compile(
    r"\b(snopes|the review|review|article|according to|reported|we contacted|told|source[sd]?|https?://|www\.)\b",
    re.IGNORECASE,
)


def rouge_l(first, second):
    x, y = first.lower().split(), second.lower().split()
    row = [0] * (len(y) + 1)
    for word in x:
        diagonal = 0
        for j in range(1, len(y) + 1):
            above = row[j]
            row[j] = diagonal + 1 if word == y[j - 1] else max(above, row[j - 1])
            diagonal = above
    if not row[-1]:
        return 0.0
    precision, recall = row[-1] / len(x), row[-1] / len(y)
    return 2 * precision * recall / (precision + recall)


def grams(text):
    words = text.lower().split()
    return {tuple(words[i:i + GRAM]) for i in range(len(words) - GRAM + 1)}


def references(cfg, names):
    texts = {}
    if "true" in names:
        root = Path(cfg["data"]["true_root"])
        for split in ("train_val", "test"):
            for path in (root / split).glob("*.json"):
                entry = json.loads(path.read_text(encoding="utf-8"))
                texts[f"true:{path.stem}"] = (entry.get("original_rationales") or {}).get("main_rationale") or ""
    if "veritas" in names:
        for claim in json.loads((Path(cfg["data"]["veritas_root"]) / "claims.json").read_text(encoding="utf-8")):
            media = (claim.get("verdict") or {}).get("media_verdicts") or []
            texts[f"veritas:{claim['claim_id']}"] = " ".join(
                (item.get("authenticity") or {}).get("explanation") or "" for item in media
                if str(item.get("reference", "")).startswith("<video")
            ).strip()
    return texts


def train_grams(cfg):
    if cfg["explanation"]["targets"] is None:
        return None
    seen = {}
    for record_id, text in json.loads(Path(cfg["explanation"]["targets"]).read_text(encoding="utf-8")).items():
        seen.setdefault(record_id.split(":")[0], set()).update(grams(text))
    return seen


def generate(run, records, predicted, desc):
    loader = claim_loader(run.processor, records, run.cfg["video"], run.cfg["data"]["num_workers"])
    texts = []
    for record, (inputs, _) in zip(records, tqdm(loader, desc=desc), strict=True):
        inputs = {key: value.to(run.device) for key, value in inputs.items()}
        answer = run.answers[predicted[record.record_id]]
        texts.append(explain(run.model, run.processor, inputs, answer, run.cfg["explanation"]["max_tokens"]))
    return texts


@torch.inference_mode()
def consistent(run, records, texts, predicted):
    base = run.model.disable_adapter() if run.selected is not None else contextlib.nullcontext()
    agree = []
    with base:
        for record, text in zip(records, texts, strict=True):
            content = [{"type": "text", "text": f"Claim: {record.claim}\nExplanation: {text}\n{QUESTION}"}]
            prompt = run.processor.apply_chat_template([{"role": "user", "content": content}],
                                                       add_generation_prompt=True, tokenize=False)
            inputs = run.processor(text=[prompt], return_tensors="pt")
            inputs = {key: value.to(run.device) for key, value in inputs.items()}
            logit_no, logit_yes = answer_logits(run.model, inputs, run.answers)[0].tolist()
            agree.append(int(logit_yes > logit_no) == predicted[record.record_id])
    return agree


def mean(values):
    values = list(values)
    return statistics.fmean(values) if values else None


def summary(rows, seen):
    return {
        "claims": len(rows),
        "consistency": mean(row["consistent"] for row in rows),
        "outside_source_rate": mean(row["outside_source"] for row in rows),
        "rouge_l_video_swap": mean(row["rouge_l_video_swap"] for row in rows),
        "rouge_l_transcript_swap": mean(row["rouge_l_transcript_swap"] for row in rows),
        "rouge_l_reference": mean(row["rouge_l_reference"] for row in rows if row["rouge_l_reference"] is not None),
        "memorized_rate": None if seen is None else mean(bool(grams(row["explanation"]) & seen) for row in rows),
        "mean_words": mean(len(row["explanation"].split()) for row in rows),
    }


def explain_run(folder, split):
    run = load_run(folder)
    scores = json.loads((run.folder / f"scores_{split}.json").read_text(encoding="utf-8"))
    reference = references(run.cfg, run.names)
    seen = train_grams(run.cfg)
    rows, metrics = {}, {}
    for name in run.names:
        records = run.splits[name][split]
        predicted = {score["record_id"]: int(score["logit_yes"] > score["logit_no"]) for score in scores[name]}
        texts = {"original": generate(run, records, predicted, f"explain | {name}")}
        for kind, field in SWAPS.items():
            swapped = permuted(records, field, random.Random(f"{SEED}:{name}:{kind}:0"))
            texts[kind] = generate(run, swapped, predicted, f"explain, {kind} swapped | {name}")
        agree = consistent(run, records, texts["original"], predicted)
        rows[name] = []
        for index, record in enumerate(records):
            text = texts["original"][index]
            gold = reference.get(record.record_id) or ""
            rows[name].append({
                "record_id": record.record_id,
                "label": record.label,
                "prediction": predicted[record.record_id],
                "explanation": text,
                "explanation_video_swap": texts["video"][index],
                "explanation_transcript_swap": texts["transcript"][index],
                "consistent": agree[index],
                "outside_source": bool(OUTSIDE.search(text)),
                "rouge_l_video_swap": rouge_l(text, texts["video"][index]),
                "rouge_l_transcript_swap": rouge_l(text, texts["transcript"][index]),
                "rouge_l_reference": rouge_l(text, gold) if gold else None,
            })
        metrics[name] = summary(rows[name], None if seen is None else seen.get(name, set()))
    write_json(run.folder / f"explanations_{split}.json", rows)
    write_json(run.folder / f"explanation_metrics_{split}.json", metrics)
    return metrics


def main():
    parser = argparse.ArgumentParser(description="EG1/EG4: explanation after the predicted answer, with metrics")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(explain_run(args.run, args.split), indent=2))


if __name__ == "__main__":
    main()
