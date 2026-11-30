import argparse
import functools
import json
import statistics
import sys
from pathlib import Path

import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from explain_llm import OUTSIDE  # noqa: E402
from src.config import apply_overrides, load_config  # noqa: E402
from src.federated.fedavg_lora import CLIENTS, load_clients, seed_everything, write_json  # noqa: E402
from src.model.qwen_video import (  # noqa: E402
    EMPTY_TRANSCRIPT, answer_ids, chat, claim_loader, generate_text, judge, load_model, load_processor,
)

VERDICT = {0: "not accurate", 1: "accurate"}
INSTRUCTION = (
    "Write 2-3 sentences in English that explain why the claim is {verdict}, using only what can be seen in the "
    "video or heard in the transcript. Do not mention fact-checkers, articles, reviews or any other source, and "
    "do not add dates or names that do not appear in the video or the transcript."
)
MIN_TOKENS, MAX_TOKENS = 20, 120
SAVE_EVERY = 100
REASONS = ("outside_source", "length", "inconsistent")


def hints(cfg, names):
    notes = {}
    if "true" in names:
        for path in (Path(cfg["data"]["true_root"]) / "train_val").glob("*.json"):
            entry = json.loads(path.read_text(encoding="utf-8"))
            notes[f"true:{path.stem}"] = ((entry.get("summary_rationales") or {}).get("synthesized_rationale")
                                          or "").strip()
    if "veritas" in names:
        for claim in json.loads((Path(cfg["data"]["veritas_root"]) / "claims.json").read_text(encoding="utf-8")):
            verdict = claim.get("verdict") or {}
            parts = [(item.get("authenticity") or {}).get("explanation") for item in verdict.get("media_verdicts") or []
                     if str(item.get("reference", "")).startswith("<video")]
            parts += [verdict[key].get("explanation") for key in ("context_coverage", "veracity")
                      if isinstance(verdict.get(key), dict)]
            notes[f"veritas:{claim['claim_id']}"] = " ".join(part.strip() for part in parts if part)
    return notes


def teacher_prompt(processor, record, notes):
    verdict = VERDICT[record.label]
    text = (f"Transcript: {record.transcript or EMPTY_TRANSCRIPT}\nClaim: {record.claim}\n"
            f"A fact-checker rated this claim as {verdict}. Their notes, for your reference only: "
            f"{notes.get(record.record_id) or '(none)'}\n{INSTRUCTION.format(verdict=verdict)}")
    return chat(processor, len(record.videos), text)


def save(path, payload):
    temporary = path.with_name(f"{path.name}.tmp")
    write_json(temporary, payload)
    temporary.replace(path)


def target_stats(done):
    stats = {}
    for name in CLIENTS:
        labels = {}
        for label in (0, 1):
            entries = [entry for entry in done.values() if entry["client"] == name and entry["label"] == label]
            kept = [entry for entry in entries if not entry["reasons"]]
            labels[str(label)] = {
                "generated": len(entries),
                "kept": len(kept),
                "keep_rate": len(kept) / len(entries) if entries else None,
                "rejected": {reason: sum(reason in entry["reasons"] for entry in entries) for reason in REASONS},
                "mean_tokens_kept": statistics.fmean(entry["tokens"] for entry in kept) if kept else None,
            }
        rates = [value["keep_rate"] for value in labels.values() if value["keep_rate"] is not None]
        stats[name] = {
            "labels": labels,
            "keep_rate_at_least_0.7": len(rates) == 2 and min(rates) >= 0.7,
            "label_gap_at_most_0.1": len(rates) == 2 and max(rates) - min(rates) <= 0.1,
        }
    return stats


def make_targets(cfg, out):
    seed_everything(cfg["seed"])
    splits = load_clients(cfg, CLIENTS)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = load_processor(cfg["model"])
    answers = answer_ids(processor)
    model = load_model(cfg["model"], device)
    model.eval()
    prompt = functools.partial(teacher_prompt, notes=hints(cfg, CLIENTS))
    path = out.with_name(f"{out.stem}_all.json")
    done = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for name in CLIENTS:
        records = [record for record in splits[name]["train"] if record.record_id not in done]
        loader = claim_loader(processor, records, cfg["video"], cfg["data"]["num_workers"], prompt)
        for index, (record, (inputs, label)) in enumerate(
            zip(records, tqdm(loader, desc=f"EG2 targets | {name}"), strict=True), 1
        ):
            inputs = {key: value.to(device) for key, value in inputs.items()}
            text = generate_text(model, processor, inputs, cfg["explanation"]["max_tokens"])
            tokens = len(processor.tokenizer.encode(text, add_special_tokens=False))
            reasons = []
            if OUTSIDE.search(text):
                reasons.append("outside_source")
            if not MIN_TOKENS <= tokens <= MAX_TOKENS:
                reasons.append("length")
            if judge(model, processor, answers, device, record.claim, text) != label:
                reasons.append("inconsistent")
            done[record.record_id] = {"client": name, "label": label, "text": text, "tokens": tokens,
                                      "reasons": reasons}
            if index % SAVE_EVERY == 0:
                save(path, done)
        save(path, done)
    save(out, {record_id: entry["text"] for record_id, entry in done.items() if not entry["reasons"]})
    stats = target_stats(done)
    write_json(out.with_name(f"{out.stem}_stats.json"), stats)
    return stats


def main():
    parser = argparse.ArgumentParser(description="EG2: grounded explanation targets for the train claims")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("cache/explanation_targets.json"))
    parser.add_argument("overrides", nargs="*", metavar="key.path=value")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    print(json.dumps(make_targets(apply_overrides(load_config(args.config), args.overrides), args.out), indent=2))


if __name__ == "__main__":
    main()
