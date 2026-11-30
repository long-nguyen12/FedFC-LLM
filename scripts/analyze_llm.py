import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from explain_llm import lcs  # noqa: E402
from src.config import load_config  # noqa: E402
from src.data.video_claims import load_true, load_veritas  # noqa: E402
from src.federated.fedavg_lora import classification_metrics, write_json  # noqa: E402

MIN_GROUP = 30
QUOTE_RECALL, QUOTE_WORDS, TOP = 0.6, 4, 3
VISUAL = re.compile(
    r"\b(video|footage|clip|scene|frames?|visible|on[- ]screen|image|picture|seen|shows?|shown|showing)\b",
    re.IGNORECASE,
)


def language(text):
    return "non_ascii" if sum(ord(char) > 127 for char in text) > 0.1 * max(len(text), 1) else "ascii"


def attributes(cfg):
    values = {}
    for records in load_true(cfg["data"]["true_root"]).values():
        for record in records:
            values[record.record_id] = {"platform": record.group or "unknown", "language": language(record.claim)}
    claims = {f"veritas:{claim['claim_id']}": claim for claim in
              json.loads((Path(cfg["data"]["veritas_root"]) / "claims.json").read_text(encoding="utf-8"))}
    for records in load_veritas(cfg["data"]["veritas_root"], defaultdict(str)).values():
        for record in records:
            values[record.record_id] = {
                "quarter": record.group,
                "rewritten": "yes" if claims[record.record_id].get("is_rectified") else "no",
                "language": language(record.claim),
            }
    return values


def groups(folder, split):
    values = attributes(load_config(folder / "config_used.yaml"))
    scores = json.loads((folder / f"scores_{split}.json").read_text(encoding="utf-8"))
    result = {}
    for name, rows in scores.items():
        result[name] = {}
        for key in sorted({key for row in rows for key in values[row["record_id"]]}):
            buckets = defaultdict(list)
            for row in rows:
                buckets[values[row["record_id"]][key]].append(row)
            result[name][key] = {}
            for value, members in sorted(buckets.items()):
                report = classification_metrics([member["label"] for member in members],
                                                [int(member["logit_yes"] > member["logit_no"]) for member in members])
                result[name][key][value] = {"claims": len(members), "macro_f1": report["macro_f1"],
                                            "accuracy": report["accuracy"], "too_few": len(members) < MIN_GROUP}
    return result


def quotes(sentence, words):
    parts = sentence.lower().split()
    return len(parts) >= QUOTE_WORDS and lcs(parts, words) / len(parts) >= QUOTE_RECALL


def faithfulness(folder, split):
    explanations = json.loads((folder / f"explanations_{split}.json").read_text(encoding="utf-8"))
    occlusion = json.loads((folder / f"interpret_occlusion_{split}.json").read_text(encoding="utf-8"))
    result = {}
    for name, rows in explanations.items():
        units = {claim["record_id"]: claim["units"] for claim in occlusion[name]["claims"]}
        quoted = visual = quoted_hits = visual_hits = 0
        for row in rows:
            claim_units = units[row["record_id"]]
            words = row["explanation"].lower().split()
            total = sum(abs(unit["effect"]) for unit in claim_units)
            sentences = [unit for unit in claim_units if unit["kind"] == "transcript"]
            cited = [unit for unit in sentences if quotes(unit["text"], words)]
            if cited:
                quoted += 1
                top = sorted(sentences, key=lambda unit: abs(unit["effect"]), reverse=True)[:TOP]
                quoted_hits += any(unit in top for unit in cited)
            if VISUAL.search(row["explanation"]):
                visual += 1
                video = sum(abs(unit["effect"]) for unit in claim_units if unit["kind"] == "video")
                visual_hits += bool(total) and video / total >= 1 / 3
        result[name] = {
            "explanations": len(rows),
            "quote_a_transcript_sentence": quoted,
            "quoted_sentence_in_top3": quoted_hits / quoted if quoted else None,
            "mention_visual_content": visual,
            "visual_with_video_share_at_least_one_third": visual_hits / visual if visual else None,
        }
    return result


ANALYSES = {"groups": groups, "faithfulness": faithfulness}


def main():
    parser = argparse.ArgumentParser(description="Laptop analyses of copied run outputs (IN3, EG4 faithfulness)")
    parser.add_argument("analysis", choices=list(ANALYSES))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    result = ANALYSES[args.analysis](args.run, args.split)
    write_json(args.run / f"analysis_{args.analysis}_{args.split}.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
