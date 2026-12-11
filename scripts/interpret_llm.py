import argparse
import json
import math
import re
import statistics
import sys
from dataclasses import replace
from pathlib import Path

import torch
from safetensors.torch import load_file
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.video_claims import VideoClaim  # noqa: E402
from src.federated.fedavg_lora import (  # noqa: E402
    evaluate, load_lora, load_run, lora_inner, lora_scale, prompt_function, write_json,
)
from src.model.qwen_video import EMPTY_TRANSCRIPT, answer_logits, encode, read_video  # noqa: E402

SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
MODALITIES = ("video", "transcript", "claim")
KINDS = ("q", "k", "v", "o", "gate", "up", "down")
BLOCKS = ((0, 6), (7, 13), (14, 20), (21, 27))
GROUPS = ("all", *KINDS, *(f"layers_{first}_{last}" for first, last in BLOCKS))
ABLATIONS = {
    "no_video": {"videos": ()},
    "no_transcript": {"transcript": ""},
    "claim_only": {"videos": (), "transcript": ""},
}


def mean(values):
    values = list(values)
    return statistics.fmean(values) if values else None


def sentences(text):
    return [part.strip() for part in SENTENCE.split(text.strip()) if part.strip()] if text else []


def check(run, split):
    stored = json.loads((run.folder / f"scores_{split}.json").read_text(encoding="utf-8"))
    result = {}
    for name in run.names:
        _, fresh = evaluate(run.model, run.processor, run.splits[name][split], run.cfg, run.answers, run.device,
                            f"check | {name}", run.evidence)
        saved = {score["record_id"]: (score["logit_no"], score["logit_yes"]) for score in stored[name]}
        mismatched = [score["record_id"] for score in fresh
                      if (score["logit_no"], score["logit_yes"]) != saved[score["record_id"]]]
        result[name] = {"claims": len(fresh), "mismatched": mismatched}
    return result


def margin(run, inputs):
    logit_no, logit_yes = answer_logits(run.model, inputs, run.answers)[0].tolist()
    return logit_yes - logit_no


def encoded(run, record, frames, metadata, evidence=None):
    inputs = encode(run.processor, prompt_function(run.cfg, evidence)(run.processor, record), frames, metadata,
                    run.cfg["video"])
    return {key: value.to(run.device) for key, value in inputs.items()}


@torch.inference_mode()
def content_free(run, split):
    result = {}
    for name in run.names:
        claim = VideoClaim(f"{name}:content-free", "N/A", 0, "")
        evidence = {claim.record_id: ""} if run.evidence is not None else None
        result[name] = {"margin": margin(run, encoded(run, claim, [], [], evidence))}
    return result


def occlude(run, record):
    pairs = [read_video(path, run.cfg["video"]) for path in record.videos]
    frames, metadata = [frame for frame, _ in pairs], [meta for _, meta in pairs]
    inputs = encoded(run, record, frames, metadata, run.evidence)
    full = margin(run, inputs)
    units, offset = [], 0
    grid = inputs["video_grid_thw"].tolist() if frames else []
    for index, ((steps, height, width), meta) in enumerate(zip(grid, metadata, strict=True)):
        size = height * width
        for pair in range(steps):
            pixels = inputs["pixel_values_videos"].clone()
            pixels[offset + pair * size:offset + (pair + 1) * size] = 0
            seconds = [meta.frames_indices[2 * pair] / meta.fps, meta.frames_indices[2 * pair + 1] / meta.fps]
            units.append({"kind": "video", "video": index, "pair": pair, "seconds": seconds,
                          "effect": full - margin(run, dict(inputs, pixel_values_videos=pixels))})
        offset += steps * size
    parts = sentences(record.transcript)
    for index, sentence in enumerate(parts):
        variant = replace(record, transcript=" ".join(parts[:index] + parts[index + 1:]))
        units.append({"kind": "transcript", "index": index, "text": sentence,
                      "effect": full - margin(run, encoded(run, variant, frames, metadata, run.evidence))})
    if run.evidence is not None and run.evidence[record.record_id] != EMPTY_TRANSCRIPT:
        units.append({"kind": "evidence", "index": 0, "text": run.evidence[record.record_id],
                      "effect": full - margin(run, encoded(run, record, frames, metadata, {record.record_id: ""}))})
    words = record.claim.split()
    for index, word in enumerate(words):
        variant = replace(record, claim=" ".join(words[:index] + words[index + 1:]))
        units.append({"kind": "claim", "index": index, "text": word,
                      "effect": full - margin(run, encoded(run, variant, frames, metadata, run.evidence))})
    return {"record_id": record.record_id, "label": record.label, "margin": full, "units": units}


def occlusion_summary(claims):
    has_evidence = any(unit["kind"] == "evidence" for claim in claims for unit in claim["units"])
    modalities = (*MODALITIES, "evidence") if has_evidence else MODALITIES
    shares = {kind: [] for kind in modalities}
    peaks = {kind: [] for kind in modalities}
    by_label = {label: {kind: [] for kind in modalities} for label in (0, 1)}
    for claim in claims:
        total = sum(abs(unit["effect"]) for unit in claim["units"])
        for kind in modalities:
            effects = [abs(unit["effect"]) for unit in claim["units"] if unit["kind"] == kind]
            if effects:
                peaks[kind].append(max(effects))
            if total:
                shares[kind].append(sum(effects) / total)
                by_label[claim["label"]][kind].append(sum(effects) / total)
    return {
        "claims": len(claims),
        "share_of_abs_effect": {kind: mean(values) for kind, values in shares.items()},
        "share_by_label": {str(label): {kind: mean(values) for kind, values in kinds.items()}
                           for label, kinds in by_label.items()},
        "max_abs_effect": {kind: mean(values) for kind, values in peaks.items()},
    }


@torch.inference_mode()
def occlusion(run, split):
    result = {}
    for name in run.names:
        claims = [occlude(run, record) for record in tqdm(run.splits[name][split], desc=f"occlusion | {name}")]
        result[name] = {"summary": occlusion_summary(claims), "claims": claims}
    return result


def ablation(run, split):
    reference = json.loads((run.folder / f"metrics_{split}.json").read_text(encoding="utf-8"))["clients"]
    result = {}
    for name in run.names:
        records = run.splits[name][split]
        empty_evidence = {record.record_id: "" for record in records} if run.evidence is not None else None
        entry = {"full": {"macro_f1": reference[name]["macro_f1"], "accuracy": reference[name]["accuracy"]}}
        variants = list(ABLATIONS.items())
        if run.evidence is not None:
            variants += [("no_evidence", {}), ("claim_and_evidence", {"videos": (), "transcript": ""})]
        for variant, fields in variants:
            ev = empty_evidence if variant in ("claim_only", "no_evidence") else run.evidence
            report, _ = evaluate(run.model, run.processor, [replace(record, **fields) for record in records],
                                 run.cfg, run.answers, run.device, f"{variant} | {name}", ev)
            entry[variant] = {"macro_f1": report["macro_f1"], "accuracy": report["accuracy"],
                              "per_class_f1": report["per_class_f1"]}
        result[name] = entry
    return result


def layer(prefix):
    return int(prefix.split(".layers.")[1].split(".")[0])


def module_kind(prefix):
    return prefix.rsplit(".", 1)[1].removesuffix("_proj")


def in_group(prefix, group):
    if group == "all":
        return True
    if group.startswith("layers_"):
        first, last = (int(value) for value in group.removeprefix("layers_").split("_"))
        return first <= layer(prefix) <= last
    return module_kind(prefix) == group


def lora_norms(state, scale):
    by_kind, by_layer = {}, {}
    for prefix in sorted({key.split(".lora_")[0] for key in state}):
        a = state[f"{prefix}.lora_A.default.weight"].double()
        b = state[f"{prefix}.lora_B.default.weight"].double()
        squared = scale ** 2 * lora_inner(b, a, b, a)
        by_kind[module_kind(prefix)] = by_kind.get(module_kind(prefix), 0.0) + squared
        by_layer[layer(prefix)] = by_layer.get(layer(prefix), 0.0) + squared
    return {"by_kind": {name: math.sqrt(value) for name, value in by_kind.items()},
            "by_layer": [math.sqrt(by_layer[index]) for index in sorted(by_layer)]}


def lora(run, split):
    if run.selected is None:
        raise SystemExit("this run has no LoRA adapter")
    state = load_file(run.folder / "adapters" / f"round_{run.selected:02d}.safetensors")
    frozen = (load_file(run.folder / "adapters" / "frozen_a.safetensors")
              if run.cfg["lora"].get("freeze_a", False) else {})
    reference = json.loads((run.folder / f"metrics_{split}.json").read_text(encoding="utf-8"))["clients"]
    ablated, all_off = {}, {}
    for group in GROUPS:
        load_lora(run.model, {key: torch.zeros_like(value) if key.endswith("lora_B.default.weight")
                              and in_group(key.split(".lora_")[0], group) else value
                              for key, value in state.items()})
        ablated[group] = {}
        for name in run.names:
            report, scores = evaluate(run.model, run.processor, run.splits[name][split], run.cfg, run.answers,
                                      run.device, f"LoRA off: {group} | {name}", run.evidence)
            ablated[group][name] = {"macro_f1": report["macro_f1"],
                                    "drop": reference[name]["macro_f1"] - report["macro_f1"]}
            if group == "all":
                all_off[name] = scores
    load_lora(run.model, state)
    return {"norms": lora_norms({**frozen, **state}, lora_scale(run.cfg)), "ablation": ablated,
            "all_off_scores": all_off}


ANALYSES = {"check": check, "occlusion": occlusion, "ablation": ablation, "lora": lora,
            "content_free": content_free}


def interpret(folder, split, analysis):
    run = load_run(folder)
    result = ANALYSES[analysis](run, split)
    write_json(run.folder / f"interpret_{analysis}_{split}.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description="Interpretability of a finished run (IN0, IN1, IN2, IN4)")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--analysis", choices=list(ANALYSES), default="check")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    result = interpret(args.run, args.split, args.analysis)
    if args.analysis == "occlusion":
        print(json.dumps({name: entry["summary"] for name, entry in result.items()}, indent=2))
    elif args.analysis == "lora":
        print(json.dumps({key: value for key, value in result.items() if key != "all_off_scores"}, indent=2))
    else:
        print(json.dumps(result, indent=2))
    if args.analysis == "check" and any(entry["mismatched"] for entry in result.values()):
        raise SystemExit("margins differ from the run's scores file")


if __name__ == "__main__":
    main()
