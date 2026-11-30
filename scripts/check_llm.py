import argparse
import copy
import gc
import json
import shutil
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import explain_llm  # noqa: E402
import explanation_targets  # noqa: E402
import interpret_llm  # noqa: E402
import src.federated.fedavg_lora as fl  # noqa: E402
import src.model.qwen_video as qwen_video  # noqa: E402
from src.config import apply_overrides, load_config  # noqa: E402

TRAIN, EVAL = 4, 2
CLIP_MEAN = np.array([123, 117, 104], dtype=np.uint8)


def subset(load):
    def clients(cfg, names):
        return {name: {"train": data["train"][:TRAIN], "dev": data["dev"][:EVAL], "test": data["test"][:EVAL]}
                for name, data in load(cfg, names).items()}
    return clients


def adapters(folder):
    return {path.name: load_file(path) for path in sorted((folder / "adapters").glob("*.safetensors"))}


def same(first, second):
    return first.keys() == second.keys() and all(
        torch.equal(first[name][key], second[name][key]) for name in first for key in first[name])


def release():
    gc.collect()
    torch.cuda.empty_cache()


def keyed(scores):
    return [(score["record_id"], score["logit_no"], score["logit_yes"]) for score in scores]


def pixel_rows(cfg):
    processor = qwen_video.load_processor(cfg["model"])
    record = next(record for data in fl.load_clients(cfg, fl.CLIENTS).values() for record in data["dev"])
    frames, metadata = qwen_video.read_video(record.videos[0], cfg["video"])
    text = qwen_video.prompt(processor, replace(record, videos=record.videos[:1]))
    base = qwen_video.encode(processor, text, [frames], [metadata], cfg["video"])
    masked = frames.copy()
    masked[:2] = CLIP_MEAN
    masked = qwen_video.encode(processor, text, [masked], [metadata], cfg["video"])
    _, height, width = base["video_grid_thw"][0].tolist()
    size = height * width
    return (masked["pixel_values_videos"][:size].abs().max().item() < 0.05
            and torch.equal(masked["pixel_values_videos"][size:], base["pixel_values_videos"][size:]))


def main():
    parser = argparse.ArgumentParser(description="Check the explanation and interpretability code on a few real "
                                                 "claims before the long runs")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    fl.load_clients = subset(fl.load_clients)
    explanation_targets.load_clients = fl.load_clients
    base = load_config(args.config)
    Path(base["output_root"]).mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="check_llm_", dir=base["output_root"]))
    targets = root / "targets.json"
    train = fl.load_clients(base, fl.CLIENTS)
    targets.write_text(json.dumps({record.record_id: f"The video and the transcript are compared with the claim: "
                                                     f"{record.claim}"
                                   for data in train.values() for record in data["train"]}, ensure_ascii=False),
                       encoding="utf-8")

    def config(*items):
        return apply_overrides(copy.deepcopy(base), [f"output_root={root.as_posix()}", "training.rounds=2",
                                                     "training.accumulation=2", *items])

    try:
        fl.run(config("run_id=guard", "explanation.weight=0.5", f"explanation.targets={targets.as_posix()}",
                      "privacy.label_dp.epsilon=3"))
        guarded = False
    except ValueError:
        guarded = True
    folders = {}
    for name, items in (
        ("base", ()),
        ("conflict", ("interpretability.update_conflict=true",)),
        ("zero_weight", (f"explanation.targets={targets.as_posix()}",)),
        ("weighted", ("explanation.weight=0.5", f"explanation.targets={targets.as_posix()}")),
    ):
        folders[name] = fl.run(config(f"run_id={name}", *items))
        release()
    reference = adapters(folders["base"])
    conflict = json.loads((folders["conflict"] / "history.json").read_text(encoding="utf-8"))
    weighted = json.loads((folders["weighted"] / "history.json").read_text(encoding="utf-8"))
    for row in conflict:
        print("IN4c round", row["round"], {key: round(value, 4) for key, value in row.items()
                                          if key.startswith("update_") or key.endswith("_update_norm")})
    for row in weighted:
        print("EG0 round", row["round"], {key: value for key, value in row.items() if "explan" in key})
    check = interpret_llm.interpret(folders["base"], "dev", "check")
    release()
    explain_llm.explain_run(folders["base"], "dev")
    explanations = json.loads((folders["base"] / "explanations_dev.json").read_text(encoding="utf-8"))
    for name, rows in explanations.items():
        for row in rows:
            print("EG0", name, row["record_id"], "prediction", row["prediction"], "|", row["explanation"])
    release()
    folders["zero"] = fl.run(config("run_id=zero", "kind=zero_shot"))
    release()
    occlusion = interpret_llm.interpret(folders["base"], "dev", "occlusion")
    release()
    ablation = interpret_llm.interpret(folders["base"], "dev", "ablation")
    release()
    lora = interpret_llm.interpret(folders["base"], "dev", "lora")
    release()
    zero = json.loads((folders["zero"] / "scores_dev.json").read_text(encoding="utf-8"))
    stats = explanation_targets.make_targets(config("run_id=targets"), root / "eg2_targets.json")
    release()
    print("IN1", {name: entry["summary"]["share_of_abs_effect"] for name, entry in occlusion.items()})
    print("IN2", json.dumps(ablation))
    print("IN4 norms by module type", {name: round(value, 4) for name, value in lora["norms"]["by_kind"].items()})
    print("EG2", json.dumps(stats))
    results = {
        "EG0: explanation + label DP is refused": guarded,
        "EG0: explanation.weight 0 ignores the targets": same(reference, adapters(folders["zero_weight"])),
        "EG0: explanation.weight 0.5 trains on the targets": (
            not same(reference, adapters(folders["weighted"]))
            and all(row.get(f"{name}_explanation_loss") is not None for row in weighted for name in fl.CLIENTS)
        ),
        "EG0: every dev claim got an explanation": all(row["explanation"] for rows in explanations.values()
                                                       for row in rows),
        "IN0: margins reproduce scores_dev.json": not any(entry["mismatched"] for entry in check.values()),
        "IN4c: update_conflict does not change training": same(reference, adapters(folders["conflict"])),
        "IN4c: cosines logged every round": all("update_cosine_all" in row for row in conflict),
        "IN1: masking frame pair 0 equals zeroing its pixel rows": pixel_rows(base),
        "IN1: occlusion units for every dev claim": all(claim["units"] for entry in occlusion.values()
                                                        for claim in entry["claims"]),
        "IN2: the three input ablations were scored": all(all(variant in entry for variant in interpret_llm.ABLATIONS)
                                                          for entry in ablation.values()),
        "IN4: norms for 7 module types and 28 layers": (len(lora["norms"]["by_kind"]) == 7
                                                        and len(lora["norms"]["by_layer"]) == 28),
        "IN4: all LoRA off gives exactly the zero-shot logits": all(
            keyed(lora["all_off_scores"][name]) == keyed(zero[name]) for name in zero),
        "EG2: one target attempt per train claim": sum(
            stats[name]["labels"][label]["generated"] for name in stats for label in ("0", "1")) == 2 * TRAIN,
    }
    for name, passed in results.items():
        print("PASS" if passed else "FAIL", name)
    shutil.rmtree(root)
    if not all(results.values()):
        raise SystemExit("check failed")


if __name__ == "__main__":
    main()
