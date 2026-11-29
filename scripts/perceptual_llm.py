import argparse
import json
import random
import statistics
import sys
from dataclasses import replace
from pathlib import Path

import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config  # noqa: E402
from src.federated.fedavg_lora import client_names, evaluate, load_clients, load_lora, seed_everything, write_json  # noqa: E402
from src.model.qwen_video import add_lora, answer_ids, load_model, load_processor  # noqa: E402

DRAWS = 5
SEED = 42
FIELDS = {"video": "videos", "transcript": "transcript"}


def permuted(records, field, rng):
    donors = []
    for index in range(len(records)):
        donor = index
        while donor == index:
            donor = rng.randrange(len(records))
        donors.append(donor)
    return [replace(record, **{field: getattr(records[donor], field)}) for record, donor in zip(records, donors)]


def main():
    parser = argparse.ArgumentParser(description="P2.5: drop in dev macro-F1 when videos or transcripts are swapped")
    parser.add_argument("--run", type=Path, required=True)
    run = parser.parse_args().run
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config(run / "config_used.yaml")
    reference = json.loads((run / "metrics_dev.json").read_text(encoding="utf-8"))
    seed_everything(cfg["seed"])
    names = client_names(cfg)
    splits = load_clients(cfg, names)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = load_processor(cfg["model"])
    answers = answer_ids(processor)
    model = load_model(cfg["model"], device)
    selected = reference["selected_round"]
    if selected is not None:
        model = add_lora(model, cfg["lora"], False)
        load_lora(model, load_file(run / "adapters" / f"round_{selected:02d}.safetensors"))
    result = {"run": run.name, "split": "dev", "seed": SEED, "draws": DRAWS, "selected_round": selected,
              "clients": {}}
    for name in names:
        records = splits[name]["dev"]
        full, _ = evaluate(model, processor, records, cfg, answers, device, f"unpermuted | {name}")
        if full["macro_f1"] != reference["clients"][name]["macro_f1"]:
            raise SystemExit(f"{name}: unpermuted macro-F1 {full['macro_f1']} differs from metrics_dev.json")
        entry = {"macro_f1": full["macro_f1"], "per_class_f1": full["per_class_f1"], "modalities": {}}
        for kind, field in FIELDS.items():
            draws = []
            for draw in range(DRAWS):
                swapped = permuted(records, field, random.Random(f"{SEED}:{name}:{kind}:{draw}"))
                draws.append(evaluate(model, processor, swapped, cfg, answers, device,
                                      f"{kind} draw {draw + 1} | {name}")[0])
            mean = statistics.fmean(draw["macro_f1"] for draw in draws)
            entry["modalities"][kind] = {
                "draws": [draw["macro_f1"] for draw in draws],
                "permuted_mean": mean,
                "permuted_std": statistics.stdev(draw["macro_f1"] for draw in draws),
                "score": full["macro_f1"] - mean,
                "normalized": (full["macro_f1"] - mean) / full["macro_f1"] if full["macro_f1"] else None,
                "per_class_score": [value - statistics.fmean(draw["per_class_f1"][index] for draw in draws)
                                    for index, value in enumerate(full["per_class_f1"])],
            }
        result["clients"][name] = entry
    write_json(run / "perceptual_dev.json", result)
    print(json.dumps(result["clients"], indent=2))


if __name__ == "__main__":
    main()
