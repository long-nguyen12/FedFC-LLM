import argparse
import json
import random
import statistics
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.federated.fedavg_lora import evaluate, load_run, write_json  # noqa: E402

DRAWS = 5
SEED = 42
FIELDS = {"video": "videos", "transcript": "transcript"}


def _donors(count, rng):
    donors = []
    for index in range(count):
        donor = index
        while donor == index:
            donor = rng.randrange(count)
        donors.append(donor)
    return donors


def permuted(records, field, rng):
    donors = _donors(len(records), rng)
    return [replace(record, **{field: getattr(records[donor], field)}) for record, donor in zip(records, donors)]


def permuted_evidence(records, evidence, rng):
    donors = _donors(len(records), rng)
    return {record.record_id: evidence[records[donor].record_id] for record, donor in zip(records, donors)}


def summarize(full, draws):
    mean = statistics.fmean(draw["macro_f1"] for draw in draws)
    return {
        "draws": [draw["macro_f1"] for draw in draws],
        "permuted_mean": mean,
        "permuted_std": statistics.stdev(draw["macro_f1"] for draw in draws),
        "score": full["macro_f1"] - mean,
        "normalized": (full["macro_f1"] - mean) / full["macro_f1"] if full["macro_f1"] else None,
        "per_class_score": [value - statistics.fmean(draw["per_class_f1"][index] for draw in draws)
                            for index, value in enumerate(full["per_class_f1"])],
    }


def main():
    parser = argparse.ArgumentParser(description="P2.5/WS5: drop in dev macro-F1 when inputs are swapped")
    parser.add_argument("--run", type=Path, required=True)
    folder = parser.parse_args().run
    sys.stdout.reconfigure(encoding="utf-8")
    reference = json.loads((folder / "metrics_dev.json").read_text(encoding="utf-8"))
    run = load_run(folder)
    result = {"run": folder.name, "split": "dev", "seed": SEED, "draws": DRAWS, "selected_round": run.selected,
              "clients": {}}
    for name in run.names:
        records = run.splits[name]["dev"]
        full, _ = evaluate(run.model, run.processor, records, run.cfg, run.answers, run.device,
                           f"unpermuted | {name}", run.evidence)
        if full["macro_f1"] != reference["clients"][name]["macro_f1"]:
            raise SystemExit(f"{name}: unpermuted macro-F1 {full['macro_f1']} differs from metrics_dev.json")
        entry = {"macro_f1": full["macro_f1"], "per_class_f1": full["per_class_f1"], "modalities": {}}
        for kind, field in FIELDS.items():
            draws = []
            for draw in range(DRAWS):
                swapped = permuted(records, field, random.Random(f"{SEED}:{name}:{kind}:{draw}"))
                draws.append(evaluate(run.model, run.processor, swapped, run.cfg, run.answers, run.device,
                                      f"{kind} draw {draw + 1} | {name}", run.evidence)[0])
            entry["modalities"][kind] = summarize(full, draws)
        if run.evidence is not None:
            draws = []
            for draw in range(DRAWS):
                swapped_ev = permuted_evidence(records, run.evidence, random.Random(f"{SEED}:{name}:evidence:{draw}"))
                draws.append(evaluate(run.model, run.processor, records, run.cfg, run.answers, run.device,
                                      f"evidence draw {draw + 1} | {name}", swapped_ev)[0])
            entry["modalities"]["evidence"] = summarize(full, draws)
        result["clients"][name] = entry
    write_json(folder / "perceptual_dev.json", result)
    print(json.dumps(result["clients"], indent=2))


if __name__ == "__main__":
    main()
