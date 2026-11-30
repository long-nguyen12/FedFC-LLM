import argparse
import copy
import gc
import json
import shutil
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import explain_llm  # noqa: E402
import interpret_llm  # noqa: E402
import src.federated.fedavg_lora as fl  # noqa: E402
from src.config import apply_overrides, load_config  # noqa: E402

TRAIN, EVAL = 4, 2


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


def main():
    parser = argparse.ArgumentParser(description="Check EG0, IN0 and IN4c on a few real claims before the long runs")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    fl.load_clients = subset(fl.load_clients)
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
    }
    for name, passed in results.items():
        print("PASS" if passed else "FAIL", name)
    shutil.rmtree(root)
    if not all(results.values()):
        raise SystemExit("check failed")


if __name__ == "__main__":
    main()
