import argparse
import copy
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_llm 
import check_llm 
import interpret_llm 
import src.federated.fedavg_lora as fl 
from src.config import apply_overrides, load_config 
from src.model.qwen_video import QUESTIONS, client_prompt, load_processor 

RUNS = (
    ("base", ()),
    ("poe", ("debias.method=poe", "debias.bias_probs={bias}")),
    ("prompt", ("prompt.per_client=true",)),
    ("fedprox", ("fl.algorithm=fedprox",)),
    ("uniform", ("fl.weighting=uniform",)),
    ("ffa", ("lora.freeze_a=true",)),
    ("ffa_resumed", ("lora.freeze_a=true", "training.rounds=1")),
    ("rslora", ("lora.rslora=true",)),
    ("dora", ("lora.dora=true",)),
)


def refused(cfg):
    try:
        fl.run(cfg)
    except ValueError:
        return True
    return False


def main():
    parser = argparse.ArgumentParser(description="Check the improvement-plan code (I0-I4) on a few real claims")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    fl.load_clients = check_llm.subset(fl.load_clients)
    base = load_config(args.config)
    Path(base["output_root"]).mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="check_improve_", dir=base["output_root"]))
    splits = fl.load_clients(base, fl.CLIENTS)
    bias = root / "bias.json"
    bias.write_text(json.dumps({"probs": {record.record_id: [0.3, 0.7] if record.label else [0.7, 0.3]
                                          for data in splits.values() for records in data.values()
                                          for record in records}}), encoding="utf-8")

    def config(*items):
        return apply_overrides(copy.deepcopy(base), [
            f"output_root={root.as_posix()}", "training.rounds=2", "training.accumulation=2",
            "interpretability.update_conflict=true", *(item.format(bias=bias.as_posix()) for item in items),
        ])

    guards = {
        "PoE with label DP": refused(config("run_id=g1", "debias.method=poe", "debias.bias_probs={bias}",
                                            "privacy.label_dp.epsilon=3")),
        "PoE without bias_probs": refused(config("run_id=g2", "debias.method=poe")),
        "FedProx outside kind=federated": refused(config("run_id=g3", "fl.algorithm=fedprox", "kind=centralized")),
        "unknown fl.weighting": refused(config("run_id=g4", "fl.weighting=equal")),
    }
    folders = {}
    for name, items in RUNS:
        folders[name] = fl.run(config(f"run_id={name}", *items))
        check_llm.release()
    used = yaml.safe_load((folders["ffa_resumed"] / "config_used.yaml").read_text(encoding="utf-8"))
    used["training"]["rounds"] = 2
    (folders["ffa_resumed"] / "config_used.yaml").write_text(yaml.safe_dump(used, sort_keys=False), encoding="utf-8")
    fl.resume(folders["ffa_resumed"])
    check_llm.release()
    history = {name: json.loads((folder / "history.json").read_text(encoding="utf-8"))
               for name, folder in folders.items()}
    for name in ("base", "ffa"):
        for row in history[name]:
            print("I0", name, "round", row["round"], {key: round(value, 6) for key, value in row.items()
                                                       if key.startswith("aggregation_gap_")})
    free = interpret_llm.interpret(folders["base"], "dev", "content_free")
    check_llm.release()
    norms = interpret_llm.interpret(folders["ffa"], "dev", "lora")["norms"]
    check_llm.release()
    calibration = analyze_llm.calibrate(folders["base"], "dev")
    print("I1", json.dumps(free), json.dumps(calibration))
    adapters = {name: check_llm.adapters(folder) for name, folder in folders.items()}
    ffa_rounds = {name: state for name, state in adapters["ffa"].items() if name.startswith("round_")}
    reference = adapters["base"]
    text = client_prompt(load_processor(base["model"]), splits["veritas"]["dev"][0])
    results = {
        **{f"guard: {name} is refused": value for name, value in guards.items()},
        "I0: aggregation gap logged every round": all(row.get("aggregation_gap_all", -1) >= 0 for row in history["base"]),
        "I4a: frozen A gives a zero aggregation gap": all(row["aggregation_gap_all"] < 1e-6 for row in history["ffa"]),
        "I4a: only B leaves the client": (bool(ffa_rounds)
                                          and all(".lora_B." in key for state in ffa_rounds.values() for key in state)),
        "I4a: resume with frozen A equals a continuous run": check_llm.same(adapters["ffa"], adapters["ffa_resumed"]),
        "I4a: LoRA norms use the frozen A": len(norms["by_kind"]) == 7 and len(norms["by_layer"]) == 28,
        "I1: content-free margin for each client": all(math.isfinite(entry["margin"]) for entry in free.values()),
        "I1: raw, logit-adjusted and contextual scores": all({"raw", "logit_adjusted", "contextual"} <= set(entry)
                                                             for entry in calibration.values()),
        "I2: PoE changes training": not check_llm.same(reference, adapters["poe"]),
        "I3a: the per-client question is in the prompt": QUESTIONS["veritas"] in text,
        "I3a: per-client prompts change training": not check_llm.same(reference, adapters["prompt"]),
        "I3b: FedProx changes training": not check_llm.same(reference, adapters["fedprox"]),
        "I3c: uniform weights equal sample weights for equal client sizes": check_llm.same(reference,
                                                                                           adapters["uniform"]),
        "I4b: rsLoRA changes training": not check_llm.same(reference, adapters["rslora"]),
        "I4b: DoRA trains magnitude vectors": any("lora_magnitude_vector" in key for state in adapters["dora"].values()
                                                  for key in state),
    }
    for name, passed in results.items():
        print("PASS" if passed else "FAIL", name)
    shutil.rmtree(root)
    if not all(results.values()):
        raise SystemExit("check failed")


if __name__ == "__main__":
    main()
