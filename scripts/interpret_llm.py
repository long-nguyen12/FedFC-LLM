import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.federated.fedavg_lora import evaluate, load_run, write_json  # noqa: E402


def check(run, split):
    stored = json.loads((run.folder / f"scores_{split}.json").read_text(encoding="utf-8"))
    result = {}
    for name in run.names:
        _, fresh = evaluate(run.model, run.processor, run.splits[name][split], run.cfg, run.answers, run.device,
                            f"check | {name}")
        saved = {score["record_id"]: (score["logit_no"], score["logit_yes"]) for score in stored[name]}
        mismatched = [score["record_id"] for score in fresh
                      if (score["logit_no"], score["logit_yes"]) != saved[score["record_id"]]]
        result[name] = {"claims": len(fresh), "mismatched": mismatched}
    return result


ANALYSES = {"check": check}


def interpret(folder, split, analysis):
    run = load_run(folder)
    result = ANALYSES[analysis](run, split)
    write_json(run.folder / f"interpret_{analysis}_{split}.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description="Interpretability of a finished run (IN0: check)")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--analysis", choices=list(ANALYSES), default="check")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    result = interpret(args.run, args.split, args.analysis)
    print(json.dumps(result, indent=2))
    if args.analysis == "check" and any(entry["mismatched"] for entry in result.values()):
        raise SystemExit("margins differ from the run's scores file")


if __name__ == "__main__":
    main()
