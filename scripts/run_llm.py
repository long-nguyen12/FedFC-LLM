import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import apply_overrides, load_config  # noqa: E402
from src.federated.fedavg_lora import resume, run  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path)
    source.add_argument("--resume", type=Path)
    parser.add_argument("overrides", nargs="*", metavar="key.path=value")
    args = parser.parse_args()
    if args.resume and args.overrides:
        parser.error("--resume uses the run's config_used.yaml; overrides are not allowed")
    if args.resume:
        print(resume(args.resume))
    else:
        print(run(apply_overrides(load_config(args.config), args.overrides)))


if __name__ == "__main__":
    main()
