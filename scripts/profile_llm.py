import argparse
import json
import sys
import time
from pathlib import Path

import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import apply_overrides, load_config  # noqa: E402
from src.federated.fedavg_lora import (  # noqa: E402
    CLIENTS, evaluate, load_clients, load_evidence, local_epoch, prompt_function, seed_everything,
)
from src.model.qwen_video import (  # noqa: E402
    add_lora, answer_ids, answer_logits, claim_loader, claim_tokens, load_model, load_processor,
)

THROUGHPUT_CLAIMS = 50


def main():
    parser = argparse.ArgumentParser(description="P2.1: peak memory on the longest claims and tokens/s")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("overrides", nargs="*", metavar="key.path=value")
    args = parser.parse_args()
    cfg = apply_overrides(load_config(args.config), args.overrides)
    seed_everything(cfg["seed"])
    splits = load_clients(cfg, CLIENTS)
    device = torch.device("cuda")
    processor = load_processor(cfg["model"])
    answers = answer_ids(processor)
    evidence = load_evidence(cfg, CLIENTS, processor)
    text = prompt_function(cfg, evidence)
    longest = {}
    for name in CLIENTS:
        records = [record for split in splits[name].values() for record in split]
        counts = [claim_tokens(processor, record, cfg["video"], text)
                  for record in tqdm(records, desc=f"count tokens | {name}")]
        index = max(range(len(records)), key=counts.__getitem__)
        longest[name] = {"record": records[index], "tokens": counts[index]}
    model = add_lora(load_model(cfg["model"], device), cfg["lora"], cfg["training"]["gradient_checkpointing"])
    model.train()
    report = {"gpu": torch.cuda.get_device_name(0), "longest": {}}
    for name, entry in longest.items():
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        inputs, label = next(iter(claim_loader(processor, [entry["record"]], cfg["video"], 0, text)))
        inputs = {key: value.to(device) for key, value in inputs.items()}
        target = torch.tensor([label], device=device)
        torch.nn.functional.cross_entropy(answer_logits(model, inputs, answers), target).backward()
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        report["longest"][name] = {
            "record_id": entry["record"].record_id,
            "tokens": entry["tokens"],
            "processor_tokens": inputs["input_ids"].shape[1],
            "peak_memory_gib": torch.cuda.max_memory_allocated() / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            "seconds": time.perf_counter() - start,
        }
    records = splits["true"]["train"][:THROUGHPUT_CLAIMS]
    start = time.perf_counter()
    for _ in tqdm(claim_loader(processor, records, cfg["video"], cfg["data"]["num_workers"], text),
                  desc="Loader | profile"):
        pass
    loader_seconds = time.perf_counter() - start
    torch.cuda.reset_peak_memory_stats()
    stats = local_epoch(model, processor, records, cfg, "profile", answers, device, "Train | profile",
                        evidence=evidence)
    start = time.perf_counter()
    evaluate(model, processor, records, cfg, answers, device, "Eval | profile", evidence=evidence)
    eval_seconds = time.perf_counter() - start
    report["throughput"] = {
        "claims": len(records),
        "loader_claims_per_second": len(records) / loader_seconds,
        "train_tokens_per_second": stats["tokens"] / stats["seconds"],
        "eval_tokens_per_second": stats["tokens"] / eval_seconds,
        "peak_memory_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
