import json
import math
import os
import random
import statistics
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from safetensors.torch import load_file, save_file
from tqdm import tqdm

from src.config import load_config
from src.data.video_claims import load_true, load_veritas
from src.model.qwen_video import add_lora, answer_ids, answer_logits, claim_loader, load_model, load_processor

CLIENTS = ("true", "veritas")
KINDS = ("federated", "centralized", "local_true", "local_veritas", "zero_shot")


def seed_everything(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def keep_probability(epsilon, classes):
    return 1.0 / (1.0 + (classes - 1) * math.exp(-epsilon))


def randomized_response(labels, classes, epsilon, rng):
    keep = keep_probability(epsilon, len(classes))
    released = []
    for label in labels:
        if rng.random() < keep:
            released.append(label)
        else:
            released.append(rng.choice([other for other in classes if other != label]))
    return released


def label_dp(train, epsilon, seed):
    released, clients = {}, {}
    for client, records in train.items():
        rng = random.Random(f"label_dp:{seed}:{client}")
        labels = randomized_response([record.label for record in records], [0, 1], epsilon, rng)
        released[client] = [replace(record, label=label) for record, label in zip(records, labels, strict=True)]
        clients[client] = {"classes": [0, 1], "keep_probability": keep_probability(epsilon, 2)}
    info = {
        "mechanism": "randomized response on each client's train labels, one release before training "
                     "(Ghazi et al. 2021); training on the released labels is post-processing",
        "epsilon": epsilon,
        "delta": 0.0,
        "protects": "the label of each train claim; not claim membership, video or transcript",
        "clients": clients,
    }
    return released, info


def classification_metrics(targets, predictions, num_classes=2):
    confusion = [[0] * num_classes for _ in range(num_classes)]
    for target, prediction in zip(targets, predictions, strict=True):
        confusion[target][prediction] += 1
    supports = [sum(row) for row in confusion]
    f1 = []
    for index in range(num_classes):
        denominator = supports[index] + sum(row[index] for row in confusion)
        f1.append(2 * confusion[index][index] / denominator if denominator else 0.0)
    return {
        "sample_count": len(targets),
        "macro_f1": sum(f1) / num_classes,
        "accuracy": sum(confusion[i][i] for i in range(num_classes)) / len(targets),
        "confusion_matrix": confusion,
        "class_support": supports,
        "per_class_f1": f1,
    }


def client_names(cfg):
    return [cfg["kind"].removeprefix("local_")] if cfg["kind"].startswith("local_") else list(CLIENTS)


def load_clients(cfg, names):
    data, splits = cfg["data"], {}
    if "true" in names:
        splits["true"] = load_true(data["true_root"])
    if "veritas" in names:
        transcripts = json.loads(Path(data["veritas_transcripts"]).read_text(encoding="utf-8"))
        splits["veritas"] = load_veritas(data["veritas_root"], transcripts)
    return splits


def lora_state(model):
    return {name: param.detach().to("cpu", copy=True) for name, param in model.named_parameters()
            if param.requires_grad}


def load_lora(model, state):
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name, value in state.items():
            params[name].copy_(value)


def fedavg(states, sizes):
    total = sum(sizes)
    return {name: sum(state[name] * (size / total) for state, size in zip(states, sizes, strict=True))
            for name in states[0]}


def local_epoch(model, processor, records, cfg, key, answers, device, desc):
    rng = random.Random(key)
    order = list(range(len(records)))
    rng.shuffle(order)
    torch.manual_seed(rng.getrandbits(63))
    training = cfg["training"]
    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=training["learning_rate"], weight_decay=training["weight_decay"])
    size = training["accumulation"]
    loader = claim_loader(processor, [records[i] for i in order], cfg["video"], cfg["data"]["num_workers"])
    model.train()
    losses, tokens, start = [], 0, time.perf_counter()
    for index, (inputs, label) in enumerate(tqdm(loader, desc=desc)):
        group = min(size, len(order) - index // size * size)
        inputs = {key: value.to(device) for key, value in inputs.items()}
        target = torch.tensor([label], device=device)
        loss = torch.nn.functional.cross_entropy(answer_logits(model, inputs, answers), target)
        (loss / group).backward()
        losses.append(loss.item())
        tokens += inputs["input_ids"].shape[1]
        if (index + 1) % size == 0 or index + 1 == len(order):
            torch.nn.utils.clip_grad_norm_(params, training["max_grad_norm"])
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    return {
        "loss": statistics.fmean(losses),
        "optimizer_steps": math.ceil(len(order) / size),
        "tokens": tokens,
        "seconds": time.perf_counter() - start,
    }


@torch.inference_mode()
def evaluate(model, processor, records, cfg, answers, device, desc):
    model.eval()
    loader = claim_loader(processor, records, cfg["video"], cfg["data"]["num_workers"])
    scores = []
    for record, (inputs, label) in zip(records, tqdm(loader, desc=desc), strict=True):
        inputs = {key: value.to(device) for key, value in inputs.items()}
        logit_no, logit_yes = answer_logits(model, inputs, answers)[0].tolist()
        scores.append({"record_id": record.record_id, "label": label, "logit_no": logit_no, "logit_yes": logit_yes})
    predictions = [int(score["logit_yes"] > score["logit_no"]) for score in scores]
    return classification_metrics([score["label"] for score in scores], predictions), scores


def _selection(history):
    best, stale = None, 0
    for row in history:
        if best is None or row["selection_score"] > best["selection_score"]:
            best, stale = row, 0
        else:
            stale += 1
    return best, stale


def _history_row(step, dev, stats, start, device):
    tokens = sum(value["tokens"] for value in stats.values())
    seconds = sum(value["seconds"] for value in stats.values())
    return {
        "round": step,
        "selection_score": statistics.fmean(report["macro_f1"] for report in dev.values()),
        **{f"{name}_dev_macro_f1": report["macro_f1"] for name, report in dev.items()},
        **{f"{name}_dev_accuracy": report["accuracy"] for name, report in dev.items()},
        **{f"{name}_train_loss": value["loss"] for name, value in stats.items()},
        **{f"{name}_optimizer_steps": value["optimizer_steps"] for name, value in stats.items()},
        "train_tokens_per_second": tokens / seconds,
        "round_seconds": time.perf_counter() - start,
        "peak_memory_gib": torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30 if device.type == "cuda" else None,
    }


def _finish(model, processor, splits, cfg, answers, device, folder, best):
    combined = {}
    for split in ("dev", "test"):
        results = {name: evaluate(model, processor, data[split], cfg, answers, device, f"{split} | {name}")
                   for name, data in splits.items()}
        reports = {name: result[0] for name, result in results.items()}
        combined[split] = {
            "selected_round": best["round"] if best else None,
            "mean_macro_f1": statistics.fmean(report["macro_f1"] for report in reports.values()),
            "clients": reports,
        }
        write_json(folder / f"metrics_{split}.json", combined[split])
        write_json(folder / f"scores_{split}.json", {name: result[1] for name, result in results.items()})
    write_json(folder / "metrics.json", combined)
    return folder


def _execute(cfg, folder, history):
    seed_everything(cfg["seed"])
    names = client_names(cfg)
    splits = load_clients(cfg, names)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = load_processor(cfg["model"])
    answers = answer_ids(processor)
    model = load_model(cfg["model"], device)
    if cfg["kind"] == "zero_shot":
        return _finish(model, processor, splits, cfg, answers, device, folder, None)
    train = {name: splits[name]["train"] for name in names}
    epsilon = cfg["privacy"]["label_dp"]["epsilon"]
    if epsilon is not None:
        train, info = label_dp(train, epsilon, cfg["seed"])
        write_json(folder / "privacy.json", info)
    if cfg["kind"] == "centralized":
        train = {"pooled": [record for name in names for record in train[name]]}
    model = add_lora(model, cfg["lora"], cfg["training"]["gradient_checkpointing"])
    adapters = folder / "adapters"
    adapters.mkdir(exist_ok=True)
    state = load_file(adapters / f"round_{len(history):02d}.safetensors") if history else lora_state(model)
    training = cfg["training"]
    rounds = training["rounds"]
    for step in range(len(history) + 1, rounds + 1):
        if training["patience"] and _selection(history)[1] >= training["patience"]:
            break
        start = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        states, stats = [], {}
        for name, records in train.items():
            load_lora(model, state)
            key = f"{cfg['seed']}:{name}:{step}"
            desc = f"Train | Round {step}/{rounds} | {name}"
            stats[name] = local_epoch(model, processor, records, cfg, key, answers, device, desc)
            states.append(lora_state(model))
        state = fedavg(states, [len(records) for records in train.values()])
        load_lora(model, state)
        dev = {name: evaluate(model, processor, splits[name]["dev"], cfg, answers, device,
                              f"Val | Round {step}/{rounds} | {name}")[0] for name in names}
        save_file(state, adapters / f"round_{step:02d}.safetensors")
        history.append(_history_row(step, dev, stats, start, device))
        write_json(folder / "history.json.tmp", history)
        (folder / "history.json.tmp").replace(folder / "history.json")
    best, _ = _selection(history)
    load_lora(model, load_file(adapters / f"round_{best['round']:02d}.safetensors"))
    return _finish(model, processor, splits, cfg, answers, device, folder, best)


def run(config):
    run_id = config["run_id"] or f"{config['kind']}_{datetime.now(UTC).strftime('%Y%m%dT%H%M%S%fZ')}"
    if Path(run_id).name != run_id or run_id in {".", ".."}:
        raise ValueError("run_id must be a single directory name")
    if config["kind"] not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}: {config['kind']!r}")
    config = {**config, "run_id": run_id}
    folder = Path(config["output_root"]) / run_id
    folder.mkdir(parents=True, exist_ok=False)
    with (folder / "config_used.yaml").open("w", encoding="utf-8") as stream:
        yaml.safe_dump(config, stream, sort_keys=False, allow_unicode=True)
    return _execute(config, folder, [])


def resume(folder):
    folder = Path(folder)
    path = folder / "history.json"
    history = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    return _execute(load_config(folder / "config_used.yaml"), folder, history)
