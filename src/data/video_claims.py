import json
import random
from dataclasses import dataclass
from pathlib import Path

REFUTE, SUPPORT = 0, 1
TRUE_SUPPORT = {"True", "Mostly True", "Correct Attribution"}
TRUE_REFUTE = {"False", "Mostly False", "Mixture", "Miscaptioned", "Fake"}
VERITAS_DEV, VERITAS_TEST = "2025Q4", "2026Q1"


@dataclass(frozen=True)
class VideoClaim:
    record_id: str
    claim: str
    label: int
    transcript: str
    videos: tuple = ()
    frames: tuple = ()
    group: str = ""


def _frame_order(path):
    return (int(path.stem), path.name) if path.stem.isdigit() else (float("inf"), path.name)


def _true_claim(root, split, path):
    entry = json.loads(path.read_text(encoding="utf-8"))
    rating = entry["rating"]
    if rating not in TRUE_SUPPORT | TRUE_REFUTE:
        raise ValueError(f"TRUE {path.stem}: unknown rating {rating!r}")
    info = entry.get("video_information") or {}
    frame_dir = root / f"{split}_output" / path.stem
    video = root / f"{split}_video" / f"{path.stem}.mp4"
    return VideoClaim(
        f"true:{path.stem}",
        entry["claim"],
        SUPPORT if rating in TRUE_SUPPORT else REFUTE,
        info.get("video_transcript") or "",
        (video,) if video.exists() else (),
        tuple(sorted(frame_dir.glob("*.jpeg"), key=_frame_order)) if frame_dir.is_dir() else (),
        info.get("platform") or "",
    )


def load_true(root, dev_fraction=0.1, seed=42):
    root = Path(root)
    split = {
        name: [_true_claim(root, name, p) for p in sorted((root / name).glob("*.json"))]
        for name in ("train_val", "test")
    }
    groups = {}
    for record in split["train_val"]:
        groups.setdefault(" ".join(record.claim.lower().split()), []).append(record)
    rng = random.Random(f"true_dev:{seed}")
    dev = set()
    for label in (REFUTE, SUPPORT):
        keys = sorted(k for k, g in groups.items() if g[0].label == label)
        rng.shuffle(keys)
        target, taken = round(sum(len(groups[k]) for k in keys) * dev_fraction), 0
        for key in keys:
            if taken >= target:
                break
            dev.update(r.record_id for r in groups[key])
            taken += len(groups[key])
    return {
        "train": [r for r in split["train_val"] if r.record_id not in dev],
        "dev": [r for r in split["train_val"] if r.record_id in dev],
        "test": split["test"],
    }


def quarter(entry):
    date = entry.get("review_date") or entry.get("date")
    return f"{date[:4]}Q{(int(date[5:7]) - 1) // 3 + 1}"


def load_veritas(root, transcripts):
    root = Path(root)
    splits = {"train": [], "dev": [], "test": []}
    for entry in json.loads((root / "claims.json").read_text(encoding="utf-8")):
        videos = [m["file_name"] for m in entry.get("media") or [] if m["type"] == "video"]
        score = ((entry.get("verdict") or {}).get("integrity") or {}).get("score")
        if not videos or score is None or abs(score) <= 1 / 3:
            continue
        period = quarter(entry)
        name = "test" if period == VERITAS_TEST else "dev" if period == VERITAS_DEV else "train"
        if period > VERITAS_TEST:
            raise ValueError(f"Veritas {entry['claim_id']}: labeled claim after the test quarter ({period})")
        splits[name].append(
            VideoClaim(
                f"veritas:{entry['claim_id']}",
                entry["text"],
                SUPPORT if score > 0 else REFUTE,
                "\n".join(t for t in (transcripts[v] for v in videos) if t),
                tuple(root / "videos" / v for v in videos),
                (),
                period,
            )
        )
    return splits
