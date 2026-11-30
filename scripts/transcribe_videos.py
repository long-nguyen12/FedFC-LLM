import argparse
import json
from pathlib import Path

import av
import numpy as np
import torch
from transformers import pipeline

RATE = 16000


def samples(path):
    with av.open(str(path)) as container:
        if not container.streams.audio:
            return None
        resampler = av.AudioResampler(format="flt", layout="mono", rate=RATE)
        frames, skipped = [], 0
        for packet in container.demux(audio=0):
            try:
                decoded = packet.decode()
            except av.error.InvalidDataError:
                skipped += 1
                continue
            frames += [r for frame in decoded for r in resampler.resample(frame)]
        frames += resampler.resample(None)
    if skipped:
        print(f"{path.name}: skipped {skipped} invalid audio packets", flush=True)
    return np.concatenate([f.to_ndarray().reshape(-1) for f in frames]) if frames else None


def transcribe(asr, path, batch_size):
    audio = samples(path)
    if audio is None or not audio.size:
        return ""
    result = asr(
        {"raw": audio, "sampling_rate": RATE},
        chunk_length_s=30,
        batch_size=batch_size,
        generate_kwargs={"task": "transcribe"},
    )
    return result["text"].strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default="openai/whisper-large-v3-turbo")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    out = Path(args.out)
    done = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    cuda = torch.cuda.is_available()
    asr = pipeline(
        "automatic-speech-recognition",
        model=args.model,
        dtype=torch.float16 if cuda else torch.float32,
        device=0 if cuda else -1,
    )
    todo = [p for p in sorted(Path(args.videos).glob("*.mp4")) if p.name not in done]
    out.parent.mkdir(parents=True, exist_ok=True)
    for index, path in enumerate(todo, 1):
        done[path.name] = transcribe(asr, path, args.batch_size)
        if index % 100 == 0 or index == len(todo):
            temporary = out.with_suffix(".tmp")
            temporary.write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8")
            temporary.replace(out)
            print(f"{index}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
