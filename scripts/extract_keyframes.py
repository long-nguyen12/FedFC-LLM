import argparse
import json
from pathlib import Path

from scenedetect import AdaptiveDetector, detect, open_video, save_images
from tqdm import tqdm


def _extract(path, out, backend):
    scenes = detect(str(path), AdaptiveDetector(), start_in_scene=True, backend=backend)
    names = save_images(scenes, open_video(str(path), backend=backend), num_images=1,
                        image_name_template="$SCENE_NUMBER", output_dir=str(out / path.stem))
    return [
        {"start": round(start.seconds, 3), "end": round(end.seconds, 3),
         "images": [f"{path.stem}/{name}" for name in names[index]]}
        for index, (start, end) in enumerate(scenes)
    ]


def keyframes(path, out):
    try:
        return _extract(path, out, "opencv")
    except Exception as error:
        tqdm.write(f"opencv failed on {path.name} ({type(error).__name__}), retrying with pyav")
        return _extract(path, out, "pyav")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    index = out / "scenes.json"
    done = json.loads(index.read_text(encoding="utf-8")) if index.exists() else {}
    todo = [p for p in sorted(Path(args.videos).glob("*.mp4")) if p.name not in done]
    out.mkdir(parents=True, exist_ok=True)
    for count, path in enumerate(tqdm(todo, desc=f"keyframes | {out.name}"), 1):
        done[path.name] = keyframes(path, out)
        if count % 100 == 0 or count == len(todo):
            temporary = index.with_suffix(".tmp")
            temporary.write_text(json.dumps(done), encoding="utf-8")
            temporary.replace(index)


if __name__ == "__main__":
    main()
