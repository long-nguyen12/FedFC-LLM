import functools
import json
import math
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np 
import torch 
from peft import LoraConfig, get_peft_model 
from PIL import Image 
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration 
from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
    smart_resize,
) 
from transformers.video_utils import VideoMetadata 

SYSTEM_PROMPT = (
    "You are a Vision Language Model specialized in video fact-checking. "
    "Analyze the provided video frames and transcript to judge whether the claim is accurate and supported by the "
    "video. Base your verdict on visual and spoken evidence rather than the claim's phrasing, writing style, or "
    "absence of speech. Answer Yes or No first; when providing an explanation, write 2-3 concise sentences in "
    "English grounded only in the video and transcript, without citing external sources."
)
QUESTION = "Is the claim accurate? Answer Yes or No."
QUESTIONS = {
    "true": "Is the claim true? Answer Yes or No.",
    "veritas": "Does the claim accurately describe the video? Answer Yes or No.",
}
EMPTY_TRANSCRIPT = "(none)"
EXPLANATION_PREFIX = "\nExplanation:"
TIME_BASE = 1000.0
KEYFRAME_DIRS = {
    "train_val_video": "true_train_val",
    "test_video": "true_test",
    "videos": "veritas",
}
LORA_TARGETS = r".*\.language_model\.layers\.\d+\.(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)"


def load_processor(spec):
    return AutoProcessor.from_pretrained(spec["name"], local_files_only=True)


def load_model(spec, device):
    return Qwen2_5_VLForConditionalGeneration.from_pretrained(
        spec["name"],
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
        device_map={"": device},
    )


def add_lora(model, lora, checkpointing):
    if checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    config = LoraConfig(
        r=lora["r"],
        lora_alpha=lora["alpha"],
        lora_dropout=lora["dropout"],
        target_modules=LORA_TARGETS,
        bias="none",
        use_rslora=lora.get("rslora", False),
        use_dora=lora.get("dora", False),
    )
    model = get_peft_model(model, config)
    if lora.get("freeze_a", False):
        for name, param in model.named_parameters():
            if ".lora_A." in name:
                param.requires_grad_(False)
    return model


def answer_ids(processor):
    (no,) = processor.tokenizer.encode("No", add_special_tokens=False)
    (yes,) = processor.tokenizer.encode("Yes", add_special_tokens=False)
    return [no, yes]


def answer_logits(model, inputs, answers):
    return (
        model(**inputs, use_cache=False, logits_to_keep=1)
        .logits[:, -1, answers]
        .float()
    )


def explanation_tail(processor, text):
    end = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
    return processor.tokenizer.encode(
        f"{EXPLANATION_PREFIX} {text.strip()}", add_special_tokens=False
    ) + [end]


def _extend(inputs, ids):
    extra = torch.as_tensor(
        ids, dtype=inputs["input_ids"].dtype, device=inputs["input_ids"].device
    )[None]
    extended = dict(inputs)
    extended["input_ids"] = torch.cat([inputs["input_ids"], extra], dim=1)
    for key, fill in (("attention_mask", 1), ("mm_token_type_ids", 0)):
        if key in inputs:
            extended[key] = torch.cat(
                [inputs[key], torch.full_like(extra, fill, dtype=inputs[key].dtype)],
                dim=1,
            )
    return extended


def explanation_loss(model, inputs, answers, label, tail, weight):
    ids = [answers[label], *tail]
    logits = (
        model(**_extend(inputs, ids), use_cache=False, logits_to_keep=len(ids) + 1)
        .logits[0, :-1]
        .float()
    )
    answer = torch.nn.functional.cross_entropy(
        logits[:1, answers], torch.tensor([label], device=logits.device)
    )
    explanation = torch.nn.functional.cross_entropy(
        logits[1:], torch.tensor(ids[1:], device=logits.device)
    )
    return answer + weight * explanation, answer, explanation


@torch.inference_mode()
def generate_text(model, processor, inputs, max_tokens, prefix=()):
    tokenizer = processor.tokenizer
    ends = [
        tokenizer.convert_tokens_to_ids(token)
        for token in ("<|im_end|>", "<|endoftext|>")
    ]
    extended = _extend(inputs, list(prefix)) if prefix else inputs
    output = model.generate(
        **extended,
        max_new_tokens=max_tokens,
        do_sample=False,
        repetition_penalty=1.0,
        temperature=None,
        top_p=None,
        top_k=None,
        eos_token_id=ends,
        pad_token_id=ends[0],
    )
    return tokenizer.decode(
        output[0, extended["input_ids"].shape[1] :], skip_special_tokens=True
    ).strip()


def explain(model, processor, inputs, answer, max_tokens):
    prefix = [
        answer,
        *processor.tokenizer.encode(EXPLANATION_PREFIX, add_special_tokens=False),
    ]
    return generate_text(model, processor, inputs, max_tokens, prefix)


@torch.inference_mode()
def judge(model, processor, answers, device, claim, text):
    inputs = processor(
        text=[chat(processor, 0, f"Claim: {claim}\nExplanation: {text}\n{QUESTION}")],
        return_tensors="pt",
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}
    logit_no, logit_yes = answer_logits(model, inputs, answers)[0].tolist()
    return int(logit_yes > logit_no)


@functools.lru_cache(maxsize=8)
def _scenes_index(root):
    return json.loads((Path(root) / "scenes.json").read_text(encoding="utf-8"))


def _keyframe_plan(path, video):
    path = Path(path)
    key = KEYFRAME_DIRS.get(path.parent.name)
    if key is None or key not in video["keyframes"]:
        raise ValueError(f"No keyframe directory configured for {path}")
    root = Path(video["keyframes"][key])
    scenes = _scenes_index(str(root)).get(path.name)
    if scenes is None:
        raise KeyError(
            f"Missing keyframes entry for {path.name} in {root / 'scenes.json'}"
        )
    valid = [
        (0.5 * (float(scene["start"]) + float(scene["end"])), root / image)
        for scene in scenes
        for image in scene.get("images") or ()
        if (root / image).is_file()
    ]
    if not valid:
        raise FileNotFoundError(
            f"No extracted keyframe images found for {path.name} in {root}"
        )
    cap = max(2, math.floor(video["max_frames"] / 2) * 2)
    if len(valid) > cap:
        picked = [valid[int(index * len(valid) / cap)] for index in range(cap)]
    else:
        picked = list(valid)
        if len(picked) % 2:
            picked.append(picked[-1])
    duration = max((float(scene["end"]) for scene in scenes), default=0.0)
    if duration <= 0.0:
        duration = max(picked[-1][0], len(picked) / 2.0)
    return picked, duration


def read_video(path, video):
    picked, duration = _keyframe_plan(path, video)
    frames = []
    for _, image_path in picked:
        with Image.open(image_path) as image:
            frames.append(np.asarray(image.convert("RGB")))
    array = np.stack(frames)
    total = max(round(duration * TIME_BASE), 1)
    indices = [min(round(timestamp * TIME_BASE), total - 1) for timestamp, _ in picked]
    metadata = VideoMetadata(
        total_num_frames=total,
        fps=TIME_BASE,
        height=array.shape[1],
        width=array.shape[2],
        duration=duration,
        frames_indices=indices,
    )
    return array, metadata


def chat(processor, videos, text, system=None):
    messages = []
    if system:
        messages.append(
            {"role": "system", "content": [{"type": "text", "text": system}]}
        )
    content = [{"type": "video"} for _ in range(videos)]
    content.append({"type": "text", "text": text})
    messages.append({"role": "user", "content": content})
    return processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False
    )


def format_evidence(processor, items, max_items, max_tokens):
    lines = []
    for index, item in enumerate((items or [])[:max_items], 1):
        meta = " | ".join(
            part
            for part in (
                (item.get("domain") or "").strip(),
                (item.get("date") or "").strip(),
            )
            if part
        )
        prefix = f"[{meta}] " if meta else ""
        title = (item.get("title") or "").strip()
        snippet = (item.get("snippet") or "").strip()
        body = f"{title} — {snippet}" if title and snippet else title or snippet
        if body:
            lines.append(f"{index}. {prefix}{body}")
    if not lines:
        return EMPTY_TRANSCRIPT
    text = "\n".join(lines)
    if max_tokens:
        ids = processor.tokenizer.encode(text, add_special_tokens=False)
        if len(ids) > max_tokens:
            text = processor.tokenizer.decode(
                ids[:max_tokens], skip_special_tokens=True
            ).strip()
    return text or EMPTY_TRANSCRIPT


def prompt(processor, record, question=QUESTION, evidence=None):
    parts = [f"Transcript: {record.transcript or EMPTY_TRANSCRIPT}"]
    if evidence is not None:
        parts.append(f"Web Evidence:\n{evidence or EMPTY_TRANSCRIPT}")
    parts.append(f"Claim: {record.claim}")
    parts.append(question)
    return chat(processor, len(record.videos), "\n".join(parts), SYSTEM_PROMPT)


def client_prompt(processor, record, evidence=None):
    return prompt(
        processor, record, QUESTIONS[record.record_id.split(":")[0]], evidence
    )


def encode(processor, text, frames, metadata, video):
    if not frames:
        return processor(text=[text], return_tensors="pt")
    return processor(
        text=[text],
        videos=list(frames),
        video_metadata=list(metadata),
        do_sample_frames=False,
        size={
            "shortest_edge": video["min_pixels"],
            "longest_edge": video["max_pixels"],
        },
        return_tensors="pt",
    )


def claim_tokens(processor, record, video, text=prompt):
    count = len(
        processor.tokenizer.encode(text(processor, record), add_special_tokens=False)
    )
    for path in record.videos:
        picked, _ = _keyframe_plan(path, video)
        with Image.open(picked[0][1]) as image:
            width, height = image.size
        height, width = smart_resize(
            height,
            width,
            factor=28,
            min_pixels=video["min_pixels"],
            max_pixels=video["max_pixels"],
        )
        count += len(picked) // 2 * (height // 28) * (width // 28) - 1
    return count


class ClaimInputs(torch.utils.data.Dataset):
    def __init__(self, processor, records, video, text=prompt):
        self.processor, self.records, self.video, self.text = (
            processor,
            records,
            video,
            text,
        )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        pairs = [read_video(path, self.video) for path in record.videos]
        inputs = encode(
            self.processor,
            self.text(self.processor, record),
            [frames for frames, _ in pairs],
            [metadata for _, metadata in pairs],
            self.video,
        )
        return dict(inputs), record.label


def claim_loader(processor, records, video, workers, text=prompt):
    return torch.utils.data.DataLoader(
        ClaimInputs(processor, records, video, text),
        batch_size=None,
        num_workers=workers,
    )
