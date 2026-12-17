"""Cache all SAM 3 image proposals on three frames for object recovery."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def keyframes(count):
    if count < 1:
        raise ValueError("Empty RGB sequence")
    return sorted({0, count // 3, 2 * count // 3})


def frame_info(work_dir):
    folder = Path(work_dir) / "all_frames"
    files = sorted(folder.glob("[0-9][0-9][0-9][0-9][0-9][0-9].png"))
    if any(int(p.stem) != i for i, p in enumerate(files)):
        raise ValueError("RGB frames must start at 000000.png with no gaps")
    chosen = {f: files[f] for f in keyframes(len(files))}
    with Image.open(files[0]) as image:
        size = [image.height, image.width]
    return chosen, dict(frames=len(files), rgb_shape=size, indices=list(chosen),
                        sha256=[hashlib.sha256(p.read_bytes()).hexdigest() for p in chosen.values()])


def save_candidates(output, info, shape, prompts, predictions):
    """predictions[(name, frame)] contains (confidence, binary mask) pairs."""
    payload = {}
    for i, name in enumerate(prompts):
        for f in info["indices"]:
            pairs = predictions[name, f]
            scores = np.array([p for p, _ in pairs], dtype=np.float32)
            masks = (np.stack([m for _, m in pairs]) if pairs
                     else np.empty((0, *shape), dtype=bool))
            if masks.shape != (len(scores), *shape) or masks.dtype != bool:
                raise ValueError("Expected binary masks on the tracking grid")
            payload[f"p{i}_{f}"] = scores
            payload[f"m{i}_{f}"] = np.packbits(masks, axis=-1)
    meta = dict(info, depth_shape=list(shape), objects=list(prompts), prompts=prompts)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        np.savez_compressed(stream, metadata=json.dumps(meta), **payload)


def load_candidates(path, name, info, shape):
    result = {}
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data["metadata"].item())
        if any(meta[k] != v for k, v in info.items()) or tuple(meta["depth_shape"]) != shape:
            raise ValueError("Candidate RGB frames or tracking grid do not match")
        if name not in meta["objects"]:
            raise ValueError(f"Missing SAM 3 prompt for {name}")
        i = meta["objects"].index(name)
        for f in info["indices"]:
            scores, bits = data[f"p{i}_{f}"], data[f"m{i}_{f}"]
            if (scores.ndim != 1 or not np.isfinite(scores).all()
                    or not ((scores > 0) & (scores <= 1)).all()
                    or bits.shape != (scores.size, shape[0], (shape[1] + 7) // 8)):
                raise ValueError(f"Malformed SAM 3 candidates at frame {f}")
            masks = np.unpackbits(bits, count=shape[1], axis=-1).astype(bool)
            result[f] = list(zip(scores.tolist(), masks))
    return result


def predict(processor, frames, prompts, shape):
    height, width = shape
    predictions = {}
    for f, file in frames.items():
        with Image.open(file) as image:
            state = processor.set_image(image.convert("RGB"))
        for name, prompt in prompts.items():
            processor.reset_all_prompts(state)
            result = processor.set_text_prompt(prompt=prompt, state=state)
            pairs = []
            for score, mask in zip(result["scores"].float().tolist(), result["masks"][:, 0]):
                mm = cv2.resize(mask.byte().cpu().numpy(), (width, height),
                                interpolation=cv2.INTER_NEAREST).astype(bool)
                if mm.sum() >= 20:
                    pairs.append((score, mm))
            predictions[name, f] = pairs
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work_dir", required=True)
    parser.add_argument("--obj", action="append", default=[])
    parser.add_argument("--prompt", action="append", default=[])
    parser.add_argument("--taco_id", help="Use the recorded SAM 3 text prompts for one TACO video")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max_side", type=int, default=960)
    args = parser.parse_args()
    if args.taco_id:
        manifest = Path(__file__).with_name("taco166_prompts.json")
        prompts = json.loads(manifest.read_text()).get(args.taco_id)
        if not prompts or args.obj or args.prompt:
            parser.error("Choose an ID in taco166_prompts.json without --obj or --prompt")
    else:
        if not args.obj or len(args.obj) != len(args.prompt) or len(set(args.obj)) != len(args.obj):
            parser.error("Supply exactly one --prompt for each distinct --obj, in order")
        prompts = dict(zip(args.obj, args.prompt))
    if args.output.exists() or args.max_side < 1:
        parser.error("Use a new output path and a positive --max_side")

    import torch
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    frames, info = frame_info(args.work_dir)
    scale = min(1.0, args.max_side / max(info["rgb_shape"]))
    shape = tuple(max(1, round(s * scale)) for s in info["rgb_shape"])
    torch.manual_seed(42)
    net = build_sam3_image_model(device="cuda", checkpoint_path=args.checkpoint, load_from_HF=False)
    proc = Sam3Processor(net, device="cuda", confidence_threshold=0.10)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16,
                                                enabled=torch.cuda.is_bf16_supported()):
        predictions = predict(proc, frames, prompts, shape)
    save_candidates(args.output, info, shape, prompts, predictions)


if __name__ == "__main__":
    main()

