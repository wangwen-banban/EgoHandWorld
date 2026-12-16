"""Generate and calibrate an optional MoGe-2 depth input for object tracking."""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


def encode_depth(z_m):
    """Encode valid camera-axis Z in millimetres. Zero denotes missing depth."""
    ok = np.isfinite(z_m) & (z_m > 0.1) & (z_m < 5.0)
    return np.rint(np.where(ok, z_m, 0) * 1000).astype(np.uint16)


def read_frame(folder, frame, shape):
    path = Path(folder) / f"{frame:06d}.png"
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None or image.shape != shape or image.dtype != np.uint16:
        raise ValueError(f"Expected {shape} uint16 millimetre depth at {path}")
    return image


def calibrate(folder, hand, masks, K, count, rgb_shape, depth_shape, raycast):
    """Return per-frame camera Z maps at the tracking resolution in metres."""
    folder = Path(folder)
    meta = json.loads((folder / "depth.json").read_text())
    if meta["frames"] != count or tuple(meta["rgb_shape"]) != rgb_shape:
        raise ValueError("MoGe-2 and RGB frame counts or sizes differ")
    if tuple(meta["depth_shape"]) != depth_shape or not np.allclose(meta["K"], K, rtol=1e-5):
        raise ValueError("Use the original ViPE intrinsics and tracking resolution")
    vertices, faces = hand["right_vertices"], hand["right_faces"]
    valid = hand["right_valid"]
    if len(vertices) != count or valid.shape != (count,):
        raise ValueError("Hand and video lengths differ")
    rng = np.random.default_rng(42)
    scales = np.full(count, np.nan, np.float32)
    images = []
    for t in range(count):
        mm = read_frame(folder, t, depth_shape)
        images.append(mm)
        path = Path(masks) / f"frame_{t:06d}_masks" / "right_hand_0.png"
        if not valid[t] or not path.is_file():
            continue
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != rgb_shape:
            raise ValueError(f"Right hand mask must match the original RGB at {path}")
        mask = mask > 128
        if mask.sum() < 20:
            continue
        hits, u, v = raycast(vertices[t], faces, mask, *map(float, (K[0,0], K[1,1], K[0,2], K[1,2])),
                             max_rays=300, rng=rng)
        if len(hits) < 10:
            continue
        x = u * depth_shape[1] // rgb_shape[1]
        y = v * depth_shape[0] // rgb_shape[0]
        z = mm[y, x].astype(float) * 0.001
        ok = z > 0.05
        if ok.sum() >= 10:
            scales[t] = hits[ok, 2].mean() / z[ok].mean()
    good = np.isfinite(scales)
    # Without valid anchors the model's own metric scale is the only fallback.
    fallback = np.median(scales[good]) if good.any() else 1.0
    scales = np.clip(np.where(good, scales, fallback), 0.25, 2.5)
    scales = cv2.GaussianBlur(scales[:, None], (1, 11), 0).ravel()
    for t, mm in enumerate(images):
        z = mm * scales[t]
        images[t] = np.rint(np.where((z > 100) & (z < 5000), z, 0)).astype(np.float32) / 1000
    return images, int(good.sum())


def predict(video, intrinsics, checkpoint, output, max_side=960):
    """Use the MoGe-2 implementation distributed with ViPE in its own environment."""
    import torch
    from vipe.priors.depth.moge2 import MoGeModel
    K = np.loadtxt(intrinsics).astype(np.float64)
    if K.shape != (3, 3) or not np.isfinite(K).all() or K[0,0] <= 0:
        raise ValueError("Expected a 3x3 pinhole K matrix in pixels")
    if max_side < 1:
        raise ValueError("max_side must be positive")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Use an empty depth output directory to avoid mixing runs")
    net = MoGeModel.from_pretrained(Path(checkpoint)).cuda().eval()
    cap = cv2.VideoCapture(str(video))
    count = 0
    expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    try:
        with torch.inference_mode():
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                h, w = bgr.shape[:2]
                scale = min(1.0, max_side / max(h, w))
                height, width = round(h * scale), round(w * scale)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                image = torch.from_numpy(rgb).cuda().permute(2, 0, 1).float() / 255.0
                fov = math.degrees(2 * math.atan(w / (2 * K[0,0])))
                pred = net.infer(image, fov_x=fov, num_tokens=1800, use_fp16=True,
                                 apply_mask=False, force_projection=False)
                z = torch.where(pred["mask"], pred["depth"], 0).cpu().numpy()
                mm = encode_depth(cv2.resize(z, (width, height), interpolation=cv2.INTER_NEAREST))
                if not cv2.imwrite(str(output / f"{count:06d}.png"), mm):
                    raise OSError(f"Failed to write depth for frame {count}")
                count += 1
    finally:
        cap.release()
    if not count or (expected > 0 and count != expected):
        raise ValueError(f"Decoded {count} frames of {expected} in {video}")
    meta = {"frames": count, "rgb_shape": [h, w], "depth_shape": [height, width], "K": K.tolist()}
    (output / "depth.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True)
    parser.add_argument("--intrinsics_txt", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max_side", type=int, default=960)
    predict(**vars(parser.parse_args()))

