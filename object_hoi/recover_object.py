"""Recover distant Route 4 objects from three SAM 3 frames and hand-calibrated depth."""
import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

if __package__:
    from .depth_raster import render_depth
    from .fixed_hands import hand_digest
    from .moge2_depth import calibrate
    from .sam3_candidates import frame_info, load_candidates
else:
    from depth_raster import render_depth
    from fixed_hands import hand_digest
    from moge2_depth import calibrate
    from sam3_candidates import frame_info, load_candidates


def load_track(layout, fingerprint, count):
    meta = layout["translation_scale_optimization"]
    if meta.get("method") != "route4_object_only" or "instance_recovery" in meta:
        raise ValueError("Expected a fresh object-only Route 4 layout")
    if meta.get("fixed_hand_sha256") != fingerprint:
        raise ValueError("Use the same EgoHandWorld hand NPZ as Route 4")
    if [o["frame_idx"] for o in layout["objects"]] != list(range(count)):
        raise ValueError("Layout and RGB frames differ")
    poses = [o["local_to_scene"] for o in layout["objects"]]
    quat = np.asarray([p["quat_wxyz_camera_frame"] for p in poses], dtype=float)
    rotation = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_matrix()
    position = np.asarray([p["translation_camera_frame"] for p in poses], dtype=float)
    scale = float(meta["mesh_scale"])
    if (position.shape != (count, 3) or not np.isfinite(position).all()
            or not np.isfinite(rotation).all() or not np.isfinite(scale) or scale <= 0):
        raise ValueError("Invalid Route 4 poses or mesh scale")
    return rotation, position, scale


def load_hands(archive, count):
    hands = {}
    for side in ("right", "left"):
        valid = archive[side + "_valid"].astype(bool)
        verts = archive[side + "_vertices"]
        if (valid.shape != (count,) or verts.ndim != 3 or verts.shape[0] != count
                or verts.shape[2] != 3 or not verts.shape[1] or not np.isfinite(verts[valid]).all()):
            raise ValueError(f"Invalid {side} hand archive or frame count")
        hands[side] = valid, verts
    return hands


def limit_shift(delta):
    return delta * min(1.0, 0.75 / max(1e-8, np.linalg.norm(delta)))


def check_distance(points, rotations, positions, hands):
    """Select the hand with the smaller lower-quartile surface gap, independent of object role."""
    best, probe = None, None
    for valid, verts in hands.values():
        frames = np.flatnonzero(valid)
        if len(frames) < max(20, 0.4 * len(valid)):
            continue
        sample = np.linspace(0, len(frames) - 1, min(32, len(frames)))
        distances, vectors = [], []
        for f in frames[np.rint(sample).astype(int)]:
            h = verts[f, ::4]
            surface = points @ rotations[f].T + positions[f]
            dist, index = cKDTree(h).query(surface)
            j = dist.argmin()
            distances.append(dist[j])
            vectors.append(h[index[j]] - surface[j])
        distances = np.asarray(distances)
        gap = float(np.quantile(distances, 0.25))
        if best is None or gap < best:
            best = gap
            # This hand-only displacement is a feasibility check, never the correction.
            near = distances <= np.median(distances)
            weights = np.clip(1 - 0.04 / np.maximum(1e-6, distances[near, None]), 0, 1)
            probe = limit_shift(np.median(np.asarray(vectors)[near] * weights, axis=0))

    if best is None:
        return None, "insufficient_valid_hands"
    if best <= 0.10:
        return best, "within_range"
    if not probe.any() or np.min(rotations[:, 2] @ points.T + positions[:, 2, None] + probe[2]) < 0.05:
        return best, "unsafe_probe"
    return best, None


def visible_hands(hands, K, shape, frame):
    height, width = shape
    for valid, vertices in hands.values():
        if not valid[frame]:
            continue
        v = vertices[frame]
        v = v[v[:, 2] > 0.05]
        if len(v) < 200:
            continue
        xy = v @ K.T
        u, w = np.rint(xy[:, :2] / xy[:, 2:]).astype(int).T
        inside = (u >= 0) & (u < width) & (w >= 0) & (w < height)
        if inside.sum() >= 30:
            # Projected width of an 80 mm palm, in tracking pixels.
            palm = np.clip(0.08 * K[0, 0] / np.median(v[:, 2]), 28, 200)
            yield v, (w[inside], u[inside]), palm


def choose_mask(candidates, hands):
    def score(pair):
        confidence, mask = pair
        dt = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3)
        gap = min(np.quantile(dt[indices], 0.02) / width for _, indices, width in hands)
        return np.log(confidence) - min(8.0, 4.0 * gap)

    return max(candidates, key=score)[1]


def unproject(z, mask, K):
    y, x = np.nonzero(mask & np.isfinite(z) & (z > 0.05) & (z < 5))
    d = z[y, x]
    return np.column_stack(((x - K[0, 2]) / K[0, 0] * d,
                            (y - K[1, 2]) / K[1, 1] * d, d))


def estimate_shift(vertices, faces, rotations, positions, hands, K, candidates, depths):
    """Align visible surface medians at supported frames, then apply one shift to the clip."""
    offsets = []
    accepted = []
    for f, pairs in candidates.items():
        if not pairs:
            continue
        depth = depths[f]
        active = list(visible_hands(hands, K, depth.shape, f))
        if not active:
            continue
        mask = choose_mask(pairs, active)
        observed = unproject(depth, mask, K)
        if len(observed) < 20:
            continue
        tree = cKDTree(np.concatenate([h[0] for h in active]))
        distances = tree.query(observed[::max(1, len(observed) // 2000)])[0]
        if np.quantile(distances, 0.02) > 0.12:
            continue
        camera = vertices @ rotations[f].T + positions[f]
        z = render_depth(camera, faces, K, depth.shape)
        rendered = unproject(z, np.isfinite(z), K)
        if len(rendered) < 20:
            continue
        offsets.append(np.median(observed, axis=0) - np.median(rendered, axis=0))
        accepted.append(f)

    if not offsets:
        return np.zeros(3), accepted, "no_supported_frame"
    shift = limit_shift(np.median(offsets, axis=0))
    if (positions[:, 2] + shift[2]).min() - np.linalg.norm(vertices, axis=1).max() < 0.05:
        return np.zeros(3), accepted, "near_plane"
    return shift, accepted, "corrected" if shift.any() else "already_aligned"


def calibrated_depth(work, folder, archive, info, K, shape):
    # Import the DAID ray caster only for flagged tracks, in the FoundationPose environment.
    if os.environ.get("DAID_SCRIPTS"):
        sys.path.insert(0, os.environ["DAID_SCRIPTS"])
    from optimize_translation_scale import raycast_first_hits

    maps, _ = calibrate(folder, archive, work / "video_segmentation" / "masks",
                        K.astype(np.float32), info["frames"], tuple(info["rgb_shape"]),
                        shape, raycast_first_hits)
    # Match the uint16 millimetre cache used by the tracker experiment.
    return {f: np.rint(maps[f] * 1000).astype(np.float64) * 0.001 for f in info["indices"]}


def recover(work, obj, source, hand_npz, intrinsics, candidates, depth_dir):
    if not obj or obj in (".", "..") or Path(obj).name != obj:
        raise ValueError("Expected one object name")
    _, info = frame_info(work)
    fingerprint = hand_digest(hand_npz)
    layout = json.loads(source.read_text())
    rotations, positions, scale = load_track(layout, fingerprint, info["frames"])
    K = np.loadtxt(intrinsics)
    meta = json.loads((depth_dir / "depth.json").read_text())
    shape = tuple(meta["depth_shape"])
    if (K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0
            or not np.allclose(K, meta["K"], rtol=1e-5) or meta["frames"] != info["frames"]
            or meta["rgb_shape"] != info["rgb_shape"] or len(shape) != 2 or min(shape) < 1):
        raise ValueError("ViPE intrinsics, RGB frames and depth metadata must agree")
    masks = load_candidates(candidates, obj, info, shape)
    mesh = trimesh.load(work / "ref_obj_masks_000000" / obj / (obj + ".obj"),
                        force="mesh", process=False)
    if not np.isfinite(mesh.vertices).all() or not len(mesh.faces):
        raise ValueError("Invalid object mesh")
    surface = trimesh.sample.sample_surface(mesh, 1024, seed=701)[0] * scale

    delta, anchors = np.zeros(3), []
    with np.load(hand_npz, allow_pickle=False) as archive:
        hands = load_hands(archive, len(positions))
        gap, reason = check_distance(surface, rotations, positions, hands)
        if reason is None:
            if not any(masks.values()):
                reason = "no_candidate"
            else:
                depth = calibrated_depth(work, depth_dir, archive, info, K, shape)
                camera = K.copy()
                camera[0] *= shape[1] / info["rgb_shape"][1]
                camera[1] *= shape[0] / info["rgb_shape"][0]
                delta, anchors, reason = estimate_shift(
                    np.asarray(mesh.vertices) * scale, mesh.faces, rotations, positions,
                    hands, camera, masks, depth)

    if delta.any():
        for entry, translation in zip(layout["objects"], positions + delta):
            entry["local_to_scene"]["translation_camera_frame"] = translation.tolist()
    layout["translation_scale_optimization"]["instance_recovery"] = {
        "status": reason, "gap_q25_m": gap, "keyframes": anchors,
        "translation_m": delta.tolist(), "source_sha256": hand_digest(source),
    }
    return layout


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work_dir", "in_json", "out_json", "hand_npz", "intrinsics_txt",
                 "candidates", "moge2_dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--obj", required=True)
    args = parser.parse_args(argv)
    if args.out_json.exists() or args.out_json.is_symlink():
        parser.error("Choose a new --out_json to preserve all inputs and previous results")
    layout = recover(args.work_dir, args.obj, args.in_json, args.hand_npz,
                     args.intrinsics_txt, args.candidates, args.moge2_dir)
    output = json.dumps(layout, allow_nan=False, indent=2)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with args.out_json.open("x") as fh:
        fh.write(output + "\n")
    print(args.obj, layout["translation_scale_optimization"]["instance_recovery"])


if __name__ == "__main__":
    main()

