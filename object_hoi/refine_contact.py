"""Refine a recovered Route 4 track with fixed-hand contact constraints."""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

if __package__:
    from . import recover_object as recovery
    from .contact_solver import hand_clouds, refine_poses
    from .contact_visual import observations, retry_candidates, visual_anchor
else:
    import recover_object as recovery
    from contact_solver import hand_clouds, refine_poses
    from contact_visual import observations, retry_candidates, visual_anchor


def refine(mesh, pose, hands, faces, K, masks, depths, recovered, mask_dir, obj, retry):
    """Run the same update on fresh or cached, calibrated camera Z (in metres)."""
    rot, t, scale = pose
    if len(t) < 3:
        raise ValueError("At least three frames are required for temporal refinement")
    extra = np.zeros(3)
    if retry:
        extra = retry_candidates(mesh, pose, hands, K, masks, depths, recovered)
    if extra.any():
        # The old masks belong to the discarded instance.
        pose = rot, t + extra, scale
        anchor, new_scale = t + extra, scale
    else:
        obs = observations(mesh, pose, hands, K, masks, depths, recovered, mask_dir, obj)
        anchor, new_scale = visual_anchor(mesh, pose, obs, any(recovered["translation_m"]))
    clouds = hand_clouds(hands, faces)
    orientations, translations = refine_poses(mesh, clouds, pose, anchor, new_scale)
    return orientations, translations, new_scale, extra


def run(args):
    work, obj = args.work_dir, args.obj
    if not obj or obj in (".", "..") or Path(obj).name != obj:
        raise ValueError("Expected one object name")
    _, info = recovery.frame_info(work)
    layout = json.loads(args.in_json.read_text())
    meta = layout["translation_scale_optimization"]
    if "contact_refinement" in meta or "instance_recovery" not in meta:
        raise ValueError("Use the original output of recover_object.py exactly once")
    previous = meta.pop("instance_recovery")
    fingerprint = recovery.hand_digest(args.hand_npz)
    pose = recovery.load_track(layout, fingerprint, info["frames"])
    meta["instance_recovery"] = previous
    if info["frames"] < 3:
        raise ValueError("Expected at least three frames")
    K = np.loadtxt(args.intrinsics_txt)
    depth_meta = json.loads((args.moge2_dir / "depth.json").read_text())
    shape = tuple(depth_meta["depth_shape"])
    if (len(shape) != 2 or min(shape) <= 0 or K.shape != (3, 3) or not np.isfinite(K).all()
            or min(K[0, 0], K[1, 1]) <= 0 or not np.allclose(K, depth_meta["K"], rtol=1e-5)
            or depth_meta["frames"] != info["frames"] or depth_meta["rgb_shape"] != info["rgb_shape"]):
        raise ValueError("ViPE intrinsics, video and depth metadata must agree")
    masks = recovery.load_candidates(args.candidates, obj, info, shape)
    frames = sorted(set(info["indices"]) | set(np.rint(np.linspace(0, info["frames"] - 1, 13)).astype(int)))
    with np.load(args.hand_npz, allow_pickle=False) as archive:
        hands = recovery.load_hands(archive, info["frames"])
        faces = {s: archive[s + "_faces"] for s in hands}
        depths = recovery.calibrated_depth(work, args.moge2_dir, archive, dict(info, indices=frames), K, shape)
    K[0] *= shape[1] / info["rgb_shape"][1]
    K[1] *= shape[0] / info["rgb_shape"][0]
    mesh = trimesh.load(work / "ref_obj_masks_000000" / obj / (obj + ".obj"),
                        force="mesh", process=False)
    if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
        raise ValueError("Expected a finite triangle mesh")
    rot, t, scale, shift = refine(mesh, pose, hands, faces, K, masks, depths, previous,
                                  work / "video_segmentation" / "masks", obj, args.retry_candidates)
    if recovery.hand_digest(args.hand_npz) != fingerprint:
        raise ValueError("Hand archive changed while processing")
    meta["mesh_scale"] = scale
    if "s_mult" in meta:
        meta["s_mult"] *= scale / pose[2]
    meta["contact_refinement"] = {
        "variant": "F" if args.retry_candidates else "C2",
        "retry_translation_m": shift.tolist(),
        "source_sha256": recovery.hand_digest(args.in_json),
        "previous_scale": pose[2],
    }
    quats = Rotation.from_matrix(rot).as_quat()[:, [3, 0, 1, 2]]
    for i, entry in enumerate(layout["objects"]):
        frame = entry["local_to_scene"]
        frame["quat_wxyz_camera_frame"] = quats[i].tolist()
        frame["translation_camera_frame"] = t[i].tolist()
        frame["scale"] = [scale] * 3
    return layout


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work_dir", "in_json", "out_json", "hand_npz", "intrinsics_txt",
                 "candidates", "moge2_dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--obj", required=True)
    parser.add_argument("--retry_candidates", action="store_true",
                        help="Enable the additional depth-supported candidate retry (variant F)")
    args = parser.parse_args(argv)
    if args.out_json.exists() or args.out_json.is_symlink():
        parser.error("Choose a fresh --out_json to preserve all inputs")
    result = run(args)
    data = json.dumps(result, allow_nan=False, indent=2)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with args.out_json.open("x") as stream:
        stream.write(data + "\n")
    print(args.obj, result["translation_scale_optimization"]["contact_refinement"])


if __name__ == "__main__":
    main()

