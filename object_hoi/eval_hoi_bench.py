"""EgoHOI-Bench Evaluator: M1 (Scale & Flicker) + M2 (6DoF & Jitter) + M3 (Hand-Centric Contact Physics)."""
import argparse
import hashlib
import json
import os
import sys
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fixed_hands import check_hand_input, hand_digest
from eval_taco_obj import TACO_BASE, load_taco_gt_hands, chamfer_and_fscore, icp_align

SEQS = [
    ("brush_bowl", "brush_bowl_20231005_188", "(brush, brush, bowl)/20231005_188", [("brush", "tool_178"), ("bowl", "target_023")]),
    ("cut_knife_plate", "cut_knife_plate_20231020_219", "(cut, knife, plate)/20231020_219", [("knife", "tool_063"), ("plate", "target_135")]),
    ("dust_roller_pan", "dust_roller_pan_20230927_032", "(dust, roller, pan)/20230927_032", [("roller", "tool_164"), ("pan", "target_057")]),
    ("pour_bowl_plate", "pour_bowl_plate_20231024_246", "(pour in some, bowl, plate)/20231024_246", [("bowl", "tool_180"), ("plate", "target_052")]),
    ("scrape_knife_plate", "scrape_knife_plate_20231015_248", "(scrape off, knife, plate)/20231015_248", [("knife", "tool_202"), ("plate", "target_165")]),
    ("skim_spatula_pan", "skim_spatula_pan_20231020_033", "(skim off, spatula, pan)/20231020_033", [("spatula", "tool_034"), ("pan", "target_201")]),
]


def hand_centric_contact(hand_verts: np.ndarray, hand_faces: np.ndarray, obj_pts: np.ndarray):
    """Approximate contact using sampled object points and local hand normals.
    Returns (min_unsigned_dist_m, max_pen_inside_hand_m).
    """
    # 1. Minimum distance between hand vertices and the sampled object points.
    tree_o = cKDTree(obj_pts)
    d_h2o, _ = tree_o.query(hand_verts, k=1)
    min_dist = float(d_h2o.min())

    # 2. Hand-centric penetration: object pts inside hand surface (outward hand normals, local finger thickness <= 20mm)
    hm = trimesh.Trimesh(hand_verts, hand_faces, process=False)
    vn = np.asarray(hm.vertex_normals, dtype=np.float64)
    tree_h = cKDTree(hand_verts)
    d_o2h, idx = tree_h.query(obj_pts, k=1)
    diff = obj_pts - hand_verts[idx]
    dot = np.sum(diff * vn[idx], axis=-1)
    inside = (dot < 0.0) & (d_o2h < 0.020)
    max_pen = float(d_o2h[inside].max()) if inside.any() else 0.0
    return min_dist, max_pen


def eval_one_object(seq_taco, gt_obj_name, pred_mesh_path, pred_layout_json, hand_npz_path, gt_hands, E):
    P_gt = np.load(f"{TACO_BASE}/Object_Poses/{seq_taco}/{gt_obj_name}.npy")
    obj_id = gt_obj_name.split("_")[-1]
    gt_mesh = trimesh.load(f"{TACO_BASE}/object_models_released/{obj_id}_cm.obj", force="mesh", process=False)
    gt_mesh.vertices = gt_mesh.vertices * 0.01

    pred_mesh = trimesh.load(pred_mesh_path, force="mesh", process=False)
    if isinstance(pred_mesh, trimesh.Scene):
        pred_mesh = pred_mesh.dump(concatenate=True)

    with open(pred_layout_json) as f:
        layout = json.load(f)
    opt_scale = layout.get("translation_scale_optimization", {}).get("mesh_scale", None)

    check_hand_input(layout, hand_npz_path)
    # Trimesh can use its own generator. Seed each mesh explicitly so both
    # methods see the same GT points, independent of evaluation order.
    pts_gt, _ = trimesh.sample.sample_surface(gt_mesh, 2048, seed=42)
    pts_pred_raw, _ = trimesh.sample.sample_surface(pred_mesh, 2048, seed=43)

    frames_pred = {}
    scales = []
    for o in layout["objects"]:
        fi = o.get("frame_idx", None)
        if fi is None:
            continue
        lts = o["local_to_scene"]
        s = float(opt_scale) if opt_scale is not None else float(lts["scale"][0])
        q = lts["quat_wxyz_camera_frame"]
        R = Rot.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
        t = np.asarray(lts["translation_camera_frame"], dtype=np.float64)
        frames_pred[int(fi)] = (s, R, t)
        scales.append(s)

    T = min(len(E), len(P_gt))
    valid_frames = sorted(fi for fi in frames_pred if 0 <= fi < T)
    scales_arr = np.array(scales, dtype=np.float64)
    tsf_std = float(scales_arr.std() / max(scales_arr.mean(), 1e-8) * 100.0) if len(scales_arr) > 1 else 0.0

    s_mean = float(scales_arr.mean())
    gt_diag = float(np.linalg.norm(gt_mesh.bounds[1] - gt_mesh.bounds[0]))
    pred_diag = float(np.linalg.norm(pred_mesh.bounds[1] - pred_mesh.bounds[0])) * s_mean
    scale_ratio = pred_diag / max(gt_diag, 1e-8)
    scale_err_pct = abs(1.0 - scale_ratio) * 100.0

    _, sim3_cd_mm = icp_align(pts_pred_raw * s_mean, pts_gt, with_scale=True)

    with np.load(hand_npz_path) as archive:
        hand_pred = dict(archive)

    hand_side_dists = {"left": [], "right": []}
    cam_cds, f20s, abs_dzs, ts_pred, Rs_pred = [], [], [], [], []
    rel_cds_by_side = {"left": [], "right": []}
    hand_wrist_errs_by_side = {"left": [], "right": []}
    gt_min_dists, pred_min_dists, pred_pens = [], [], []

    for fi in valid_frames:
        s, R_p, t_p = frames_pred[fi]
        T_gt_cam = E[fi] @ P_gt[fi]
        R_g, t_g = T_gt_cam[:3, :3], T_gt_cam[:3, 3]

        pts_p = (pts_pred_raw * s) @ R_p.T + t_p
        pts_g = pts_gt @ R_g.T + t_g

        cd_mm, fs = chamfer_and_fscore(pts_p, pts_g, (20.0,))
        cam_cds.append(cd_mm)
        f20s.append(fs["f@20mm"])
        abs_dzs.append(abs(pts_p.mean(0)[2] - pts_g.mean(0)[2]) * 1000.0)
        ts_pred.append(t_p)
        Rs_pred.append(R_p)

        g_min_f, p_min_f, p_pen_f = 1e9, 1e9, 0.0
        for side in ("left", "right"):
            hv_g = gt_hands[side]["verts_cam"][fi]
            hf_g = gt_hands[side]["faces"]
            hw_g = gt_hands[side]["joints_cam"][fi, 0]
            dm_g, _ = hand_centric_contact(hv_g, hf_g, pts_g)
            hand_side_dists[side].append(dm_g)
            g_min_f = min(g_min_f, dm_g)

            if f"{side}_valid" in hand_pred and fi < len(hand_pred[f"{side}_valid"]) and bool(hand_pred[f"{side}_valid"][fi]):
                hv_p = hand_pred[f"{side}_vertices"][fi]
                hf_p = hand_pred[f"{side}_faces"]
                hw_p = hand_pred[f"{side}_joints"][fi, 0]
                dm_p, pn_p = hand_centric_contact(hv_p, hf_p, pts_p)
                p_min_f = min(p_min_f, dm_p)
                p_pen_f = max(p_pen_f, pn_p)
                rcd, _ = chamfer_and_fscore(pts_p - hw_p, pts_g - hw_g, ())
                rel_cds_by_side[side].append(rcd)
                hand_wrist_errs_by_side[side].append(float(np.linalg.norm(hw_p - hw_g) * 1000.0))
        gt_min_dists.append(g_min_f * 1000.0)
        pred_min_dists.append(p_min_f * 1000.0 if p_min_f < 1e8 else np.nan)
        pred_pens.append(p_pen_f * 1000.0)

    prim_side = "left" if np.mean(hand_side_dists["left"]) < np.mean(hand_side_dists["right"]) else "right"
    rel_cd = float(np.mean(rel_cds_by_side[prim_side])) if rel_cds_by_side[prim_side] else float("nan")
    h_werr = float(np.mean(hand_wrist_errs_by_side[prim_side])) if hand_wrist_errs_by_side[prim_side] else float("nan")

    ts_arr = np.array(ts_pred)
    ddt = float(np.linalg.norm(ts_arr[2:] - 2 * ts_arr[1:-1] + ts_arr[:-2], axis=-1).mean() * 1000.0) if len(ts_arr) >= 3 else 0.0
    drs = []
    for k in range(len(Rs_pred) - 1):
        dR = Rs_pred[k].T @ Rs_pred[k + 1]
        ang = np.arccos(np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0))
        drs.append(np.degrees(ang))
    dr_mean = float(np.mean(drs)) if drs else 0.0

    gt_d = np.array(gt_min_dists)
    pr_d = np.array(pred_min_dists)
    ok_c = np.isfinite(pr_d)
    gt_contact = gt_d < 15.0
    pr_contact = (pr_d < 15.0) & ok_c
    gfd_mask = gt_contact & ok_c
    gfd = float(pr_d[gfd_mask].mean()) if gfd_mask.any() else 0.0
    tp = int((gt_contact & pr_contact).sum())
    fp = int(((~gt_contact) & pr_contact).sum())
    fn = int((gt_contact & (~pr_contact)).sum())
    c_f1 = (2 * tp / max(2 * tp + fp + fn, 1)) * 100.0 if (tp + fn) > 0 else 100.0

    return {
        "n_frames": len(valid_frames),
        "hand_sha256": hand_digest(hand_npz_path),
        "gt_contact_sha256": hashlib.sha256(
            np.asarray(valid_frames, dtype="<i8").tobytes() + gt_contact.tobytes()
        ).hexdigest(),
        "sim3_cd": float(sim3_cd_mm),
        "scale_err": float(scale_err_pct),
        "tsf_std": tsf_std,
        "cam_cd": float(np.mean(cam_cds)),
        "f20": float(np.mean(f20s)),
        "abs_dz": float(np.mean(abs_dzs)),
        "jitter": ddt,
        "dr": dr_mean,
        "rel_cd": rel_cd,
        "hand_wrist_err": h_werr,
        "gfd": gfd,
        "pen": float(np.mean(pred_pens)),
        "contact_f1": float(c_f1),
        "n_gt_contact": int(gt_contact.sum()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout_name", required=True)
    ap.add_argument("--hand_name", default="egohand_vipe/all_hand_meshes_egohand_vipe.npz")
    ap.add_argument("--work_base", default=os.environ.get("TACO_WORK_BASE", "work/daid_taco"))
    ap.add_argument("--manifest", help="Optional list of [name, directory, TACO path, [[object, GT key], ...]]")
    ap.add_argument("--out_json", required=True)
    args = ap.parse_args()

    work_base = args.work_base
    rows = []
    sequences = SEQS
    if args.manifest:
        with open(args.manifest) as f:
            sequences = json.load(f)
    for short, sdir, seq_taco, objs in sequences:
        gt_hands = None
        wdir = f"{work_base}/{sdir}"
        for obj_name, gt_key in objs:
            lpath = f"{wdir}/tracking_{obj_name}/{args.layout_name}"
            mpath = f"{wdir}/ref_obj_masks_000000/{obj_name}/{obj_name}.obj"
            hpath = f"{wdir}/{args.hand_name}"
            if not os.path.exists(lpath):
                print(f"[SKIP] {short}/{obj_name}: missing {lpath}")
                continue
            if gt_hands is None:
                E, gt_hands = load_taco_gt_hands(seq_taco)
            m = eval_one_object(seq_taco, gt_key, mpath, lpath, hpath, gt_hands, E)
            m.update({"seq": short, "obj": obj_name, "gt_key": gt_key})
            rows.append(m)
            print(
                f"{short:18s} {obj_name:7s} | CamCD={m['cam_cd']:5.1f} F20={m['f20']:5.1f}% |1-s|={m['scale_err']:4.1f}% "
                f"|dZ|={m['abs_dz']:4.1f} Jit={m['jitter']:5.2f} dR={m['dr']:4.2f} | RelCD={m['rel_cd']:5.1f} GFD={m['gfd']:5.1f} Pen={m['pen']:4.1f} CF1={m['contact_f1']:5.1f}% HW={m['hand_wrist_err']:5.1f}"
            )

    if not rows:
        ap.error("No object layouts found for this benchmark")

    def avg(k):
        xs = [r[k] for r in rows if np.isfinite(r[k])]
        return float(np.mean(xs)) if xs else float("nan")

    summary = {k: avg(k) for k in ["sim3_cd", "scale_err", "tsf_std", "cam_cd", "f20", "abs_dz", "jitter", "dr", "rel_cd", "hand_wrist_err", "gfd", "pen", "contact_f1"]}
    print("-" * 130)
    print(
        f"MEAN (n={len(rows):2d})               | CamCD={summary['cam_cd']:5.2f} F20={summary['f20']:5.1f}% |1-s|={summary['scale_err']:4.1f}% "
        f"|dZ|={summary['abs_dz']:4.1f} Jit={summary['jitter']:5.2f} dR={summary['dr']:4.2f} | RelCD={summary['rel_cd']:5.2f} GFD={summary['gfd']:5.2f} Pen={summary['pen']:4.2f} CF1={summary['contact_f1']:5.1f}% HW={summary['hand_wrist_err']:5.1f}"
    )
    with open(args.out_json, "w") as f:
        json.dump({"layout_name": args.layout_name, "hand_name": args.hand_name, "summary": summary, "rows": rows}, f, indent=2)


if __name__ == "__main__":
    main()
