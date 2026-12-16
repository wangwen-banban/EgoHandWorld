"""Route 4: refine Route 3 objects against fixed EgoHandWorld meshes.

Each object has one scale and per-frame translation and rotation corrections.
Hand positions, topology, validity and articulation are read-only observations.
The historical CLI filename is retained for existing pipeline scripts.
"""
import argparse
import json
import os
import shutil
import sys
import warnings
from pathlib import Path

if __package__:
    from .fixed_hands import check_hand_input, hand_digest
else:
    from fixed_hands import check_hand_input, hand_digest

for _i, _a in enumerate(sys.argv):
    if _a == "--gpu" and _i + 1 < len(sys.argv):
        os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[_i + 1]
        break

import cv2
import numpy as np
import torch
import trimesh
from PIL import Image
from scipy.ndimage import binary_closing, binary_opening
from scipy.spatial.transform import Rotation as Rot


def load_K(work_dir: str, intrinsics_json: str = "", intrinsics_txt: str = "") -> np.ndarray:
    if intrinsics_json:
        with open(intrinsics_json) as f:
            kd = json.load(f)
        if "K" in kd:
            return np.asarray(kd["K"], dtype=np.float32).reshape(3, 3)
        return np.array(
            [[float(kd["fx"]), 0.0, float(kd["cx"])], [0.0, float(kd["fy"]), float(kd["cy"])], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
    if intrinsics_txt:
        return np.loadtxt(intrinsics_txt).astype(np.float32)
    return np.load(os.path.join(work_dir, "all_frames", "000000_intrinsics.npy")).astype(np.float32)


def rodrigues_batch(w: torch.Tensor) -> torch.Tensor:
    theta = torch.linalg.norm(w, dim=-1, keepdim=True).clamp(min=1e-8)
    k = w / theta
    kx, ky, kz = k[:, 0], k[:, 1], k[:, 2]
    zeros = torch.zeros_like(kx)
    K = torch.stack(
        [
            torch.stack([zeros, -kz, ky], dim=-1),
            torch.stack([kz, zeros, -kx], dim=-1),
            torch.stack([-ky, kx, zeros], dim=-1),
        ],
        dim=-2,
    )
    I = torch.eye(3, device=w.device, dtype=w.dtype).unsqueeze(0).expand(w.shape[0], 3, 3)
    s = torch.sin(theta).unsqueeze(-1)
    c = (1.0 - torch.cos(theta)).unsqueeze(-1)
    return I + s * K + c * (K @ K)


def compute_hand_normals_batch(verts_np: np.ndarray, faces_np: np.ndarray, valid_np: np.ndarray, sub_ids: np.ndarray):
    """Precompute normals on the fixed hand surface for valid frames."""
    T = len(verts_np)
    nrms = np.zeros((T, len(sub_ids), 3), dtype=np.float32)
    for t in range(T):
        if not valid_np[t]:
            continue
        m = trimesh.Trimesh(verts_np[t], faces_np, process=False)
        nrms[t] = np.asarray(m.vertex_normals, dtype=np.float32)[sub_ids]
    return nrms


def detect_contact_and_occlusion_2d(
    hand_verts_sub: np.ndarray,
    hand_valid: np.ndarray,
    masks: list,
    K: np.ndarray,
    R_init: np.ndarray,
    t_init: np.ndarray,
    s0: float,
    obj_pts_can: np.ndarray,
    T: int,
):
    H, W = masks[0].shape[:2]
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    kern_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    kern_ero = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    c_raw = np.zeros(T, dtype=bool)
    front_idx, behind_idx = [], []
    for t in range(T):
        m = masks[t].astype(np.uint8)
        if not hand_valid[t] or m.sum() < 20:
            front_idx.append(np.empty(0, dtype=np.int64))
            behind_idx.append(np.empty(0, dtype=np.int64))
            continue
        m_dil = cv2.dilate(m, kern_dil)
        m_ero = cv2.erode(m, kern_ero)
        ys_m, xs_m = np.where(m > 0)
        y0, y1, x0, x1 = int(ys_m.min()), int(ys_m.max()), int(xs_m.min()), int(xs_m.max())

        vs = hand_verts_sub[t]
        z = np.maximum(vs[:, 2], 1e-4)
        u = np.round(fx * vs[:, 0] / z + cx).astype(np.int32)
        v = np.round(fy * vs[:, 1] / z + cy).astype(np.int32)
        in_img = (vs[:, 2] > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)

        in_dil = np.zeros(len(vs), dtype=bool)
        in_dil[in_img] = m_dil[v[in_img], u[in_img]] > 0

        # Gate candidates by image overlap and a loose 3D distance bound.
        obj_cam = (obj_pts_can[::4] * s0) @ R_init[t].T + t_init[t]
        d3 = np.linalg.norm(vs[:, None, :] - obj_cam[None, :, :], axis=-1).min()
        if in_dil.sum() >= 5 and d3 < 0.18:
            c_raw[t] = True

        in_ero = np.zeros(len(vs), dtype=bool)
        in_ero[in_img] = m_ero[v[in_img], u[in_img]] > 0
        in_hole = np.zeros(len(vs), dtype=bool)
        if in_img.any():
            ui, vi = u[in_img], v[in_img]
            in_bbox = (ui >= x0) & (ui <= x1) & (vi >= y0) & (vi <= y1)
            in_hole[in_img] = in_bbox & (m[vi, ui] == 0) & (m_dil[vi, ui] > 0)
        front_idx.append(np.where(in_hole)[0].astype(np.int64))
        behind_idx.append(np.where(in_ero)[0].astype(np.int64))

    if c_raw.sum() > 0:
        c_filt = binary_closing(c_raw, structure=np.ones(5))
        c_filt = binary_opening(c_filt, structure=np.ones(3))
        if c_filt.sum() < 3:
            c_filt = c_raw
    else:
        c_filt = c_raw
    # Temporal closing can bridge gaps where a hand was never detected.
    return c_filt & hand_valid, front_idx, behind_idx


def load_fixed_hands(path, T, device):
    """Keep only constants needed by the object losses. Joints never enter the graph."""
    hands = {}
    with np.load(path) as archive:
        for side in ("left", "right"):
            if f"{side}_vertices" not in archive:
                continue
            vertices = archive[f"{side}_vertices"]
            valid = archive[f"{side}_valid"].astype(bool)
            faces = archive[f"{side}_faces"]
            if len(vertices) != T or valid.shape != (T,):
                raise ValueError(f"{side} hand and RGB frame counts must match ({T})")
            if not np.isfinite(vertices[valid]).all():
                raise ValueError(f"{side} hand has non-finite vertices in a valid frame")
            ids = np.arange(0, vertices.shape[1], 4)
            normals = compute_hand_normals_batch(vertices, faces, valid, ids)
            points = vertices[:, ids].astype(np.float32)
            hands[side] = {
                "verts_sub": torch.tensor(points, device=device),
                "nrms_sub": torch.tensor(normals, device=device),
                "verts_sub_np": points,
                "valid_np": valid,
            }
    if not hands:
        raise ValueError("Expected EgoHandWorld mesh NPZ with left or right vertices")
    return hands


def order_weights(indices, contacts, vertex_count, device):
    """Average each nonempty frame separately before pooling order evidence."""
    weights = np.zeros((len(contacts), vertex_count), dtype=np.float32)
    for row, frame in enumerate(contacts):
        ids = indices[frame]
        if len(ids):
            weights[row, ids] = 1.0 / len(ids)
    return torch.as_tensor(weights, device=device)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Route 4: object-only refinement with fixed EgoHandWorld hands")
    ap.add_argument("--work_dir", required=True)
    ap.add_argument("--obj", action="append", required=True, help="Object name (repeatable)")
    ap.add_argument("--in_json", action="append", required=True, help="Input Route 3 layout JSON (matches --obj)")
    ap.add_argument("--out_json", action="append", required=True, help="Output Route 4 layout JSON (matches --obj)")
    ap.add_argument("--hand_npz", required=True, help="Input EgoHand NPZ")
    ap.add_argument("--out_hand_npz", help="Legacy compatibility: byte-for-byte copy of --hand_npz")
    ap.add_argument("--intrinsics_json", default="")
    ap.add_argument("--intrinsics_txt", default="")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--iters", type=int, default=180)
    ap.add_argument("--no_hand_shift", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--max_hand_ray", type=float, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.max_hand_ray is not None:
        warnings.warn("--max_hand_ray is ignored. Route 4 always keeps the input hands fixed.")
    if not len(args.obj) == len(args.in_json) == len(args.out_json):
        ap.error("Provide one --in_json and --out_json for each --obj")
    if args.iters <= 0:
        ap.error("--iters must be positive")

    # A mistaken output path must never overwrite the hand archive or Route 3.
    inputs = [Path(path).resolve() for path in [args.hand_npz, *args.in_json]]
    outputs = [Path(path).resolve() for path in args.out_json]
    if args.out_hand_npz:
        dest = Path(args.out_hand_npz).resolve()
        if dest == inputs[0] or (dest.exists() and dest.samefile(inputs[0])):
            args.out_hand_npz = None
        else:
            outputs.append(dest)
    for i, path in enumerate(outputs):
        for other in inputs + outputs[:i]:
            if path == other or (path.exists() and other.exists() and path.samefile(other)):
                ap.error(f"Output overlaps another input or output: {path}")
    return args


def main(argv=None):
    args = parse_args(argv)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    wdir = args.work_dir
    frames = sorted(Path(wdir, "all_frames").glob("[0-9][0-9][0-9][0-9][0-9][0-9].png"))
    T = len(frames)
    if not T or any(int(path.stem) != i for i, path in enumerate(frames)):
        raise ValueError("Expected contiguous RGB frames starting at 000000.png")
    with Image.open(frames[0]) as image:
        W, H = image.size
    K_np = load_K(wdir, args.intrinsics_json, args.intrinsics_txt)
    K_t = torch.tensor(K_np, device=device)
    hand_sha = hand_digest(args.hand_npz)
    hands = load_fixed_hands(args.hand_npz, T, device)

    # Load all objects
    objs = []
    for name, in_j, out_j in zip(args.obj, args.in_json, args.out_json):
        with open(in_j) as f:
            lay = json.load(f)
        check_hand_input(lay, args.hand_npz)
        mesh_path = os.path.join(wdir, "ref_obj_masks_000000", name, f"{name}.obj")
        mesh = trimesh.load(mesh_path, force="mesh", process=False)
        if isinstance(mesh, trimesh.Scene):
            mesh = mesh.dump(concatenate=True)
        pts_np, _ = trimesh.sample.sample_surface(mesh, 768, seed=42)
        pts_np = pts_np.astype(np.float32)

        masks = []
        for t in range(T):
            mp = os.path.join(wdir, "video_segmentation", "masks", f"frame_{t:06d}_masks", f"{name}.png")
            masks.append((np.array(Image.open(mp).convert("L")) > 128) if os.path.exists(mp) else np.zeros((H, W), dtype=bool))

        if sorted(int(o["frame_idx"]) for o in lay["objects"]) != list(range(T)):
            raise ValueError(f"{name}: expected one Route 3 pose for every RGB frame")
        s0 = float(lay.get("translation_scale_optimization", {}).get("mesh_scale", 1.0))
        R_init = np.repeat(np.eye(3, dtype=np.float32)[None], T, axis=0)
        t_init = np.zeros((T, 3), dtype=np.float32)
        for o in lay["objects"]:
            fi = int(o["frame_idx"])
            if 0 <= fi < T:
                lts = o["local_to_scene"]
                if "translation_scale_optimization" not in lay:
                    s0 = float(lts["scale"][0])
                q = lts["quat_wxyz_camera_frame"]
                R_init[fi] = Rot.from_quat([q[1], q[2], q[3], q[0]]).as_matrix().astype(np.float32)
                t_init[fi] = np.asarray(lts["translation_camera_frame"], dtype=np.float32)

        dt_init = np.linalg.norm(np.diff(t_init, axis=0), axis=-1)
        med_m = float(np.median(dt_init) * 1000.0) if len(dt_init) else 0.0
        span_m = float(np.linalg.norm(t_init.max(0) - t_init.min(0)))
        is_static = (med_m < 4.5) and (span_m < 0.09)

        contacts = {}
        order = {}
        for side, hd in hands.items():
            cf, fi_l, bi_l = detect_contact_and_occlusion_2d(
                hd["verts_sub_np"], hd["valid_np"], masks, K_np, R_init, t_init, s0, pts_np, T
            )
            frames_in_contact = np.flatnonzero(cf)
            contacts[side] = torch.as_tensor(frames_in_contact, device=device)
            nv = hd["verts_sub"].shape[1]
            n_terms = sum(bool(len(ids[i])) for ids in (fi_l, bi_l) for i in frames_in_contact)
            order[side] = (
                order_weights(fi_l, frames_in_contact, nv, device),
                order_weights(bi_l, frames_in_contact, nv, device),
                max(1, n_terms),
            )

        R0_t = torch.tensor(R_init, device=device)
        t0_t = torch.tensor(t_init, device=device)
        pts_t = torch.tensor(pts_np, device=device)
        anchor_pts = pts_t[::12]  # (64, 3)
        with torch.no_grad():
            p0 = (anchor_pts.unsqueeze(0) * s0) @ R0_t.transpose(1, 2) + t0_t[:, None, :]
            uv0 = p0[..., :2] / p0[..., 2:3].clamp(min=0.05)
            uv0_px = torch.stack([uv0[..., 0] * K_t[0, 0] + K_t[0, 2], uv0[..., 1] * K_t[1, 1] + K_t[1, 2]], dim=-1)

        objs.append({
            "name": name, "in_layout": lay, "out_json": out_j,
            "s0": s0, "R0": R0_t, "t0": t0_t, "pts": pts_t,
            "anchor_pts": anchor_pts, "uv0_px": uv0_px, "is_static": is_static,
            "contacts": contacts, "order": order,
        })
        c_str = " ".join(f"{s}={contacts[s].numel()}" for s in contacts)
        print(f"[Route4-Object INIT {name}] T={T} s0={s0:.4f} static={is_static} contacts({c_str})", flush=True)

    # Only object parameters are trainable: one scale per track and one pose per frame.
    obj_params = []
    for _ in objs:
        obj_params.append({
            "log_s": torch.zeros((), device=device, requires_grad=True),
            "d_ray": torch.zeros((T,), device=device, requires_grad=True),
            "d_lat": torch.zeros((T, 3), device=device, requires_grad=True),
            "d_rot": torch.zeros((T, 3), device=device, requires_grad=True),
        })

    all_vars = [param for obj in obj_params for param in obj.values()]
    opt = torch.optim.Adam(all_vars, lr=0.010)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.iters, eta_min=0.001)

    for it in range(args.iters):
        opt.zero_grad()
        total = torch.tensor(0.0, device=device)

        # Only the object transform can respond to the hand constraints.
        for ob, op in zip(objs, obj_params):
            s = ob["s0"] * torch.exp(op["log_s"].clamp(-0.14, 0.14))
            R = rodrigues_batch(op["d_rot"]) @ ob["R0"]
            lam_o = torch.exp(op["d_ray"].clamp(-0.14, 0.14)).unsqueeze(-1)
            t_pos = lam_o * ob["t0"] + op["d_lat"]

            # 1. Object 2D reprojection preservation under K_vipe
            p_anc = (ob["anchor_pts"].unsqueeze(0) * s) @ R.transpose(1, 2) + t_pos[:, None, :]
            uv = p_anc[..., :2] / p_anc[..., 2:3].clamp(min=0.05)
            uv_px = torch.stack([uv[..., 0] * K_t[0, 0] + K_t[0, 2], uv[..., 1] * K_t[1, 1] + K_t[1, 2]], dim=-1)
            loss_2d = ((uv_px - ob["uv0_px"]) / 10.0).pow(2).mean()

            # 2. Object metric anchor (keep FoundationPose K_vipe depth grounded; smooth residual jitter!)
            loss_anc_s = (op["log_s"] / 0.06).pow(2)
            loss_anc_ray = (op["d_ray"] / 0.045).pow(2).mean()
            loss_anc_lat = (op["d_lat"] / 0.015).pow(2).mean()
            loss_anc_rot = (op["d_rot"] / 0.10).pow(2).mean()

            # 3. Temporal smoothness of the object trajectory
            if T >= 3:
                acc = t_pos[2:] - 2.0 * t_pos[1:-1] + t_pos[:-2]
                vel = t_pos[1:] - t_pos[:-1]
                loss_acc = (acc / 0.004).pow(2).mean()
                loss_vel = (vel / 0.012).pow(2).mean()
                dR_seq = R[:-1].transpose(1, 2) @ R[1:]
                tr_err = (3.0 - dR_seq.diagonal(dim1=-2, dim2=-1).sum(dim=-1)).clamp(min=0.0)
                loss_rsm = (tr_err / 0.008).mean()
            else:
                loss_acc = loss_vel = loss_rsm = torch.tensor(0.0, device=device)

            w_vel = 1.20 if ob["is_static"] else 0.06
            w_acc = 1.80 if ob["is_static"] else 0.85
            w_rsm = 0.60 if ob["is_static"] else 0.22

            # 4. Contact attraction, hand-normal repulsion and occlusion ordering
            p_obj = (ob["pts"].unsqueeze(0) * s) @ R.transpose(1, 2) + t_pos[:, None, :]  # (T, Mo, 3)
            loss_c = torch.tensor(0.0, device=device)
            loss_p = torch.tensor(0.0, device=device)
            loss_ord = torch.tensor(0.0, device=device)

            for side, hd in hands.items():
                cm = ob["contacts"][side]
                if cm.numel() == 0:
                    continue
                vh = hd["verts_sub"]
                vh_a = vh[cm]
                nh_a = hd["nrms_sub"][cm]
                po_a = p_obj[cm]
                # Neighbour identities are discrete. Gather the selected points
                # before differentiating to avoid storing a T x V x M graph.
                with torch.no_grad():
                    distances = torch.cdist(vh_a, po_a)
                    idx = distances.argmin(dim=1)
                    obj_idx = distances.argmin(dim=2)
                    del distances
                b_idx = torch.arange(len(cm), device=device)[:, None]
                near_v = vh_a[b_idx, idx]
                near_n = nh_a[b_idx, idx]
                d_o2h = torch.linalg.vector_norm(po_a - near_v, dim=-1)
                dot = ((po_a - near_v) * near_n).sum(dim=-1)
                inside = (dot < 0.0) & (d_o2h < 0.020)
                pen_d = torch.where(inside, torch.relu(d_o2h - 0.002), torch.zeros_like(d_o2h))
                pen_top = torch.topk(pen_d, k=min(24, pen_d.shape[1]), dim=-1).values
                loss_p = loss_p + (pen_top / 0.008).pow(2).mean()

                # Unsigned contact attraction on candidate frames
                d_h2o = torch.linalg.vector_norm(vh_a - po_a[b_idx, obj_idx], dim=-1)
                closest12 = torch.topk(d_h2o, k=min(12, d_h2o.shape[1]), dim=-1, largest=False).values
                sigma_c = 0.015
                e_c = sigma_c * torch.log1p(torch.relu(closest12 - 0.003) / sigma_c)
                loss_c = loss_c + (e_c / 0.010).mean()

                # Approximate depth order using the object origin.
                front, behind, count = ob["order"][side]
                z_delta = (vh_a[..., 2] - t_pos[cm, 2, None]) / 0.015
                loss_ord = loss_ord + (
                    front * torch.sigmoid(z_delta) + behind * torch.sigmoid(-z_delta)
                ).sum() / count

            total = total + (
                2.5 * loss_2d
                + 2.4 * loss_c
                + 3.0 * loss_p
                + 0.35 * loss_ord
                + w_acc * loss_acc
                + w_vel * loss_vel
                + w_rsm * loss_rsm
                + 1.6 * loss_anc_s
                + 1.8 * loss_anc_ray
                + 2.0 * loss_anc_lat
                + 0.8 * loss_anc_rot
            )

        if not torch.isfinite(total):
            raise FloatingPointError(f"Non-finite object loss at iteration {it}")
        total.backward()
        opt.step()
        sched.step()

    # Save refined objects
    with torch.no_grad():
        for ob, op in zip(objs, obj_params):
            s_final = float(ob["s0"] * torch.exp(op["log_s"].clamp(-0.14, 0.14)).item())
            R_final = (rodrigues_batch(op["d_rot"]) @ ob["R0"]).cpu().numpy()
            lam_o = torch.exp(op["d_ray"].clamp(-0.14, 0.14)).unsqueeze(-1)
            t_final = (lam_o * ob["t0"] + op["d_lat"]).cpu().numpy()

            out_lay = ob["in_layout"]
            out_lay.setdefault("translation_scale_optimization", {}).update({
                "mesh_scale": s_final,
                "method": "route4_object_only",
                "fixed_hand_sha256": hand_sha,
                "s_mult": s_final / max(ob["s0"], 1e-8),
                "is_static": ob["is_static"],
            })
            for o in out_lay["objects"]:
                fi = int(o["frame_idx"])
                if 0 <= fi < T:
                    q_xyzw = Rot.from_matrix(R_final[fi]).as_quat()
                    o["local_to_scene"]["quat_wxyz_camera_frame"] = [float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])]
                    o["local_to_scene"]["translation_camera_frame"] = [float(x) for x in t_final[fi]]
                    o["local_to_scene"]["scale"] = [s_final, s_final, s_final]
            os.makedirs(os.path.dirname(os.path.abspath(ob["out_json"])), exist_ok=True)
            with open(ob["out_json"], "w") as f:
                json.dump(out_lay, f, indent=2, allow_nan=False)
            print(f"[Route4-Object OBJ DONE {ob['name']}] s={ob['s0']:.4f}->{s_final:.4f} (x{s_final/ob['s0']:.3f}) -> {ob['out_json']}", flush=True)

    if args.out_hand_npz:
        Path(args.out_hand_npz).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.hand_npz, args.out_hand_npz)


if __name__ == "__main__":
    main()
