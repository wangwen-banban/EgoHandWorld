"""Route 4 (Joint Scene HOI-Contact-Opt): EgoMatrix + OmniHOI Joint Hand-Object Refinement.

Key principles:
  1. Single Global Scale Lock per object (TSF = 0%): eliminates scale flickering.
  2. Joint Object + Hand Ray Alignment (EgoMatrix Stage 3): keeps objects anchored to ViPE+FoundationPose
     metric camera depth while sliding EgoHand along its camera ray (preserving 100% of 2D projection and
     local finger articulation) to resolve monocular hand depth bias and close grasp floating gaps.
  3. Normal-Free Unsigned Contact Attraction (OmniHOI log-bounded) + Watertight Hand-Normal Penetration
     Repulsion (immune to non-watertight/concave SAM 3D object meshes).
  4. OmniHOI Occlusion-Aware Depth Ordering using SAM 3 object mask vs EgoHand projection.
  5. Adaptive Temporal Smoothness (2nd-order acceleration + SO(3) rotation smoothness).
"""
import argparse
import glob
import json
import os
import sys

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
    if intrinsics_json and os.path.exists(intrinsics_json):
        with open(intrinsics_json) as f:
            kd = json.load(f)
        if "K" in kd:
            return np.asarray(kd["K"], dtype=np.float32).reshape(3, 3)
        return np.array(
            [[float(kd["fx"]), 0.0, float(kd["cx"])], [0.0, float(kd["fy"]), float(kd["cy"])], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
    if intrinsics_txt and os.path.exists(intrinsics_txt):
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
    """Precompute outward vertex normals on EgoHand SOMA mesh (invariant under pure translation!)."""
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
        in_img = (u >= 0) & (u < W) & (v >= 0) & (v < H)

        in_dil = np.zeros(len(vs), dtype=bool)
        in_dil[in_img] = m_dil[v[in_img], u[in_img]] > 0

        # Check 2D proximity AND generous 3D distance (< 180mm to tolerate monocular hand depth bias!)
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
    return c_filt, front_idx, behind_idx


def main():
    ap = argparse.ArgumentParser(description="Route 4: Joint Scene-Level EgoMatrix + OmniHOI Refinement")
    ap.add_argument("--work_dir", required=True)
    ap.add_argument("--obj", action="append", required=True, help="Object name (repeatable)")
    ap.add_argument("--in_json", action="append", required=True, help="Input Route 3 layout JSON (matches --obj)")
    ap.add_argument("--out_json", action="append", required=True, help="Output Route 4 layout JSON (matches --obj)")
    ap.add_argument("--hand_npz", required=True, help="Input EgoHand NPZ")
    ap.add_argument("--out_hand_npz", required=True, help="Output refined EgoHand NPZ")
    ap.add_argument("--intrinsics_json", default="")
    ap.add_argument("--intrinsics_txt", default="")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--iters", type=int, default=180)
    ap.add_argument("--max_hand_ray", type=float, default=0.25, help="Max |log(lambda_hand)| along camera ray (e.g. 0.08 for conservative shift)")
    ap.add_argument("--no_hand_shift", action="store_true", help="Freeze hand poses and optimize objects only")
    args = ap.parse_args()

    assert len(args.obj) == len(args.in_json) == len(args.out_json)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    wdir = args.work_dir

    frame_files = sorted(glob.glob(os.path.join(wdir, "all_frames", "[0-9][0-9][0-9][0-9][0-9][0-9].png")))
    T = len(frame_files)
    H, W = np.array(Image.open(frame_files[0])).shape[:2]
    K_np = load_K(wdir, args.intrinsics_json, args.intrinsics_txt)
    K_t = torch.tensor(K_np, device=device)

    # Load hands
    hand_raw = dict(np.load(args.hand_npz))
    sub_step = 4  # ~715 verts per hand -> fast & detailed on A100
    hands = {}
    for side in ("left", "right"):
        if f"{side}_vertices" not in hand_raw:
            continue
        verts_full = hand_raw[f"{side}_vertices"][:T].astype(np.float32)
        joints_full = hand_raw[f"{side}_joints"][:T].astype(np.float32)
        valid_np = hand_raw[f"{side}_valid"][:T].astype(bool)
        faces_np = hand_raw[f"{side}_faces"].astype(np.int32)
        sub_ids = np.arange(0, verts_full.shape[1], sub_step)
        nrms_sub = compute_hand_normals_batch(verts_full, faces_np, valid_np, sub_ids)
        wrist = joints_full[:, 0, :].copy()  # (T, 3)
        hands[side] = {
            "verts_full": verts_full,
            "joints_full": joints_full,
            "valid_np": valid_np,
            "verts_sub": torch.tensor(verts_full[:, sub_ids], device=device),
            "nrms_sub": torch.tensor(nrms_sub, device=device),
            "wrist": torch.tensor(wrist, device=device),
            "valid": torch.tensor(valid_np, device=device),
            "verts_sub_np": verts_full[:, sub_ids],
        }

    # Load all objects
    objs = []
    for name, in_j, out_j in zip(args.obj, args.in_json, args.out_json):
        with open(in_j) as f:
            lay = json.load(f)
        mesh_path = os.path.join(wdir, "ref_obj_masks_000000", name, f"{name}.obj")
        mesh = trimesh.load(mesh_path, force="mesh", process=False)
        if isinstance(mesh, trimesh.Scene):
            mesh = mesh.dump(concatenate=True)
        rng = np.random.get_state()
        np.random.seed(42)
        pts_np, _ = trimesh.sample.sample_surface(mesh, 768)
        pts_np = pts_np.astype(np.float32)
        np.random.set_state(rng)

        masks = []
        for t in range(T):
            mp = os.path.join(wdir, "video_segmentation", "masks", f"frame_{t:06d}_masks", f"{name}.png")
            masks.append((np.array(Image.open(mp).convert("L")) > 128) if os.path.exists(mp) else np.zeros((H, W), dtype=bool))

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
        occ_f, occ_b = {}, {}
        for side, hd in hands.items():
            cf, fi_l, bi_l = detect_contact_and_occlusion_2d(
                hd["verts_sub_np"], hd["valid_np"], masks, K_np, R_init, t_init, s0, pts_np, T
            )
            contacts[side] = torch.tensor(cf, device=device)
            occ_f[side] = [torch.tensor(a, device=device, dtype=torch.long) for a in fi_l]
            occ_b[side] = [torch.tensor(a, device=device, dtype=torch.long) for a in bi_l]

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
            "contacts": contacts, "occ_f": occ_f, "occ_b": occ_b,
        })
        c_str = " ".join(f"{s}={int(contacts[s].sum())}" for s in contacts)
        print(f"[Route4-Joint INIT {name}] T={T} s0={s0:.4f} static={is_static} contacts({c_str})", flush=True)

    # Optimization parameters
    # 1. Per-object: global log_s (single scalar -> TSF=0%), per-frame d_ray, d_lat, d_rot
    obj_params = []
    for ob in objs:
        obj_params.append({
            "log_s": torch.zeros((), device=device, requires_grad=True),
            "d_ray": torch.zeros((T,), device=device, requires_grad=True),
            "d_lat": torch.zeros((T, 3), device=device, requires_grad=True),
            "d_rot": torch.zeros((T, 3), device=device, requires_grad=True),
        })

    # 2. Per-hand: global ray bias h_ray_g + per-frame smooth ray residual h_ray_t + small lateral h_lat_t
    max_hr = 0.0 if args.no_hand_shift else abs(float(args.max_hand_ray))
    hand_params = {}
    for side in hands:
        # Multi-start screening for global hand ray shift (EgoMatrix: hand depth bias is typically -15%..+5%)
        best_hg = 0.0
        best_val = 1e9
        cands = [0.0] if args.no_hand_shift else [c for c in (-0.16, -0.12, -0.08, -0.04, 0.0, 0.04) if abs(c) <= max_hr + 1e-6]
        if 0.0 not in cands:
            cands.append(0.0)
        with torch.no_grad():
            for hg in cands:
                lam_h = np.exp(hg)
                shift = (lam_h - 1.0) * hands[side]["wrist"]  # (T, 3)
                vh = hands[side]["verts_sub"] + shift[:, None, :]
                sc = 0.0
                cnt = 0
                for ob in objs:
                    cm = ob["contacts"][side]
                    if not cm.any():
                        continue
                    p_obj = (ob["pts"].unsqueeze(0) * ob["s0"]) @ ob["R0"].transpose(1, 2) + ob["t0"][:, None, :]
                    dmat = torch.cdist(vh[cm], p_obj[cm])  # (Tc, Vh, Mo)
                    d_h2o = dmat.min(dim=-1).values
                    closest12 = torch.topk(d_h2o, k=12, dim=-1, largest=False).values
                    sc += float(closest12.mean().item())
                    # Also check penetration inside hand
                    d_o2h, idx = dmat.min(dim=-2)  # (Tc, Mo)
                    vh_c = vh[cm]
                    nh_c = hands[side]["nrms_sub"][cm]
                    b_idx = torch.arange(vh_c.shape[0], device=device)[:, None].expand_as(idx)
                    near_v = vh_c[b_idx, idx]
                    near_n = nh_c[b_idx, idx]
                    dot = ((p_obj[cm] - near_v) * near_n).sum(dim=-1)
                    inside = (dot < 0.0) & (d_o2h < 0.020)
                    pen = torch.where(inside, d_o2h, torch.zeros_like(d_o2h))
                    sc += 2.0 * float(pen.max(dim=-1).values.mean().item())
                    cnt += 1
                if cnt > 0:
                    sc = sc / cnt + 0.05 * abs(hg)
                    if sc < best_val:
                        best_val = sc
                        best_hg = hg
        print(f"[Route4-Joint HAND-INIT {side}] multi-start global ray log_lam={best_hg:+.3f} (x{np.exp(best_hg):.3f})", flush=True)
        hand_params[side] = {
            "h_ray_g": torch.tensor(best_hg, device=device, requires_grad=not args.no_hand_shift),
            "h_ray_t": torch.zeros((T,), device=device, requires_grad=not args.no_hand_shift),
            "h_lat": torch.zeros((T, 3), device=device, requires_grad=not args.no_hand_shift),
        }

    all_vars = []
    for p in obj_params:
        all_vars.extend(p.values())
    if not args.no_hand_shift:
        for p in hand_params.values():
            all_vars.extend(p.values())

    opt = torch.optim.Adam(all_vars, lr=0.010)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.iters, eta_min=0.001)

    for it in range(args.iters):
        opt.zero_grad()
        total = torch.tensor(0.0, device=device)

        # Compute current hand meshes (pure ray-aligned rigid translation -> preserves 100% finger pose!)
        cur_hands = {}
        for side, hd in hands.items():
            hp = hand_params[side]
            log_lam_h = (hp["h_ray_g"] + hp["h_ray_t"]).clamp(-max_hr, min(0.15, max_hr))
            lam_h = torch.exp(log_lam_h).unsqueeze(-1)
            shift = (lam_h - 1.0) * hd["wrist"] + hp["h_lat"]  # (T, 3)
            vh = hd["verts_sub"] + shift[:, None, :]
            cur_hands[side] = (vh, shift, hp)

            # Hand priors: keep lateral tiny (preserves exact 2D projection!) + smooth hand ray trajectory
            total = total + 1.5 * (hp["h_lat"] / 0.012).pow(2).mean()
            total = total + 0.35 * (hp["h_ray_t"] / 0.06).pow(2).mean()
            total = total + 0.15 * (hp["h_ray_g"] / 0.18).pow(2)
            if T >= 3:
                acc_h = shift[2:] - 2.0 * shift[1:-1] + shift[:-2]
                vel_h = shift[1:] - shift[:-1]
                total = total + 0.8 * (acc_h / 0.005).pow(2).mean() + 0.15 * (vel_h / 0.015).pow(2).mean()

        # Compute current objects & HOI losses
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

            # 3. Object temporal smoothness (crushes FoundationPose translation & rotation jitter!)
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

            # 4. HOI Contact Attraction (unsigned, normal-free!) + Hand-Normal Penetration Repulsion + Occlusion Ordering
            p_obj = (ob["pts"].unsqueeze(0) * s) @ R.transpose(1, 2) + t_pos[:, None, :]  # (T, Mo, 3)
            loss_c = torch.tensor(0.0, device=device)
            loss_p = torch.tensor(0.0, device=device)
            loss_ord = torch.tensor(0.0, device=device)

            for side, hd in hands.items():
                if not hd["valid"].any():
                    continue
                vh, _, _ = cur_hands[side]
                cm = ob["contacts"][side]

                # Only compute dense cdist on frames where hand is valid & either contact or within 15cm
                active = cm if cm.any() else hd["valid"]
                if not active.any():
                    continue
                vh_a = vh[active]
                nh_a = hd["nrms_sub"][active]
                po_a = p_obj[active]
                dmat = torch.cdist(vh_a, po_a)  # (Ta, Vh, Mo)

                # (a) Hand-Normal Penetration Repulsion (immune to flipped SAM3D object normals!)
                d_o2h, idx = dmat.min(dim=-2)  # (Ta, Mo)
                b_idx = torch.arange(vh_a.shape[0], device=device)[:, None].expand_as(idx)
                near_v = vh_a[b_idx, idx]
                near_n = nh_a[b_idx, idx]
                dot = ((po_a - near_v) * near_n).sum(dim=-1)
                inside = (dot < 0.0) & (d_o2h < 0.020)
                pen_d = torch.where(inside, torch.relu(d_o2h - 0.002), torch.zeros_like(d_o2h))
                pen_top = torch.topk(pen_d, k=min(24, pen_d.shape[1]), dim=-1).values
                loss_p = loss_p + (pen_top / 0.008).pow(2).mean()

                # (b) OmniHOI Unsigned Contact Attraction on active contact frames
                if cm.any():
                    d_h2o = dmat.min(dim=-1).values  # (Tc, Vh)
                    closest12 = torch.topk(d_h2o, k=min(12, d_h2o.shape[1]), dim=-1, largest=False).values
                    sigma_c = 0.015
                    e_c = sigma_c * torch.log1p(torch.relu(closest12 - 0.003) / sigma_c)
                    loss_c = loss_c + (e_c / 0.010).mean()

                    # (c) OmniHOI Occlusion-Aware Depth Ordering
                    ord_terms = []
                    for ti in torch.where(cm)[0].tolist():
                        fi_idx = ob["occ_f"][side][ti]
                        bi_idx = ob["occ_b"][side][ti]
                        if len(fi_idx) > 0:
                            ord_terms.append(torch.sigmoid((vh[ti, fi_idx, 2] - t_pos[ti, 2]) / 0.015).mean())
                        if len(bi_idx) > 0:
                            ord_terms.append(torch.sigmoid((t_pos[ti, 2] - vh[ti, bi_idx, 2]) / 0.015).mean())
                    if ord_terms:
                        loss_ord = loss_ord + torch.stack(ord_terms).mean()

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

            out_lay = json.loads(json.dumps(ob["in_layout"]))
            out_lay["translation_scale_optimization"] = {
                "mesh_scale": s_final,
                "method": "route4_joint_hoi_contact_opt",
                "s_mult": s_final / max(ob["s0"], 1e-8),
                "is_static": ob["is_static"],
            }
            for o in out_lay["objects"]:
                fi = int(o["frame_idx"])
                if 0 <= fi < T:
                    q_xyzw = Rot.from_matrix(R_final[fi]).as_quat()
                    o["local_to_scene"]["quat_wxyz_camera_frame"] = [float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])]
                    o["local_to_scene"]["translation_camera_frame"] = [float(x) for x in t_final[fi]]
                    o["local_to_scene"]["scale"] = [s_final, s_final, s_final]
            os.makedirs(os.path.dirname(os.path.abspath(ob["out_json"])), exist_ok=True)
            with open(ob["out_json"], "w") as f:
                json.dump(out_lay, f, indent=2)
            print(f"[Route4-Joint OBJ DONE {ob['name']}] s={ob['s0']:.4f}->{s_final:.4f} (x{s_final/ob['s0']:.3f}) -> {ob['out_json']}", flush=True)

        # Save ray-refined hands (exact rigid translation per frame -> preserves local MANO/SOMA articulation!)
        out_hand = dict(hand_raw)
        for side, hd in hands.items():
            hp = hand_params[side]
            log_lam_h = (hp["h_ray_g"] + hp["h_ray_t"]).clamp(-max_hr, min(0.15, max_hr))
            lam_h = torch.exp(log_lam_h).unsqueeze(-1)
            shift_np = ((lam_h - 1.0) * hd["wrist"] + hp["h_lat"]).cpu().numpy()  # (T, 3)
            v_new = hd["verts_full"].copy()
            j_new = hd["joints_full"].copy()
            v_new[hd["valid_np"]] += shift_np[hd["valid_np"], None, :]
            j_new[hd["valid_np"]] += shift_np[hd["valid_np"], None, :]
            out_hand[f"{side}_vertices"] = v_new
            out_hand[f"{side}_joints"] = j_new
            dz_mm = float(shift_np[hd["valid_np"], 2].mean() * 1000.0) if hd["valid_np"].any() else 0.0
            print(f"[Route4-Joint HAND DONE {side}] mean ray dZ={dz_mm:+.1f}mm", flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(args.out_hand_npz)), exist_ok=True)
        np.savez_compressed(args.out_hand_npz, **out_hand)
        print(f"[Route4-Joint SAVED HANDS] {args.out_hand_npz}", flush=True)


if __name__ == "__main__":
    main()
