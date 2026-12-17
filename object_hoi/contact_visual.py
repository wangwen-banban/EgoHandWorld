"""Depth and silhouette evidence for the fixed-hand contact stage."""
import cv2
import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

if __package__:
    from . import recover_object as recovery
else:
    import recover_object as recovery


def mask_extent(mask):
    y, x = np.nonzero(mask)
    if len(x) < 70:
        return None
    bounds = np.quantile(np.c_[x, y], [.01, .99], axis=0)
    return np.linalg.norm(bounds[1] - bounds[0])


def observations(mesh, pose, hands, K, masks, depths, recovered, mask_dir, obj):
    rot, t, scale = pose
    vertices = np.asarray(mesh.vertices) * scale
    moved = any(recovered["translation_m"])
    frames = recovered["keyframes"] if moved else np.rint(np.linspace(0, len(t) - 1, 13)).astype(int)
    result = []
    for f in frames:
        depth = depths[f]
        if moved:
            active = list(recovery.visible_hands(hands, K, depth.shape, f))
            if not active or not masks[f]:
                raise ValueError("Recovery anchors do not match this hand or candidate cache")
            mask = recovery.choose_mask(masks[f], active)
        else:
            path = mask_dir / f"frame_{f:06d}_masks" / (obj + ".png")
            if not path.is_file():
                continue
            raw = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if raw is None:
                raise ValueError(f"Unreadable mask {path}")
            mask = cv2.resize(raw, depth.shape[::-1], interpolation=cv2.INTER_NEAREST) > 128
        z = recovery.render_depth(vertices @ rot[f].T + t[f], mesh.faces, K, depth.shape)
        visible = np.isfinite(z)
        model = recovery.unproject(z, visible, K)
        observed = recovery.unproject(depth, mask, K)
        if min(len(model), len(observed)) < 20:
            continue
        target, predicted = np.median(observed, axis=0), np.median(model, axis=0)
        width, span = mask_extent(mask), mask_extent(visible)
        ratio = width * target[2] / (span * predicted[2]) if width and span else None
        shared = visible & mask & (depth > .05) & (depth < 5)
        dz = np.median(depth[shared] - z[shared]) if shared.sum() >= 50 else None
        result.append(dict(frame=f, residual=target - predicted, ratio=ratio, dz=dz,
                           overlap=(visible & mask).sum() / (visible | mask).sum(),
                           relative=predicted - (vertices.mean(0) @ rot[f].T + t[f])))
    return result


def visual_anchor(mesh, pose, obs, moved):
    """Estimate one scale per clip and a conservative displacement along the camera ray."""
    rot, t, scale = pose
    center = rot @ (mesh.vertices.mean(0) * scale)
    ratios = [q["ratio"] for q in obs if q["ratio"] is not None and .25 < q["ratio"] < 2.5
              and (moved or q["overlap"] >= .45)]
    factor = 1.
    if len(ratios) >= (2 if moved else 5):
        estimate = np.quantile(ratios, .68) * 1.035
        weight, bound = (.5, .16) if moved else (.45, .065)
        if np.ptp(np.quantile(ratios, [.25, .75])) > .24:
            weight *= .5
        raw = np.clip(1 + weight * (estimate - 1), 1 - bound, 1 + bound)
        factor += (raw - 1) * (.60 if moved else .75)
    anchor = t + (1 - factor) * center
    if moved and obs:
        offsets = np.stack([q["residual"] + (1 - factor) * q["relative"] for q in obs])
        median = np.median(offsets, axis=0)
        good = np.linalg.norm(offsets - median, axis=1) < .18
        if good.sum() >= 2:
            ids = np.array([q["frame"] for q in obs])[good]
            offsets = offsets[good]
            path = np.stack([np.interp(np.arange(len(t)), ids, v) for v in offsets.T], axis=1)
            delta = .88 * (.25 * np.median(offsets, axis=0)
                           + .75 * gaussian_filter1d(path, 3., axis=0, mode="nearest"))
        else:
            delta = .5 * median[None]
        # Reproduce the global safety bound and then the stricter contact-stage bound.
        for limit in (.20, .025):
            delta *= np.minimum(1., limit / np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1e-8))
        anchor += delta
    elif len(ratios) >= 5:
        terms = [q["dz"] + (1 - factor) * q["relative"][2] for q in obs
                 if q["ratio"] is not None and .25 < q["ratio"] < 2.5
                 and q["overlap"] >= .45 and q["dz"] is not None]
        if len(terms) >= 4:
            dz = np.clip(.60 * np.median(terms), -.025, .025) * .48
            anchor += dz * (center + t) / np.maximum((center + t)[:, 2:3], .15)
    if anchor[:, 2].min() < .06:
        return t, scale
    return anchor, float(scale * factor)


def retry_candidates(mesh, pose, hands, K, masks, depths, recovered):
    """Optional additional retry for previously unchanged, persistently distant tracks."""
    gap = recovered["gap_q25_m"]
    if any(recovered["translation_m"]) or gap is None or gap <= .070:
        return np.zeros(3)
    rot, t, scale = pose
    v = np.asarray(mesh.vertices) * scale
    offsets, support = [], []
    for f, pairs in masks.items():
        depth = depths[f]
        active = list(recovery.visible_hands(hands, K, depth.shape, f))
        if not active or not pairs:
            continue
        z = recovery.render_depth(v @ rot[f].T + t[f], mesh.faces, K, depth.shape)
        base = recovery.unproject(z, np.isfinite(z), K)
        if len(base) < 20:
            continue
        tree = cKDTree(np.concatenate([hand[0] for hand in active]))
        ranked = []
        for score, mask in pairs:
            pts = recovery.unproject(depth, mask, K)
            if len(pts) < 20:
                continue
            d = tree.query(pts[::max(1, len(pts) // 2000)])[0]
            distance = np.quantile(d, .02)
            dt = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3)
            proximity = min(np.quantile(dt[pix], .02) / width for _, pix, width in active)
            rank = np.log(score) - min(8., 4. * proximity)
            ranked.append((rank - min(6., distance / .05), distance, rank, np.median(pts, 0)))
        if ranked:
            _, distance, rank, point = max(ranked, key=lambda item: item[0])
            if distance <= .12 and rank > -5.5:
                offsets.append(point - np.median(base, axis=0))
                support.append(distance)

    if not offsets:
        return np.zeros(3)
    shift = np.median(offsets, axis=0)
    dispersion = np.median(np.linalg.norm(np.asarray(offsets) - shift, axis=1))
    if not ((len(offsets) >= 2 and dispersion < .18) or (gap > .20 and min(support) < .065)):
        return np.zeros(3)
    shift = recovery.limit_shift(shift)
    if np.min(rot[:, 2] @ v.T + (t[:, 2] + shift[2])[:, None]) <= .05:
        return np.zeros(3)
    sample = trimesh.sample.sample_surface(mesh, 1024, seed=701)[0] * scale
    before, after = [], []
    for f in np.rint(np.linspace(0, len(t) - 1, 24)).astype(int):
        active = list(recovery.visible_hands(hands, K, next(iter(depths.values())).shape, f))
        if active:
            tree = cKDTree(np.concatenate([h[0] for h in active]))
            xyz = sample @ rot[f].T + t[f]
            before.append(tree.query(xyz)[0].min())
            after.append(tree.query(xyz + shift)[0].min())
    if before and np.quantile(after, .25) < min(.1, np.quantile(before, .25) * .55):
        return shift
    return np.zeros(3)

