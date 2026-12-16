"""CPU contact refinement in camera coordinates (metres), with immutable hands."""
import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import bsr_matrix, diags, eye, kron
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree


def hand_clouds(hands, faces):
    """Area-weighted outward normals and spatial indexes for valid observations."""
    count = len(next(iter(hands.values()))[0])
    clouds = []
    for frame in range(count):
        vertices, normals = [], []
        for side in ("left", "right"):
            valid, sequence = hands[side]
            if not valid[frame]:
                continue
            h = sequence[frame].astype(float)
            f = faces[side]
            if f.ndim != 2 or f.shape[1] != 3 or not len(f) or f.min() < 0 or f.max() >= len(h):
                raise ValueError(f"Invalid {side} hand topology")
            tri = h[f]
            area = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            n = np.stack([sum(np.bincount(i, weights=w, minlength=len(h)) for i in f.T)
                          for w in area.T], axis=1)
            n /= np.maximum(1e-10, np.linalg.norm(n, axis=1, keepdims=True))
            vertices.append(h)
            normals.append(n)
        if not vertices:
            clouds.append(None)
            continue
        v = np.concatenate(vertices)
        clouds.append((v, np.concatenate(normals), cKDTree(v)))
    return clouds


def contact_confidence(surface, clouds):
    """Retain short gaps next to sustained contacts. Never fill invalid hand frames."""
    gaps = np.full(len(clouds), .12)
    for i, cloud in enumerate(clouds):
        if cloud is not None:
            d = cloud[2].query(surface[i], distance_upper_bound=.12)[0]
            gaps[i] = min(.12, d.min())
    near = np.clip((.018 - gaps) / .009, 0, 1)
    history = gaussian_filter1d(near, 3., mode="nearest")
    bridge = np.clip((history - .30) / .38, 0, 1) * np.clip((.060 - gaps) / .03, 0, 1)
    return np.maximum(near, bridge)


def local_system(surface, cloud, offset, confidence):
    """Build a 3x3 normal equation for the frame's translation relative to its anchor."""
    vertices, normals, tree = cloud
    dist, idx = tree.query(surface, distance_upper_bound=.080)
    keep = np.isfinite(dist)
    if not keep.any():
        return None
    d = dist[keep]
    vec = surface[keep] - vertices[idx[keep]]
    n = normals[idx[keep]]
    signed = (vec * n).sum(axis=1)
    A = np.zeros((3, 3))
    b = np.zeros(3)

    def add(directions, target, weights):
        A[:] += directions.T @ (directions * weights[:, None])
        b[:] += directions.T @ (weights * target)

    # Refresh the local half-spaces each iteration. Deep matches get less
    # weight near the range where finger and palm normals become ambiguous.
    inside = (signed < -.0005) & (d < .033)
    if inside.any():
        depth = -signed[inside]
        weights = (depth + .0003)**1.4 * np.clip((.033 - d[inside]) / .010, 0, 1)
        weights *= 4.5 / max(weights.sum(), 1e-12)
        add(n[inside], np.minimum(.014, depth + .0003), weights)

    # Only pull exterior points while a supported gap is open.
    outside = np.flatnonzero(signed >= 0)
    if confidence > 0 and d.min() > .0025 and len(outside):
        closest = outside[np.argsort(d[outside])[:8]]
        weights = np.exp(-(d[closest] - d[closest[0]]) / .003)
        weights *= 6. * confidence / weights.sum()
        direction = vec[closest] / np.maximum(d[closest, None], 1e-8)
        add(direction, -np.clip(d[closest] - .0018, 0, .016), weights)
    return A, b + A @ offset


def refine_poses(mesh, clouds, reference, anchor, scale):
    """Smooth orientations, then solve six damped translation updates.

    reference is the incoming (rotation, translation, scale) before visual
    calibration. anchor and scale include the bounded visual correction.
    """
    rot, trans, initial_scale = reference
    count = len(trans)
    if count < 3:
        return rot.copy(), trans.copy()
    u, _, vh = np.linalg.svd(gaussian_filter1d(rot, 2., axis=0, mode="nearest"))
    u[:, :, 2] *= np.linalg.det(u @ vh)[:, None]
    rotation = u @ vh

    points = trimesh.sample.sample_surface(mesh, 1536, seed=908)[0] * scale
    local = points[None] @ rotation.transpose(0, 2, 1)
    original = points[None] * (initial_scale / scale) @ rot.transpose(0, 2, 1) + trans[:, None]
    confidence = contact_confidence(original, clouds)
    D = diags([1., -2., 1.], [0, 1, 2], shape=(count - 2, count), format="csr")
    prior = eye(count, format="csr") + 23. * (D.T @ D)
    smooth = kron(prior, eye(3), format="csr")
    current = spsolve(prior.tocsc(), anchor)
    for _ in range(6):
        blocks = np.zeros((count, 3, 3))
        rhs = anchor.copy()
        for i, cloud in enumerate(clouds):
            if cloud is None:
                continue
            eq = local_system(local[i] + current[i], cloud, current[i] - anchor[i], confidence[i])
            if eq is not None:
                blocks[i] = eq[0]
                rhs[i] += eq[1]
        contact = bsr_matrix((blocks, np.arange(count), np.arange(count + 1)),
                             shape=(3 * count, 3 * count))
        residual = (rhs - anchor) + anchor - prior @ anchor
        step = spsolve((smooth + contact).tocsc(), residual.ravel()).reshape(count, 3)
        step *= np.minimum(1., .028 / np.maximum(np.linalg.norm(step, axis=1, keepdims=True), 1e-9))
        current = .55 * (anchor + step) + .45 * current
    if not np.isfinite(current).all():
        raise ValueError("Non-finite refined trajectory")
    return rotation, current

