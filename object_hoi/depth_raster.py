"""Perspective-correct Z buffer on integer pixel centers. No GPU or extension required."""
import numpy as np


def render_depth(vertices, faces, K, shape):
    height, width = shape
    zbuf = np.full(shape, np.inf, np.float32)
    z = vertices[:, 2]
    # Skip triangles crossing the near plane, as in the TACO evaluation renderer.
    faces = faces[(z[faces] >= 1e-3).all(axis=1)]
    safe_z = np.maximum(1e-3, z)
    xy = vertices[:, :2] * np.diag(K)[:2] / safe_z[:, None] + K[:2, 2]
    triangles = xy[faces]
    lo = np.ceil(np.maximum(triangles.min(axis=1), [0, 0]))
    hi = np.floor(np.minimum(triangles.max(axis=1), [width - 1, height - 1]))
    visible = (hi >= lo).all(axis=1)
    if not visible.any():
        return zbuf

    # Enumerate only pixels in each triangle's clipped bounding box. Split the
    # flattened work list so even a single full-screen triangle has bounded cost.
    a, b, c = triangles[visible].transpose(1, 0, 2)
    bx, by = (b - a).T
    cx, cy = (c - a).T
    det = bx * cy - by * cx
    inv_z = 1.0 / z[faces[visible]]
    origin = lo[visible].astype(np.int64)
    sizes = hi[visible].astype(np.int64) - origin + 1
    ends = sizes.prod(axis=1).cumsum()
    starts = ends - sizes.prod(axis=1)
    batch = 131072
    for start in range(0, ends[-1], batch):
        pixels = np.arange(start, min(ends[-1], start + batch))
        idx = ends.searchsorted(pixels, side="right")
        keep = np.abs(det[idx]) >= 1e-10
        idx = idx[keep]
        dy, dx = np.divmod(pixels[keep] - starts[idx], sizes[idx, 0])
        x, y = origin[idx, 0] + dx, origin[idx, 1] + dy
        dx, dy = x - a[idx, 0], y - a[idx, 1]
        u = (dx * cy[idx] - dy * cx[idx]) / det[idx]
        v = (bx[idx] * dy - by[idx] * dx) / det[idx]
        w = 1.0 - u - v
        inside = (u >= -1e-7) & (v >= -1e-7) & (w >= -1e-7)
        iz = w * inv_z[idx, 0] + u * inv_z[idx, 1] + v * inv_z[idx, 2]
        np.minimum.at(zbuf, (y[inside], x[inside]), 1.0 / iz[inside])
    return zbuf

