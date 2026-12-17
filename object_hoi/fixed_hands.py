"""Bind object layouts to the exact hand archive used during refinement."""
import hashlib


def hand_digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_hand_input(layout, path):
    """Legacy layouts have no digest. Object-only rendering can omit hands."""
    expected = layout.get("translation_scale_optimization", {}).get("fixed_hand_sha256")
    if expected and path and hand_digest(path) != expected:
        raise ValueError(f"{path}: use the original EgoHandWorld NPZ recorded for this object layout")
