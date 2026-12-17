"""Check depth PNG encoding and the immutable hand-to-depth calibration."""
import json
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    import cv2
except ModuleNotFoundError as exc:
    if exc.name not in {"numpy", "cv2"}:
        raise
    raise unittest.SkipTest(f"Install the depth dependencies ({exc.name})") from exc

from object_hoi.moge2_depth import calibrate, encode_depth


class TestPointmapCalibration(unittest.TestCase):
    def setUp(self):
        import runpy
        import sys
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        try:
            import torch
            import trimesh
            from PIL import Image
            from scipy.spatial.transform import Rotation
        except ModuleNotFoundError as exc:
            self.skipTest(str(exc))

        self.rays = Mock(side_effect=lambda v, *a, **kw: (
            np.tile(v[0], (10, 1)), np.arange(10), np.zeros(10, dtype=int)))
        fp = SimpleNamespace(FoundationPose=object, ScorePredictor=object,
                             PoseRefinePredictor=object, set_seed=lambda seed: None, dr=None)
        deps = {"estimater": fp, "optimize_translation_scale": SimpleNamespace(
            raycast_first_hits=self.rays)}
        script = Path(__file__).resolve().parents[1] / "object_hoi" / "run_foundationpose.py"
        with patch.dict(sys.modules, deps), patch.object(sys, "path", [str(script.parent), *sys.path]):
            self.calibrate = runpy.run_path(str(script))["compute_hand_pointmap_k"]

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for i in range(3):
            folder = self.root / f"frame_{i:06d}_masks"
            folder.mkdir()
            cv2.imwrite(str(folder / "right_hand_0.png"), np.full((10, 10), 255, np.uint8))
        self.points = np.ones((3, 10, 10, 3), dtype=np.float32)
        vertices = np.zeros((3, 3, 3))
        vertices[:, :, 2] = np.array([2., .6, .6])[:, None]
        self.hand = dict(right_vertices=vertices, right_faces=np.array([[0, 1, 2]]),
                         right_valid=np.array([False, True, True]))

    def test_invalid_first_frame_uses_valid_median_despite_mask(self):
        scales, initial = self.calibrate(self.points, np.eye(3), self.hand, "right", self.root, 10, 10)
        self.assertEqual(self.rays.call_count, 2)
        np.testing.assert_allclose(scales, .6)
        self.assertAlmostEqual(initial, .6, places=6)
        self.hand["right_valid"][:] = False
        scales, initial = self.calibrate(self.points, np.eye(3), self.hand, "right", self.root, 10, 10)
        np.testing.assert_array_equal(scales, np.ones(3))
        self.assertEqual(initial, 1.)
        self.assertEqual(self.rays.call_count, 2)

    def test_mismatched_timeline_is_rejected(self):
        for field in ("right_vertices", "right_valid"):
            bad = dict(self.hand)
            bad[field] = bad[field][:2]
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "align"):
                self.calibrate(self.points, np.eye(3), bad, "right", self.root, 10, 10)
        self.rays.assert_not_called()

    def test_missing_validity_only_allowed_for_legacy_inputs(self):
        del self.hand["right_valid"]
        args = self.points, np.eye(3), self.hand, "right", self.root, 10, 10
        with self.assertRaisesRegex(ValueError, "right_valid"):
            self.calibrate(*args, require_valid=True)
        scales, initial = self.calibrate(*args)
        np.testing.assert_allclose(scales, [2., .6, .6])
        self.assertEqual(initial, 2.)


class TestDepthCalibration(unittest.TestCase):
    def test_invalid_depth_is_zero(self):
        vals = np.array([np.nan, -1., np.inf, .1, .321, 4.99, 5.])
        np.testing.assert_array_equal(encode_depth(vals), [0, 0, 0, 0, 321, 4990, 0])

    def test_ray_scale_and_missing_observations(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            K = np.eye(3)
            info = dict(frames=2, rgb_shape=[12, 16], depth_shape=[6, 8], K=K.tolist())
            (root / "depth.json").write_text(json.dumps(info))
            for t in range(2):
                mm = np.full((6, 8), 900, dtype=np.uint16)
                mm[0, 0] = 0
                cv2.imwrite(str(root / f"{t:06d}.png"), mm)
                folder = root / f"frame_{t:06d}_masks"
                folder.mkdir()
                cv2.imwrite(str(folder / "right_hand_0.png"), np.full((12, 16), 255, np.uint8))
            hand = {"right_vertices": np.zeros((2, 3, 3)), "right_faces": np.array([[0, 1, 2]]),
                    "right_valid": np.array([True, False])}
            before = {k: v.copy() for k, v in hand.items()}
            calls = []

            def hits(*args, **kwargs):
                calls.append(1)
                return np.full((16, 3), .6), np.arange(16), np.full(16, 4)

            def run(k):
                return calibrate(root, hand, root, k, 2, (12, 16), (6, 8), hits)

            z, count = run(K)
            self.assertEqual((len(calls), count), (1, 1))
            for frame in z:
                self.assertAlmostEqual(frame[3, 4], .6, places=5)
                self.assertEqual(frame[0, 0], 0)
            for k in hand:
                np.testing.assert_array_equal(hand[k], before[k])
            hand["right_valid"][:] = False
            z, count = run(K)
            self.assertEqual(count, 0)
            self.assertAlmostEqual(z[1][3, 4], .9, places=5)
            with self.assertRaises(ValueError):
                run(K * 2)


    def test_fixed_scale_tracking_path(self):
        """Run the CLI with a stub GPU backend, exercising the real depth and RGB path."""
        import hashlib
        import runpy
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch
        try:
            import torch
            import trimesh
            from PIL import Image
            from scipy.spatial.transform import Rotation
        except ModuleNotFoundError as exc:
            self.skipTest(str(exc))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            depth = root / "raw"
            depth.mkdir()
            frames = root / "all_frames"
            frames.mkdir()
            K = np.array([[20., 0, 8], [0, 20., 6], [0, 0, 1]])
            np.savetxt(root / "K.txt", K)
            (depth / "depth.json").write_text(json.dumps(dict(
                frames=2, rgb_shape=[12, 16], depth_shape=[6, 8], K=K.tolist())))
            obj = root / "ref_obj_masks_000000" / "box"
            obj.mkdir(parents=True)
            trimesh.creation.box().export(str(obj / "box.obj"))
            for i in range(2):
                name = f"{i:06d}.png"
                mask = root / "video_segmentation" / "masks" / f"frame_{i:06d}_masks"
                mask.mkdir(parents=True)
                cv2.imwrite(str(mask / "right_hand_0.png"), np.full((12, 16), 255, np.uint8))
                cv2.imwrite(str(mask / "box.png"), np.full((12, 16), 255, np.uint8))
                cv2.imwrite(str(depth / name), np.full((6, 8), 900, np.uint16))
                Image.new("RGB", (16, 12), (25, 16, 9)).save(frames / name)
            hands = root / "hands.npz"
            np.savez(hands, right_vertices=np.zeros((2, 3, 3)), right_faces=np.array([[0, 1, 2]]),
                     right_valid=np.ones(2, dtype=bool))
            fingerprint = hashlib.sha256(hands.read_bytes()).hexdigest()
            layout = root / "old.json"
            cfg = dict(mesh_scale=.42, hand_source="egohand", fixed_hand_sha256=fingerprint)
            # Omit the original poses to catch accidental reuse as initialization.
            layout.write_text(json.dumps(dict(translation_scale_optimization=cfg,
                                              objects=[dict(frame_idx=i) for i in range(2)])))
            out = root / "new.json"
            calls = []

            def track(**inputs):
                calls.append(inputs)
                return np.eye(4, dtype=np.float32)

            def estimator(**params):
                np.testing.assert_allclose(params["mesh"].extents, [.42] * 3)
                return SimpleNamespace(register=track, track_one=track)

            def hits(*args, **kw):
                return np.full((16, 3), .6), np.arange(16), np.full(16, 4)

            fp = SimpleNamespace(FoundationPose=estimator, ScorePredictor=object,
                                 PoseRefinePredictor=object, set_seed=lambda i: None,
                                 dr=SimpleNamespace(RasterizeCudaContext=object))
            deps = {"estimater": fp, "optimize_translation_scale": SimpleNamespace(raycast_first_hits=hits)}
            cmd = Path(__file__).resolve().parents[1] / "object_hoi" / "run_foundationpose.py"
            argv = [str(cmd), "--work_dir", tmp, "--obj", "box", "--hand_source", "egohand",
                    "--hand_npz", str(hands), "--intrinsics_txt", str(root / "K.txt"),
                    "--scale_layout", str(layout), "--moge2_dir", str(depth), "--max_side", "8",
                    "--out_json", str(out)]
            with patch.dict(sys.modules, deps), patch.object(sys, "path", [str(cmd.parent), *sys.path]), \
                    patch.object(sys, "argv", argv):
                runpy.run_path(str(cmd), run_name="__main__")
                self.assertEqual([c["iteration"] for c in calls], [5, 3])
                self.assertIn("ob_mask", calls[0])
                self.assertNotIn("ob_mask", calls[1])
                for c in calls:
                    np.testing.assert_allclose(c["depth"], .6)
                    np.testing.assert_allclose(c["K"][:2], K[:2] * .5)
                    np.testing.assert_array_equal(c["rgb"][0, 0], [25, 16, 9])
                meta = json.loads(out.read_text())["translation_scale_optimization"]
                self.assertEqual(meta["fixed_hand_sha256"], fingerprint)
                self.assertEqual(meta["mesh_scale"], .42)
                self.assertEqual(meta["anchor_frames"], 2)
                self.assertEqual(hashlib.sha256(hands.read_bytes()).hexdigest(), fingerprint)
                original = json.loads(layout.read_text())
                original["translation_scale_optimization"]["fixed_hand_sha256"] = "0" * 64
                layout.write_text(json.dumps(original))
                with self.assertRaisesRegex(ValueError, "original EgoHandWorld"):
                    runpy.run_path(str(cmd), run_name="__main__")

