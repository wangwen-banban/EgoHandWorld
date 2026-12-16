"""CPU regression tests for the object-only contact pass."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

try:
    import numpy as np
    import trimesh
    from PIL import Image
    from object_hoi import contact_solver as solver
    from object_hoi import contact_visual as visual
    from object_hoi import refine_contact as stage
    from object_hoi import sam3_candidates as sam
except ModuleNotFoundError as exc:
    if exc.name not in {"numpy", "PIL", "trimesh", "cv2", "scipy"}:
        raise
    raise unittest.SkipTest(f"Install object_hoi dependencies ({exc.name})") from exc


class ContactTest(unittest.TestCase):
    def test_normal_push_and_conditional_closing(self):
        # Outward normal points towards positive Z on this patch.
        v = np.array([[[0., 0., 0.], [.02, 0., 0.], [0., .02, 0.]]])
        hands = {"left": (np.ones(1, bool), v), "right": (np.zeros(1, bool), v)}
        cloud = solver.hand_clouds(hands, {"left": np.array([[0, 1, 2]])})[0]
        for z, confidence, expected in [(-.005, 0, 1), (.012, 0, 0), (.012, 1, -1)]:
            A, b = solver.local_system(np.array([[0., 0., z]]), cloud, np.zeros(3), confidence)
            self.assertEqual(np.sign(b[2]), expected)
            np.testing.assert_allclose(A, A.T)
            np.testing.assert_array_equal(b[:2], 0.)

    def test_contact_history_does_not_create_invalid_observations(self):
        v = np.array([[[0., 0., 1.], [.02, 0., 1.], [0., .02, 1.]]])
        valid = np.ones(25, bool)
        valid[12] = False
        hands = {"left": (valid, np.repeat(v, len(valid), axis=0)),
                 "right": (np.zeros_like(valid), np.zeros((25, 3, 3)))}
        clouds = solver.hand_clouds(hands, {"left": np.array([[0, 1, 2]])})
        points = np.tile([[0., 0., 1.003]], (25, 1, 1))
        conf = solver.contact_confidence(points, clouds)
        self.assertEqual(conf[12], 0)
        self.assertGreater(conf[11], .9)
        self.assertIsNone(clouds[12])

    def test_large_residual_is_bounded(self):
        mesh = trimesh.creation.box()
        pose = np.tile(np.eye(3), (20, 1, 1)), np.tile([0., 0., 1.], (20, 1)), .08
        obs = [dict(frame=f, residual=np.array([.9, .3, .0]), relative=np.zeros(3),
                    ratio=None, dz=None, overlap=0.) for f in (0, 6, 13)]
        t, scale = visual.visual_anchor(mesh, pose, obs, moved=True)
        np.testing.assert_allclose(np.linalg.norm(t - pose[1], axis=1), .025)
        self.assertEqual(scale, pose[2])

    def test_no_retry_for_previously_corrected_tracks(self):
        recovered = dict(gap_q25_m=.18, translation_m=[.04, 0., 0.])
        result = visual.retry_candidates(None, None, None, None, None, None, recovered)
        np.testing.assert_array_equal(result, 0.)

    def test_cli_preserves_hand_inputs_and_rejects_double_application(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            n = 18
            frames = root / "all_frames"
            frames.mkdir()
            for f in range(n):
                Image.new("RGB", (80, 60)).save(frames / f"{f:06d}.png")
            path = root / "ref_obj_masks_000000" / "box"
            path.mkdir(parents=True)
            mesh = trimesh.creation.box(extents=(.1, .1, .1))
            mesh.export(path / "box.obj")
            K = np.array([[70., 0, 40], [0, 70., 30.], [0, 0, 1.]])
            np.savetxt(root / "K.txt", K)
            (root / "depth.json").write_text(json.dumps(dict(
                K=K.tolist(), rgb_shape=[60, 80], depth_shape=[60, 80], frames=n)))
            info = sam.frame_info(root)[1]
            sam.save_candidates(root / "c.npz", info, (60, 80), {"box": "box"},
                                {("box", f): [] for f in info["indices"]})
            hp = root / "hands.npz"
            hands = {}
            for side in ("right", "left"):
                hands[side + "_vertices"] = np.full((n, 3, 3), np.nan)
                hands[side + "_faces"] = np.array([[0, 1, 2]])
                hands[side + "_valid"] = np.zeros(n, bool)
            np.savez(hp, **hands)
            fp = stage.recovery.hand_digest(hp)
            meta = dict(method="route4_object_only", fixed_hand_sha256=fp, mesh_scale=1.,
                        instance_recovery=dict(translation_m=[0] * 3, keyframes=[], gap_q25_m=None))
            raw = [dict(frame_idx=f, local_to_scene=dict(translation_camera_frame=[.005*(-1)**f, 0., 1.],
                        scale=[1.] * 3, quat_wxyz_camera_frame=[1., 0., 0., 0.])) for f in range(n)]
            src = root / "source.json"
            src.write_text(json.dumps(dict(translation_scale_optimization=meta, objects=raw)))
            out = root / "result.json"

            def args(source, dest):
                return ["--work_dir", folder, "--obj", "box", "--in_json", str(source),
                        "--out_json", str(dest), "--moge2_dir", folder, "--hand_npz", str(hp),
                        "--intrinsics_txt", str(root / "K.txt"), "--candidates", str(root / "c.npz"),
                        "--retry_candidates"]

            with patch.object(stage.recovery, "calibrated_depth", return_value={f: np.ones((60, 80))
                                                                                for f in range(n)}):
                with contextlib.redirect_stdout(io.StringIO()):
                    stage.main(args(src, out))
                with self.assertRaisesRegex(ValueError, "exactly once"):
                    stage.main(args(out, root / "twice.json"))
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    stage.main(args(src, hp))
            self.assertEqual(stage.recovery.hand_digest(hp), fp)
            self.assertEqual(json.loads(src.read_text())["objects"], raw)
            result = json.loads(out.read_text())
            self.assertEqual(result["translation_scale_optimization"]["fixed_hand_sha256"], fp)
            self.assertEqual(len(result["objects"]), n)
            positions = np.array([e["local_to_scene"]["translation_camera_frame"] for e in result["objects"]])
            self.assertLess(np.abs(np.diff(positions[:, 0], n=2)).mean(), .005)
            self.assertTrue(np.isfinite(positions).all())

