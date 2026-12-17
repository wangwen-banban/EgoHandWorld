"""Test the hand-guided object recovery stage on CPU, without checkpoints or GT."""
from contextlib import redirect_stderr, redirect_stdout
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
    from object_hoi import recover_object as recovery, sam3_candidates as sam
    from object_hoi.depth_raster import render_depth
except ModuleNotFoundError as exc:
    if exc.name not in {"numpy", "PIL", "scipy", "cv2", "trimesh"}:
        raise
    raise unittest.SkipTest(f"Install object_hoi dependencies ({exc.name})") from exc


class TestGeometry(unittest.TestCase):
    def test_raster_depth_and_visibility(self):
        v = np.array([[1., 1., 1.], [30., 2., 2.], [1., 15., 1.]])
        faces = np.array([[0, 1, 2]])
        z = render_depth(v, faces, np.eye(3), (18, 20))
        self.assertAlmostEqual(z[1, 8], 4 / 3, places=6)
        self.assertTrue(np.isinf(z[17, 19]))
        # The front surface wins irrespective of winding and submission order.
        v = np.vstack([v, v * 0.5, -v])
        faces = np.array([[0, 1, 2], [5, 4, 3], [6, 7, 8], [1, 1, 1]])
        a = render_depth(v, faces, np.eye(3), (18, 20))
        b = render_depth(v, faces[::-1], np.eye(3), (18, 20))
        np.testing.assert_equal(a, b)
        self.assertAlmostEqual(a[1, 8], 2 / 3, places=6)

    def test_reranking_and_metric_depth_gate(self):
        mask = np.zeros((40, 60), bool)
        mask[15:25, 1:11] = True
        other = np.fliplr(mask)
        uv = (np.full(200, 20), np.full(200, 55))
        active = [(np.zeros((200, 3)), uv, 30)]
        self.assertIs(recovery.choose_mask([(.99, mask), (.20, other)], active), other)
        K = np.array([[50., 0., 30.], [0., 50., 20.], [0., 0., 1.]])
        hand = {"right": (np.ones(1, bool), np.tile([.5, 0., 1.], (1, 220, 1)))}
        mesh = trimesh.creation.box(extents=(.2, .2, .2))
        # On the same ray but 1 m farther than the hand.
        delta, anchors, status = recovery.estimate_shift(
            mesh.vertices, mesh.faces, np.eye(3)[None], np.array([[0., 0., 1.]]), hand, K,
            {0: [(.95, other)]}, {0: np.full(mask.shape, 2.)})
        self.assertEqual((anchors, status), ([], "no_supported_frame"))
        np.testing.assert_array_equal(delta, 0.)

    def test_presence_and_short_video(self):
        pts = np.zeros((4, 3))
        r = np.tile(np.eye(3), (20, 1, 1))
        t = np.tile([0., 0., 1.], (20, 1))
        vertices = np.tile(t[:, None, :], (1, 10, 1))
        for count, expected in [(0, "insufficient_valid_hands"), (19, "insufficient_valid_hands"),
                                (20, "within_range")]:
            hands = {"left": (np.arange(20) < count, vertices)}
            self.assertEqual(recovery.check_distance(pts, r, t, hands)[1], expected)
        self.assertAlmostEqual(np.linalg.norm(recovery.limit_shift(np.array([3., 4., 0.]))), .75)

    def test_manifest_has_both_object_prompts(self):
        root = Path(sam.__file__).parent
        prompts = json.loads((root / "taco166_prompts.json").read_text())
        manifest = json.loads((root / "taco166.json").read_text())
        self.assertEqual(len(prompts), 166)
        for uid, _, _, pairs in manifest:
            self.assertEqual(list(prompts[uid]), [name for name, _ in pairs])
            self.assertTrue(all(v.strip() for v in prompts[uid].values()))


class TestRecoveryCLI(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        height, width, count = 60, 101, 24
        frames = root / "all_frames"
        frames.mkdir()
        for f in range(count):
            Image.new("RGB", (width, height), (f, 0, 0)).save(frames / f"{f:06d}.png")
        _, self.info = sam.frame_info(root)
        self.shape = height, width
        self.K = np.array([[80., 0., 50.], [0., 80., 30.], [0., 0., 1.]])
        np.savetxt(root / "K.txt", self.K)
        (root / "depth.json").write_text(json.dumps(dict(
            frames=count, rgb_shape=self.shape, depth_shape=self.shape, K=self.K.tolist())))
        folder = root / "ref_obj_masks_000000" / "box"
        folder.mkdir(parents=True)
        trimesh.creation.box(extents=(.15, .15, .15)).export(folder / "box.obj")
        self.hp = root / "hand.npz"
        np.savez(self.hp, right_valid=np.ones(count, bool),
                 right_vertices=np.tile([.35, 0., 1.], (count, 240, 1)),
                 left_valid=np.zeros(count, bool), left_vertices=np.full((count, 240, 3), np.nan))
        self.fp = recovery.hand_digest(self.hp)
        poses = [dict(frame_idx=i, local_to_scene=dict(scale=[1.] * 3,
                 translation_camera_frame=[-.25, 0., 1.], quat_wxyz_camera_frame=[1., 0., 0., 0.]))
                 for i in range(count)]
        self.base = dict(objects=poses, translation_scale_optimization=dict(
            method="route4_object_only", fixed_hand_sha256=self.fp, mesh_scale=1.0))
        (root / "before.json").write_text(json.dumps(self.base))
        self.output = root / "after.json"
        self.args = ["--work_dir", str(root), "--obj", "box", "--hand_npz", str(self.hp),
                     "--in_json", str(root / "before.json"), "--moge2_dir", str(root),
                     "--intrinsics_txt", str(root / "K.txt"), "--candidates", str(root / "cam.npz"),
                     "--out_json", str(self.output)]

    def cache(self, empty=False):
        target = np.zeros(self.shape, dtype=bool)
        target[25:36, 73:84] = True
        predictions = {("box", f): [] if empty else [(.96, np.fliplr(target)), (.32, target)]
                       for f in self.info["indices"]}
        sam.save_candidates(self.root / "cam.npz", self.info, self.shape, {"box": "box"}, predictions)

    def test_camera_translation_only(self):
        self.cache()
        depth = {i: np.ones(self.shape) for i in self.info["indices"]}
        with patch.object(recovery, "calibrated_depth", return_value=depth), redirect_stdout(io.StringIO()):
            recovery.main(self.args)
        result = json.loads(self.output.read_text())
        diag = result["translation_scale_optimization"].pop("instance_recovery")
        self.assertEqual(diag["status"], "corrected")
        self.assertEqual(diag["keyframes"], [0, 8, 16])
        self.assertGreater(diag["translation_m"][0], .5)
        for src, dst in zip(self.base["objects"], result["objects"]):
            a = src["local_to_scene"].pop("translation_camera_frame")
            b = dst["local_to_scene"].pop("translation_camera_frame")
            np.testing.assert_allclose(np.array(b) - a, diag["translation_m"])
        self.assertEqual(self.base, result)
        self.assertEqual(recovery.hand_digest(self.hp), self.fp)
        with self.assertRaisesRegex(ValueError, "fresh"):
            recovery.load_track(json.loads(self.output.read_text()), self.fp, 24)

    def test_no_candidates_preserves_track(self):
        self.cache(empty=True)
        with patch.object(recovery, "calibrated_depth") as fn, redirect_stdout(io.StringIO()):
            recovery.main(self.args)
            fn.assert_not_called()
        result = json.loads(self.output.read_text())
        self.assertEqual(result["translation_scale_optimization"].pop("instance_recovery")["status"],
                         "no_candidate")
        self.assertEqual(result, self.base)

    def test_rejects_mixed_inputs(self):
        self.cache()
        np.savetxt(self.root / "K.txt", self.K * 2)
        with self.assertRaisesRegex(ValueError, "intrinsics"):
            recovery.main(self.args)
        np.savetxt(self.root / "K.txt", self.K)
        Image.new("RGB", (101, 60), "green").save(self.root / "all_frames" / "000008.png")
        with self.assertRaisesRegex(ValueError, "Candidate RGB"):
            recovery.main(self.args)
        np.savez(self.hp, wrong=np.ones(1))
        with self.assertRaisesRegex(ValueError, "EgoHandWorld"):
            recovery.main(self.args)
        self.assertFalse(self.output.exists())

    def test_output_cannot_replace_input(self):
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            recovery.main(self.args[:-1] + [str(self.hp)])
        self.assertEqual(recovery.hand_digest(self.hp), self.fp)

