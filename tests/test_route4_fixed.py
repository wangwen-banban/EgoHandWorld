"""CPU regression tests for Route 4's object-only contract."""
import json
import io
import sys
import tempfile
from contextlib import redirect_stderr
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "object_hoi"))
from fixed_hands import check_hand_input, hand_digest

try:
    import numpy as np
    import torch
    import trimesh
    from PIL import Image
    import run_hoi_joint_opt as route4
    from egohand_to_hawor_npz import convert
except ModuleNotFoundError as exc:
    if exc.name not in {"numpy", "torch", "trimesh", "PIL", "cv2", "scipy"}:
        raise
    raise unittest.SkipTest(f"Install the object_hoi dependencies ({exc.name})") from exc


class FixedHandsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        frames = root / "all_frames"
        frames.mkdir()
        np.save(frames / "000000_intrinsics.npy", [[300., 0, 64], [0, 300., 64], [0, 0, 1.]])
        n = 9
        hand = trimesh.creation.icosphere(subdivisions=2, radius=.025)
        data = {"extra_metadata": np.array(["unchanged"])}
        for side, offset in (("left", -.035), ("right", .035)):
            valid = np.ones(n, dtype=bool)
            valid[4] = False
            vertices = np.tile(hand.vertices + [offset, 0, .52], (n, 1, 1))
            vertices[~valid] = np.nan
            data[side + "_vertices"] = vertices
            data[side + "_joints"] = vertices[:, :21].copy()
            data[side + "_faces"] = hand.faces
            data[side + "_valid"] = valid
        self.hands = root / "original.npz"
        np.savez_compressed(self.hands, **data)
        self.before = self.hands.read_bytes()
        self.args = ["--work_dir", str(root), "--hand_npz", str(self.hands), "--iters", "12"]
        self.out = root / "out"
        for i in range(n):
            Image.new("RGB", (128, 128)).save(frames / f"{i:06d}.png")
            m = root / "video_segmentation" / "masks" / f"frame_{i:06d}_masks"
            m.mkdir(parents=True)
            mask = Image.new("L", (128, 128))
            mask.paste(255, (40, 40, 88, 88))
            mask.save(m / "cup.png")
        for name in ("cup", "box"):
            model = root / "ref_obj_masks_000000" / name
            model.mkdir(parents=True)
            trimesh.creation.box(extents=[.05, .05, .05]).export(str(model / f"{name}.obj"))
            records = [{"frame_idx": i, "local_to_scene": {
                "translation_camera_frame": [0., 0., .60 + (.02 * (-1)**i if name == "box" else 0.)],
                "quat_wxyz_camera_frame": [1., 0., 0., 0.],
                "scale": [1., 1., 1.],
            }} for i in range(n)]
            inp = root / f"{name}.json"
            inp.write_text(json.dumps({"objects": records, "translation_scale_optimization": {
                "mesh_scale": 1., "hand_source": "egohand"}}))
            self.args += ["--obj", name, "--in_json", str(inp), "--out_json", str(self.out / inp.name)]

    def run_opt(self, *extras):
        with patch.object(torch.cuda, "is_available", return_value=False):
            route4.main([*self.args, *extras])
        self.assertEqual(self.hands.read_bytes(), self.before)
        for name in ("cup.json", "box.json"):
            layout = json.loads((self.out / name).read_text())
            info = layout["translation_scale_optimization"]
            self.assertEqual(info["method"], "route4_object_only")
            self.assertEqual(info["fixed_hand_sha256"], hand_digest(self.hands))
            self.assertEqual(info["hand_source"], "egohand")
            check_hand_input(layout, self.hands)
            with self.assertRaises(ValueError):
                check_hand_input(layout, self.root / name)
            self.assertEqual(len(layout["objects"]), 9)
            for entry in layout["objects"]:
                pose = entry["local_to_scene"]
                self.assertEqual(pose["scale"], [info["mesh_scale"]] * 3)
                self.assertTrue(np.isfinite(pose["translation_camera_frame"]).all())
            self.assertNotEqual(layout["objects"], json.loads((self.root / name).read_text())["objects"])

    def test_egohandworld_validity_is_preserved(self):
        soma, world = {}, {}
        for side in ("left", "right"):
            soma[f"{side}_vert_ids"] = np.arange(3)
            soma[f"{side}_triangles"] = [[0, 1, 2]]
            np.savez(self.root / f"{side}_results.npz", frame_names=["0", "1"],
                     joints=np.zeros((2, 25, 3)), vertices=np.zeros((2, 3, 3)),
                     cam_t=np.ones((2, 3)))
            world[f"{side}_valid"] = [True, False]
            world[f"{side}_joints_cam"] = np.ones((2, 21, 3))
        soma_path = self.root / "soma.npz"
        world_path = self.root / "result.npz"
        out = self.root / "converted.npz"
        np.savez(soma_path, **soma)
        np.savez(world_path, **world)
        convert(self.root, out, soma_path=soma_path, world_result=world_path)
        with np.load(out) as result:
            np.testing.assert_array_equal(result["left_valid"], [True, False])
        world["right_joints_cam"][0] += .01
        np.savez(world_path, **world)
        with self.assertRaisesRegex(ValueError, "camera-space joints"):
            convert(self.root, out, soma_path=soma_path, world_result=world_path)

    def test_objects_move_but_hands_are_read_only(self):
        self.run_opt()
        self.assertEqual(list(self.root.rglob("*.npz")), [self.hands])

        def depth(name):
            objects = json.loads((self.out / name).read_text())["objects"]
            return np.array([v["local_to_scene"]["translation_camera_frame"][2] for v in objects])

        # Stationary cup moves toward the fixed hands, jittery maskless box smooths.
        self.assertLess(depth("cup.json").mean(), .60)
        self.assertLess(np.abs(np.diff(depth("box.json"), n=2)).mean(), .08)

    def test_legacy_output_is_exact_copy(self):
        copy = self.out / "copy.npz"
        with self.assertWarnsRegex(UserWarning, "ignored"):
            self.run_opt("--out_hand_npz", str(copy), "--max_hand_ray", "0.25")
        self.assertEqual(copy.read_bytes(), self.before)

    def test_invalid_frames_stay_excluded(self):
        fixed = route4.load_fixed_hands(self.hands, 9, torch.device("cpu"))
        for hd in fixed.values():
            self.assertFalse(hd["verts_sub"].requires_grad)
            self.assertFalse(hd["valid_np"][4])
        self.run_opt("--no_hand_shift", "--out_hand_npz", str(self.hands))

    def test_different_route3_hands_rejected_before_optimization(self):
        layout_file = self.root / "cup.json"
        layout = json.loads(layout_file.read_text())
        layout["translation_scale_optimization"]["fixed_hand_sha256"] = "0" * 64
        layout_file.write_text(json.dumps(layout))
        with patch.object(torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(ValueError, "original EgoHandWorld"):
                route4.main(self.args)
        self.assertFalse(self.out.exists())

    def test_alias_cannot_overwrite_hand_archive(self):
        alias = self.root / "alias.json"
        alias.symlink_to(self.hands)
        self.args[self.args.index("--out_json") + 1] = str(alias)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            route4.parse_args(self.args)
        self.assertEqual(self.hands.read_bytes(), self.before)


if __name__ == "__main__":
    unittest.main()
