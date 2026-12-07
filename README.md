# EgoHandWorld

<p align="center">
  <b>Egocentric Monocular Video &rarr; Metric 3D Hand Motion in World Coordinates</b>
</p>

<p align="center">
  <a href="https://github.com/wangwen-banban/EgoHandWorld/stargazers"><img src="https://img.shields.io/github/stars/wangwen-banban/EgoHandWorld?style=social" alt="GitHub Stars"></a>
  <img src="https://img.shields.io/badge/Python-3.10%20%7C%203.12-blue" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.1%20%7C%202.6-ee4c2c" alt="PyTorch">
  <img src="https://img.shields.io/badge/Camera-NVIDIA%20ViPE-76b900" alt="ViPE">
  <img src="https://img.shields.io/badge/Hand-NVIDIA%20EgoHand-76b900" alt="EgoHand">
</p>

**EgoHandWorld** is an end-to-end pipeline and web visualization platform that reconstructs **metric 3D bimanual hand trajectories in world coordinates** from a single **egocentric RGB video** — **without requiring ground-truth camera intrinsics** and **without hallucinating hands on hand-free scenes**.

### Key Highlights
- **Zero-GT-Intrinsics Metric Camera Tracking**: Uses **NVIDIA ViPE** (`pose_only`) by default to jointly estimate camera focal length (`0.4%–2.6%` error on EgoDex) and metric camera trajectory (`R_c2w, t_c2w`) without depending on hand masks.
- **High-Accuracy 3D Hand Reconstruction**: Pairs ViPE with **NVIDIA EgoHand** (per-frame SOMA-Hand in camera coordinates), reducing world-aligned joint error (**WA-MPJPE**) to **17.7 mm** on EgoDex — **35% lower than HaWoR (CVPR 2025)** and **70% lower than StableHand**, even without GT intrinsics.
- **Zero False Positives on Hand-Free Videos**: Re-verifies every EgoHand tracked box with raw RT-DETR detection confidence (`score_thr / max_gap / min_frames`), completely eliminating hallucinated hands (`150/150 → 0/0` on outdoor hand-free clips).
- **3D Hand-Object Interaction (HOI) & Object Visualization** ([`feat/object-hoi`](https://github.com/wangwen-banban/EgoHandWorld/tree/feat/object-hoi)): Extends the pipeline to 6DoF object tracking & joint hand-object 3D visualization (**Route 3 `FoundationPose` + `K_vipe` + `EgoHand`**), cutting 3D Chamfer error by **53%** and 3D jitter by **51%** vs. *Do As I Do*.
- **Modular & Resumable Engineering**: 4 decoupled subprocess stages with isolated Python environments, `manifest.json` checkpointing, multi-GPU batch scheduling, and an interactive **Web 2D/3D Visualizer**.

---

## 1. Framework & Architecture

EgoHandWorld decouples **hand pose estimation** and **camera trajectory estimation** into independent, specialized stages, then lifts camera-space 3D hand joints into a unified metric world coordinate system (defined by the frame-0 camera pose in OpenCV convention: `+x` right, `+y` down, `+z` forward, in meters).

```mermaid
flowchart LR
    A["Egocentric Video (.mp4)<br/>(+ Optional K.json)"] --> B["Stage 1: preprocess.py<br/>30 fps normalize & K check"]
    B --> C["Stage 2: vipe_camera.py (Default)<br/>NVIDIA ViPE pose_only<br/>GeoCalib + BA + MoGe-2 Metric Scale"]
    B --> D["Stage 3: egohand_infer.py<br/>NVIDIA EgoHand (SOMA-Hand)<br/>+ Raw RT-DETR Score Re-check"]
    C -->|"K, R_c2w, t_c2w (m)"| E["Stage 4: lift_world.py<br/>Valid-Frame Filtering<br/>SOMA-25 → 21 Joints<br/>p_world = R_c2w · p_cam + t_c2w"]
    D -->|"p_cam, hand_scores.npz"| E
    E --> F["result.npz & summary.json<br/>+ Web 2D/3D Visualizer"]
```

| Stage | Module | Isolated Env | What It Does |
| :--- | :--- | :--- | :--- |
| **1. Preprocess** | `processors/preprocess.py` | `hawor` | Re-encodes input video to uniform 30 fps; parses optional user-provided intrinsics (`fx, fy, cx, cy` or EgoHand `PINHOLE`). |
| **2. Camera Trajectory** | `processors/vipe_camera.py` *(default)*<br>`processors/hawor_camera.py` *(optional)* | `vipe`<br>`hawor` | **ViPE** jointly optimizes focal length + metric camera pose without hand masks. Can optionally switch to HaWoR masked DROID-SLAM + Metric3D (`camera_backend: hawor`, requires GT intrinsics). |
| **3. Hand Reconstruction** | `processors/egohand_infer.py` | `egohand` | Runs official NVIDIA EgoHand (`bfloat16`, perspective cropping) and re-scores every emitted bounding box using the raw RT-DETR detector (`hand_scores.npz`). |
| **4. World Lifting & Filtering** | `processors/lift_world.py` | `hawor` | Filters false-positive tracks (`score_thr=0.5`, `max_gap=5`, `min_frames=10`), maps SOMA-25 to 21 OpenPose/MANO joints, lifts to world coordinates via `p_world = R_c2w · p_cam + t_c2w`, and writes `result.npz` + `summary.json`. |

---

## 2. Benchmark & Quantitative Results

Evaluated on 4 diverse **EgoDex** egocentric manipulation clips (5 s, 150 frames @ 30 fps each, 7 visible hands total) against Apple Vision Pro ARKit ground truth (`W-MPJPE`, `WA-MPJPE`, `PA-MPJPE` in **mm**, lower is better &darr;).

### 2.1 Comparison with Existing SOTA Methods (EgoDex, mm &darr;)

| Method | Needs GT Intrinsics? | `add-remove-lid` (L / R)<br>WA / PA | `dominoes` (L / R)<br>WA / PA | `drawer` (R)<br>WA / PA | `pour` (L / R)<br>WA / PA | **Mean WA-MPJPE &darr;** | **Mean PA-MPJPE &darr;** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **StableHand** | Yes | 99.6 / 95.8 &nbsp;\|&nbsp; 19.1 / 22.3 | 46.8 / 61.4 &nbsp;\|&nbsp; 14.0 / 16.9 | 40.5 &nbsp;\|&nbsp; 29.8 | 38.1 / 36.0 &nbsp;\|&nbsp; 17.4 / 20.3 | 59.7 mm | 20.0 mm |
| **WiLoR + VGGT** | Yes | 88.6 / 90.5 &nbsp;\|&nbsp; 11.9 / 12.3 | 37.9 / 47.8 &nbsp;\|&nbsp; 10.5 / 10.4 | 24.9 &nbsp;\|&nbsp; 11.0 | 29.2 / 27.1 &nbsp;\|&nbsp; 9.0 / 11.6 | 49.4 mm | 11.0 mm |
| **HaWoR** *(CVPR 2025)* | Yes | 40.7 / 31.9 &nbsp;\|&nbsp; 10.9 / 13.1 | 22.8 / 29.8 &nbsp;\|&nbsp; 9.7 / 11.5 | 24.6 &nbsp;\|&nbsp; 10.1 | 16.9 / 25.3 &nbsp;\|&nbsp; 9.5 / 10.0 | 27.4 mm | 10.7 mm |
| **EgoHand + HaWoR SLAM** | Yes | 26.4 / 24.0 &nbsp;\|&nbsp; 10.4 / 10.7 | 17.4 / 20.3 &nbsp;\|&nbsp; 6.9 / 8.1 | 15.9 &nbsp;\|&nbsp; 9.9 | 9.9 / 13.5 &nbsp;\|&nbsp; 8.3 / 7.6 | 18.2 mm | **8.8 mm** |
| **EgoHandWorld (Ours, GT K)** | Yes | 25 / 22 &nbsp;\|&nbsp; 11 / 11 | 18 / 20 &nbsp;\|&nbsp; 7 / 8 | 17 &nbsp;\|&nbsp; 10 | 10 / 13 &nbsp;\|&nbsp; 9 / 8 | 17.9 mm | 9.1 mm |
| **EgoHandWorld (Ours, Blind / No GT K)** | **No** | **25 / 22** &nbsp;\|&nbsp; 11 / 11 | **18 / 19** &nbsp;\|&nbsp; 7 / 8 | **17** &nbsp;\|&nbsp; 10 | **10 / 13** &nbsp;\|&nbsp; 9 / 8 | **17.7 mm** | 9.1 mm |

> **Takeaway**: **EgoHandWorld** without any ground-truth camera intrinsics achieves **17.7 mm WA-MPJPE** — matching GT-calibrated performance while reducing world-aligned error by **35% vs. HaWoR** and **70% vs. StableHand**.

### 2.2 Blind Camera Intrinsics Accuracy (No GT `K`, GT `fx = 736.6 px`)

Accurate focal length is critical because both monocular hand depth and metric SLAM scale amplify focal errors:

| Sequence | GT `fx` | UniDepth `fx` | **ViPE `fx` (Ours)** | WA-MPJPE (UniDepth) | **WA-MPJPE (ViPE, Ours)** | WA-MPJPE (GT `K`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `add-remove-lid-10` | 736.6 | 1288.5 *(+74.9%)* | **741.0 *(+0.6%)*** | 101 / 106 mm | **25 / 22 mm** | 25 / 22 mm |
| `arrange-topple-dominoes-1` | 736.6 | 1062.6 *(+44.3%)* | **751.1 *(+2.0%)*** | 27 / 21 mm | **18 / 19 mm** | 18 / 20 mm |
| `furniture-bench-drawer-38` | 736.6 | 942.5 *(+28.0%)* | **739.5 *(+0.4%)*** | 17 mm | **17 mm** | 17 mm |
| `pour-12` | 736.6 | 1338.3 *(+81.7%)* | **755.4 *(+2.6%)*** | 14 / 18 mm | **10 / 13 mm** | 10 / 13 mm |

### 2.3 Hand-Free False-Positive Rejection

EgoHand's built-in tracker starts tracks at `0.15` confidence and interpolates across all gaps, causing `150/150` false-positive frames on videos with **no hands**. Re-verifying with raw RT-DETR scores (`score_thr=0.5`, real hands `p10 ≥ 0.76` vs. hand-free `max ≤ 0.44`) fixes this cleanly:

| Video | Hands (L / R) | Raw EgoHand Output | Detector Confirmed | **EgoHandWorld Valid Frames** |
| :--- | :---: | :---: | :---: | :---: |
| Outdoor Street (**No Hands**) | L / R | 150 / 150 *(100% FP)* | 0 / 0 | **0 / 0** *(0% FP)* |
| `furniture-bench-drawer-38` (Right Only) | L / R | 0 / 150 | 0 / 149 | **0 / 150** |
| `add-remove-lid-10` (Both Hands) | L / R | 150 / 150 | 150 / 147 | **150 / 150** |
| `dominoes-1` & `pour-12` (Both Hands) | L / R | 150 / 150 | 150 / 150 | **150 / 150** |

---

## 3. Case Showcases

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/case-pour.gif" width="100%" alt="Pouring water showcase"/><br/>
      <b>Pour Water (Bimanual)</b><br/>
      <sub>EgoDex · Smooth bimanual interaction (WA-MPJPE: 10 / 13 mm)</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/case-lid.gif" width="100%" alt="Open/Close lid without GT intrinsics"/><br/>
      <b>Open & Close Lid (Zero GT Intrinsics)</b><br/>
      <sub>ViPE estimated <code>fx=741</code> vs. GT <code>737</code> (WA-MPJPE: 25 / 22 mm)</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/case-dominoes.gif" width="100%" alt="Arrange and topple dominoes showcase"/><br/>
      <b>Arrange & Topple Dominoes (Fast Motion)</b><br/>
      <sub>EgoDex · Rapid camera & finger articulation (PA-MPJPE: 7 / 8 mm)</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/case-street.gif" width="100%" alt="Outdoor hand-free video false positive rejection"/><br/>
      <b>Outdoor Courtyard (Hand-Free Video)</b><br/>
      <sub>ViPE tracks camera smoothly; RT-DETR filter rejects 100% of false-positive hands (<code>0/0</code>)</sub>
    </td>
  </tr>
</table>

---

## 3.5 3D Object Reconstruction, Contact Refinement & Visualization (`object_hoi/`)

In addition to bimanual hand reconstruction, **EgoHandWorld** also supports **zero-GT-intrinsics 3D Object 6DoF Tracking, Contact-Aware Joint Hand-Object Refinement, and 3D Visualization** under [`object_hoi/`](object_hoi/README.md) (also mirrored on [`feat/object-hoi`](https://github.com/wangwen-banban/EgoHandWorld/tree/feat/object-hoi)).

### Best Pipeline: Route 3 (`FoundationPose + K_vipe + EgoHand`) &rarr; Route 4 Joint (`run_hoi_joint_opt.py`)

Evaluated across **all 6 TACO sequences / 12 objects** (zero GT intrinsics, `object_hoi/eval_hoi_bench.py`):

| Method (`n = 12` objects, Zero GT `K`) | **Cam-CD &darr;** | **F@20mm &uarr;** | **`\|1-s\|` &darr;** | **3D Jitter &darr;** | **Hand-Rel CD &darr;** | **Grasp Float (GFD) &darr;** | **Penetration &darr;** | **Contact F1 &uarr;** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Route 3** (`FP + K_vipe + EgoHand`) | 25.27 mm | 51.1% | 6.9% | 10.85 mm | 32.60 mm | 6.62 mm | 5.28 mm | 87.9% |
| **Route 4 Joint** (`+ Contact/Depth-Order Opt`) | **24.06 mm** | **52.5%** | **6.9%** | **1.96 mm (-82%)** | **26.12 mm (-20%)** | **1.21 mm (-82%)** | **4.72 mm (-11%)** | **93.5% (+5.6%)** |

On the matched **Do As I Do** baseline subset (`n = 3`: `brush`, `bowl`, `knife`):
- **Do As I Do (`EgoHand`)**: `Cam-CD 37.58 mm`, `F@20 27.4%`, `|1-s| 22.4%`, `3D Jitter 21.21 mm`, `Rel-CD 70.08 mm`, `GFD 13.92 mm`, `Contact F1 77.1%`
- **Ours — Route 4 Joint (`+ Contact/Depth-Order Opt`)**: **`Cam-CD 15.67 mm (-58%)`**, **`F@20 71.6%`**, **`|1-s| 9.5%`**, **`3D Jitter 1.95 mm (-91%)`**, **`Rel-CD 38.20 mm (-45%)`**, **`GFD 2.77 mm (-80%)`**, **`Pen 3.17 mm`**, **`Contact F1 92.8%`**

> **Why does *Do As I Do* jitter, and how do Route 3 & Route 4 fix it?**
> 1. *Do As I Do*'s primary bottleneck is **inaccurate depth ($Z$) prediction**: single-frame `MoGe` underestimates focal length by `15%–20%` (pulling depth $Z$ closer and inflating scale error), and per-frame 2D silhouette optimization oscillates along the camera ray (`21.21 mm` jitter).
> 2. **Route 3** replaces `K_moge` with **ViPE (`K_vipe`)** and per-frame `Fast-SAM3D` with **FoundationPose** temporal 6DoF tracking.
> 3. **Route 4 Joint (`object_hoi/run_hoi_joint_opt.py`)** locks one global scale (`TSF = 0%`) and adds scene-level **joint hand-object ray alignment + normal-free unsigned contact attraction + watertight hand-normal penetration repulsion + SAM 3 occlusion depth-ordering (`L_ord`) + 2nd-order temporal smoothness**, cutting both 3D jitter and grasp floating distance by **>80%** while simultaneously reducing penetration.

<p align="center">
  <img src="assets/route3_vs_route4_brush_bowl.gif" width="92%" alt="Route 3 vs Route 4 Joint Hand-Object Contact Visualization"/><br/>
  <sub><b>Route 3 vs. Route 4 Joint (<code>brush_bowl</code>)</b>: Corrects hand-behind-handle occlusion flip (<code>Rel-CD 78.8→31.0 mm</code>, <code>GFD 24.2→0.5 mm</code>, <code>Contact F1 39.6%→97.3%</code>, <code>Jitter 9.96→2.10 mm</code>). See <a href="object_hoi/README.md"><code>object_hoi/README.md</code></a> for full instructions and benchmarks.</sub>
</p>

---

## 4. Repository Structure

```text
EgoHandWorld/
├── assets/                   # Showcase GIFs for documentation
├── configs/
│   └── default.yaml          # Paths, camera_backend (vipe|hawor), ViPE/EgoHand & validity thresholds
├── processors/               # 4 decoupled pipeline stages
│   ├── common.py             # Config loader, manifest helpers, shared utilities
│   ├── preprocess.py         # 30 fps normalization & optional intrinsics parser
│   ├── vipe_camera.py        # [Default] NVIDIA ViPE pose_only camera + intrinsics estimator
│   ├── hawor_camera.py       # [Optional] HaWoR masked DROID-SLAM + Metric3D backend
│   ├── egohand_infer.py      # NVIDIA EgoHand inference + raw RT-DETR score re-verification
│   └── lift_world.py         # Valid-frame filtering, SOMA-25→21 mapping, camera→world lifting
├── tools/                    # CLI entrypoints
│   ├── run_video.py          # Single-video end-to-end runner (resumable via manifest.json)
│   ├── launch_batch.py       # Multi-GPU batch scheduler (waits for min_free_mb per GPU)
│   └── eval_egodex.py        # EgoDex & hand-free regression benchmark script
├── web/                      # Built-in Web 2D/3D visualization platform
│   ├── app.py                # Flask + Gunicorn web server
│   ├── worker.py             # SQLite-backed background task runner
│   ├── render.py             # Generates 2D overlay.mp4 & Three.js web.json
│   ├── manage.py             # Service control: start | stop | restart | status
│   ├── import_case.py        # Import a completed run as a homepage demo case
│   ├── public_tunnel.sh      # Optional Cloudflare Quick Tunnel launcher
│   ├── static/               # CSS + Three.js 3D world viewer (viewer.js)
│   └── templates/            # HTML templates
├── scripts/                  # Environment setup, dependency lockfiles & weight scripts
│   ├── setup_envs.sh         # Builds hawor & egohand uv virtualenvs
│   ├── setup_vipe.sh         # Clones & builds ViPE uv virtualenv
│   ├── fetch_weights.sh      # Downloads required model checkpoints
│   ├── link_weights.sh       # Symlinks checkpoints into repository paths
│   └── freeze_{hawor,egohand,vipe,web}.txt
└── third_party/              # Vendored upstream dependencies (egohand, hawor, chumpy)
```

---

## 5. Quick Start

### 5.1 Environment & Weights Setup

1. Update the root paths (`data_root`, `python.*`, `vipe.*`) in `configs/default.yaml` and the top variables (`B`, `P`, `SRC`) in `scripts/*.sh` to match your machine.
2. Build the isolated environments and fetch checkpoints:

```bash
bash scripts/setup_envs.sh      # Build hawor & egohand environments (uv)
bash scripts/setup_vipe.sh      # Clone nv-tlabs/vipe & build vipe environment
bash scripts/fetch_weights.sh   # Download EgoHand, HaWoR, Metric3D, MANO checkpoints
bash scripts/link_weights.sh    # Create symlinks inside the repo

# Optional: Web UI environment
uv venv /path/to/envs/web --python 3.12
uv pip install --python /path/to/envs/web/bin/python -r scripts/freeze_web.txt
```

### 5.2 Single-Video Inference

```bash
PY=/path/to/envs/hawor/bin/python

# Blind mode (no intrinsics needed — ViPE estimates K and metric camera trajectory automatically)
$PY tools/run_video.py --video /abs/path/to/video.mp4 --gpu 0

# With known intrinsics (JSON with fx, fy, cx, cy or EgoHand PINHOLE format)
$PY tools/run_video.py --video /abs/path/to/video.mp4 --intrinsics /abs/path/to/K.json --gpu 0 --run_dir /path/to/work/exp01
```

### 5.3 Multi-GPU Batch Processing

Create `videos.txt` with one `/abs/video.mp4 [optional /abs/K.json]` per line:

```bash
$PY tools/launch_batch.py --list videos.txt --run_dir /path/to/work/batch_001 --gpus 0,1,2,3
```

### 5.4 Web Visualization Platform

```bash
/path/to/envs/web/bin/python web/manage.py start   # start | stop | restart | status
# Open http://127.0.0.1:5100 (or forward via SSH: ssh -N -L 15100:127.0.0.1:5100 <host>)
```

---

## 6. Output Format (`result.npz`)

Each run writes `<run_dir>/<video_id>/result.npz` and `summary.json`. World coordinates use the **frame-0 camera coordinate frame** (OpenCV: `+x` right, `+y` down, `+z` forward, in meters).

| Field | Shape | Description |
| :--- | :--- | :--- |
| `fps`, `K`, `image_size` | scalar / `(3, 3)` / `(2,)` | Normalized FPS (30), camera intrinsics used (given or ViPE), image `(W, H)` |
| `R_c2w`, `t_c2w` | `(T, 3, 3)`, `(T, 3)` | Per-frame camera-to-world rotation and metric translation (m) |
| `{left,right}_valid` | `(T,)` bool | Valid hand mask after RT-DETR score re-verification |
| `{left,right}_det_score` | `(T,)` | Highest raw detector confidence matched to the hand box |
| `{left,right}_joints_world` | `(T, 21, 3)` | World-space 21 joints (OpenPose/MANO order, meters; `NaN` if invalid) |
| `{left,right}_joints_world_soma25` | `(T, 25, 3)` | World-space SOMA-Hand 25 joints (`NaN` if invalid) |
| `{left,right}_joints_cam` | `(T, 21, 3)` | Camera-space 21 joints (`NaN` if invalid) |
| `{left,right}_soma_*` | — | Raw EgoHand SOMA parameters (`hand_poses`, `identity_coeffs`, `global_scale`, `scale_params`, `cam_t`, `kp2d_presence`, `bbox_cxcys`) |

---

## 7. Acknowledgements

This project builds upon the following open-source works and benchmarks — please refer to their respective repositories and licenses:
- [NVIDIA EgoHand](https://github.com/NVlabs/egohand) (3D egocentric hand reconstruction)
- [NVIDIA ViPE](https://github.com/nv-tlabs/vipe) (zero-GT-intrinsics metric camera pose & intrinsics estimation)
- [HaWoR](https://github.com/ThunderVVV/HaWoR) (optional SLAM camera backend & reference pipeline)
- [FoundationPose](https://github.com/NVlabs/FoundationPose) (`feat/object-hoi` — unified 6DoF object pose estimation & tracking)
- [SAM 3](https://github.com/facebookresearch/sam3) & [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects) (`feat/object-hoi` — automated object segmentation & single-view 3D object mesh reconstruction)
- [Do As I Do](https://github.com/do-as-i-do/do-as-i-do) (`object_hoi/` — reference HOI reconstruction pipeline & baseline)
- [EgoMatrix](https://spikew726.github.io/EgoMatrix/) (`arXiv:2610.18822`) & [OmniHOI](https://hydrofoooil.github.io/OmniHOI/) (`arXiv:2610.10855`) (`object_hoi/run_hoi_joint_opt.py` — conceptual inspiration for ray alignment, occlusion depth-ordering, and contact/penetration refinement; implemented independently in PyTorch)
- [TACO Dataset](https://taco2024.github.io/) (`object_hoi/` — egocentric bimanual hand-object manipulation benchmark)

---

## ⭐ Support

If you find **EgoHandWorld** helpful for your research or engineering projects, please consider giving us a **⭐ Star** on GitHub — it really helps! Issues and pull requests are warmly welcomed.
