# EgoHandWorld — 3D Hand-Object Interaction (HOI) Extension (`feat/object-hoi`)

This module extends **EgoHandWorld** with **zero-GT-intrinsics 3D Object Reconstruction, 6DoF Pose Tracking, Contact-Aware Joint Hand-Object Refinement, and 3D Visualization**:

> **Route 3 (`FoundationPose` + `K_vipe` + `EgoHand`) &rarr; Route 4 Joint (`run_hoi_joint_opt.py`: Contact-Aware, Occlusion-Ordered & Scale-Consistent Refinement)**

---

## 1. Architecture: Route 3 &rarr; Route 4 Joint

```mermaid
flowchart LR
    A["Egocentric Video (.mp4)"] --> B["EgoHandWorld (main)<br/>ViPE → K_vipe, R_c2w, t_c2w<br/>EgoHand → 3D Hands"]
    A --> C["object_hoi/run_sam3_auto.py<br/>Auto SAM 3 Masks + Occlusion Holes"]
    C --> D["Single-View 3D Object Mesh<br/>(SAM 3D Objects, Single Scale s*)"]
    B -->|"K_vipe + Hand Mask"| E["object_hoi/run_foundationpose.py<br/>Route 3: FoundationPose 6DoF Tracking"]
    D --> E
    C --> E
    E --> F["object_hoi/run_hoi_joint_opt.py<br/>Route 4 Joint Refinement:<br/>• Single Global Scale Lock (TSF=0%)<br/>• Hand-Object Ray Alignment<br/>• Unsigned Contact + Hand-Normal Penetration<br/>• Occlusion Depth-Ordering + 2nd-Order Smooth"]
    B --> F
    C --> F
    F --> G["Smooth, Contact-Consistent 6DoF HOI<br/>+ object_hoi/render_hoi.py"]
```

### Key Technical Improvements Over Baseline (*Do As I Do*) & Route 3

1. **Why Baseline (*Do As I Do*) Jitters Severely in Depth ($Z$)**:
   - Single-frame `MoGe` underestimates focal length by `15%–20%`, pulling depth $Z$ closer and inflating scale error (`|1-s| = 18–24%`). Independent per-frame 2D silhouette optimization oscillates along the camera ray (`Jitter = 19–21 mm`).
2. **How Route 3 (`FoundationPose + K_vipe + EgoHand`) Fixes Depth & Scale**:
   - Uses **ViPE (`K_vipe`)** for zero-GT-intrinsics metric raycasting and **FoundationPose** temporal 6DoF tracking on one consistent SAM 3D mesh, cutting `Cam-CD` in half (`37.58 → 15.90 mm` on `n=3`) and cutting jitter in half (`21.21 → 10.64 mm`).
3. **How Route 4 Joint (`run_hoi_joint_opt.py`) Fixes Contact, Occlusion & Residual Jitter**:
   - Inspired by the formulations in **EgoMatrix** (`arXiv:2610.18822`) and **OmniHOI** (`arXiv:2610.10855`) *(implemented from scratch in PyTorch as neither paper has released public code)*:
     - **Single Global Scale Lock (`TSF = 0%`)**: Prevents frame-to-frame object scale flickering.
     - **Joint Hand-Object Ray Alignment**: Anchors objects to ViPE+FoundationPose metric depth while gently refining EgoHand along its camera viewing ray (preserving 100% of finger articulation and 2D alignment) to resolve monocular hand depth bias.
     - **Normal-Free Contact Attraction + Watertight Hand-Normal Penetration**: SAM 3D meshes are non-watertight with `45%–52%` flipped normals; using unsigned log-bounded contact attraction + EgoHand consistent outward normals avoids false penetration explosions on concave bowls/plates/pans.
     - **SAM 3 Occlusion Depth-Ordering (`L_ord`) + 2nd-Order Acceleration Smoothness**: Fixes front-back occlusion flips (e.g., brush handle occluding fingers) and cuts 3D jitter by **-82%**.

---

## 2. Quantitative Benchmarks on TACO (Zero GT Intrinsics)

### 2.1 Full 6-Sequence / 12-Object TACO Benchmark (`eval_hoi_bench.py`)

| Method (`n = 12` objects, Zero GT `K`) | **Cam-CD &darr;** | **F@20mm &uarr;** | **`\|1-s\|` &darr;** | **TSF &darr;** | **`\|ΔZ\|` &darr;** | **3D Jitter &darr;** | **Rot `dR` &darr;** | **Hand-Rel CD &darr;** | **Grasp Float (GFD) &darr;** | **Penetration &darr;** | **Contact F1 &uarr;** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Route 3** (`FP + K_vipe + EgoHand`) | 25.27 mm | 51.1% | 6.9% | 0.0% | 33.2 mm | 10.85 mm | 3.52° | 32.60 mm | 6.62 mm | 5.28 mm | 87.9% |
| **Route 4 Joint** (`+ Contact/Order Opt`) | **24.06 mm** | **52.5%** | **6.9%** | **0.0%** | **31.7 mm** | **1.96 mm (-82%)** | **2.90° (-18%)** | **26.12 mm (-20%)** | **1.21 mm (-82%)** | **4.72 mm (-11%)** | **93.5% (+5.6%)** |

### 2.2 Head-to-Head vs. Baseline (*Do As I Do*) on Matched Subset (`n = 3`: `brush`, `bowl`, `knife`)

| Method (`n = 3`, Zero GT `K`) | **Cam-CD &darr;** | **F@20mm &uarr;** | **`\|1-s\|` &darr;** | **3D Jitter &darr;** | **Hand-Rel CD &darr;** | **Grasp Float (GFD) &darr;** | **Penetration &darr;** | **Contact F1 &uarr;** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline: Do As I Do** (`EgoHand`) | 37.58 mm | 27.4% | 22.4% | 21.21 mm | 70.08 mm | 13.92 mm | 3.78 mm | 77.1% |
| **Route 3** (`FP + K_vipe + EgoHand`) | 15.90 mm | 71.4% | 9.5% | 10.64 mm | 60.83 mm | 13.20 mm | 3.27 mm | 70.6% |
| **Route 4 Joint** (`+ Contact/Order Opt`) | **15.67 mm (-58%)** | **71.6%** | **9.5%** | **1.95 mm (-91%)** | **38.20 mm (-45%)** | **2.77 mm (-80%)** | **3.17 mm** | **92.8%** |

---

## 3. Visual Showcases

<p align="center">
  <img src="../assets/route3_vs_route4_brush_bowl.gif" width="96%" alt="Route 3 vs Route 4 Joint on TACO brush_bowl"/><br/>
  <sub><b>Route 3 vs. Route 4 Joint (<code>brush_bowl</code>)</b>: Fixes hand-behind-handle occlusion flip (<code>Rel-CD 78.8→31.0 mm</code>, <code>GFD 24.2→0.5 mm</code>, <code>CF1 39.6%→97.3%</code>, <code>Jitter 9.96→2.10 mm</code>).</sub>
</p>

<table>
  <tr>
    <td align="center" width="50%">
      <img src="../assets/brush_bowl_cmp_2x2.gif" width="100%" alt="Brush and Bowl all-methods comparison"/><br/>
      <b>TACO <code>brush_bowl</code>: GT vs. Baseline (Do As I Do) vs. Route 3</b>
    </td>
    <td align="center" width="50%">
      <img src="../assets/cut_knife_plate_cmp_2x2.gif" width="100%" alt="Cut Knife Plate all-methods comparison"/><br/>
      <b>TACO <code>cut_knife_plate</code>: GT vs. Baseline (Do As I Do) vs. Route 3</b>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="../assets/benchmark_6seq_bars.png" width="100%" alt="6-sequence TACO benchmark bars"/><br/>
      <b>6-Sequence / 12-Object TACO Benchmark Summary</b>
    </td>
    <td align="center" width="50%">
      <img src="../assets/jitter_and_depth_curves.png" width="100%" alt="Depth Z drift and 3D jitter curves"/><br/>
      <b>Depth ($Z$) Drift & Frame-to-Frame Jitter Curves</b>
    </td>
  </tr>
</table>

---

## 4. Module Layout & Quick Usage

```text
object_hoi/
├── README.md                   # This guide
├── run_sam3_auto.py            # Automated SAM 3 object mask tracking
├── egohand_to_hawor_npz.py     # Converts EgoHandWorld hand outputs into unified hand schema
├── run_foundationpose.py       # Route 3: FoundationPose 6DoF tracking + K_vipe + EgoHand
├── run_hoi_joint_opt.py        # Route 4 Joint: Scene-level contact, occlusion-order & smoothness optimizer
├── render_hoi.py               # General PyTorch3D side-by-side 3D Hand + Object video renderer
├── eval_hoi_bench.py           # M1+M2+M3 evaluator (Scale, Jitter, Rel-CD, GFD, Penetration, Contact F1)
└── eval_taco_obj.py            # Per-object TACO geometry & pose evaluator
```

### Quick Usage Example

```bash
# 1. Convert EgoHandWorld output to unified hand npz
python object_hoi/egohand_to_hawor_npz.py \
  --egohand_color_dir <egohand_color_dir> \
  --output <work_dir>/egohand_hands.npz

# 2. Run automated SAM 3 object mask tracking
python object_hoi/run_sam3_auto.py \
  --video_dir <work_dir> \
  --prompt "<object_prompt>" \
  --output_name <object_name> \
  --gpu 0

# 3. Run Route 3: FoundationPose 6DoF tracking with ViPE intrinsics + EgoHand occlusion
python object_hoi/run_foundationpose.py \
  --work_dir <work_dir> \
  --obj <object_name> \
  --hand_source egohand \
  --init_mode register \
  --hand_npz <work_dir>/egohand_hands.npz \
  --intrinsics_json <vipe_intrinsics.json> \
  --out_json <work_dir>/tracking_<object_name>/fp_vipe_egohand.json \
  --gpu 0

# 4. Run Route 4 Joint: Contact, Occlusion-Order & Temporal Smoothness Refinement
#    (Add --max_hand_ray 0.08 for conservative hand ray shift, or --no_hand_shift for object-only smoothing)
python object_hoi/run_hoi_joint_opt.py \
  --work_dir <work_dir> \
  --obj <object_name> \
  --in_json <work_dir>/tracking_<object_name>/fp_vipe_egohand.json \
  --out_json <work_dir>/tracking_<object_name>/route4_joint_vipe_egohand.json \
  --hand_npz <work_dir>/egohand_hands.npz \
  --out_hand_npz <work_dir>/egohand_hands_route4.npz \
  --intrinsics_json <vipe_intrinsics.json> \
  --gpu 0

# 5. Render side-by-side 3D Hand + Object overlay video
python object_hoi/render_hoi.py \
  --work_dir <work_dir> \
  --obj <object_name> \
  --layout_json <work_dir>/tracking_<object_name>/route4_joint_vipe_egohand.json \
  --hand_npz <work_dir>/egohand_hands_route4.npz \
  --intrinsics_json <vipe_intrinsics.json> \
  --output_mp4 <work_dir>/hoi_vis.mp4 \
  --gpu 0
```

---

## 5. Acknowledgements

This 3D Hand-Object Interaction (HOI) extension builds upon, evaluates against, or draws conceptual inspiration from the following works:
- [FoundationPose](https://github.com/NVlabs/FoundationPose) (CVPR 2024 — unified 6DoF object pose estimation & tracking)
- [SAM 3](https://github.com/facebookresearch/sam3) & [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects) (automated video object segmentation & single-view 3D object reconstruction)
- [Do As I Do](https://github.com/do-as-i-do/do-as-i-do) (reference HOI reconstruction pipeline & baseline)
- [EgoMatrix](https://spikew726.github.io/EgoMatrix/) (`arXiv:2610.18822`) & [OmniHOI](https://hydrofoooil.github.io/OmniHOI/) (`arXiv:2610.10855`) (conceptual inspiration for multi-start ray alignment, occlusion depth-ordering, and contact/penetration refinement; implemented independently in PyTorch)
- [NVIDIA EgoHand](https://github.com/NVlabs/egohand) & [NVIDIA ViPE](https://github.com/nv-tlabs/vipe) (3D egocentric hands & zero-GT-intrinsics metric camera estimation)
- [TACO Dataset](https://taco2024.github.io/) (egocentric bimanual tool-action-object benchmark)
