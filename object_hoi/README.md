# EgoHandWorld — object tracking and refinement

## 1. Fixed hands, two object stages

```mermaid
flowchart LR
    V["Egocentric RGB"] --> H["EgoHandWorld: ViPE intrinsics + hand meshes"]
    V --> M["SAM 3 masks, SAM 3D mesh, MoGe pointmaps"]
    H --> F["Route 3: FoundationPose"]
    M --> F
    F --> R["Route 4: object pose and one scale per object"]
    H -->|fixed| R
    M -->|masks| R
    H -->|same NPZ| E["Render / evaluate"]
    R -->|object JSON| E
```

Route 4 keeps the existing `run_hoi_joint_opt.py` entry point. It reads hand vertices, faces and validity as observations. The only trainable parameters belong to the objects. Each object has independent rotation, ray and translation corrections, plus a single scale shared across the clip. The objective uses Route 3 reprojection and metric anchors, temporal smoothing, and contact and depth-order cues on candidate frames with valid hands. The contact heuristic can be wrong, particularly when an occluded hand is close in the image but far in depth.

Use the same `--hand_npz` as Route 3. The default writes only object layout JSON. For old commands, `--no_hand_shift` is redundant, `--max_hand_ray` is ignored with a warning and `--out_hand_npz` creates an unmodified byte copy if a distinct path is given. New Route 3 and Route 4 layouts record the hand archive SHA-256. Refinement, rendering and evaluation check that fingerprint if present. Legacy Route 3 layouts have no fingerprint, so keep their original hand archive.

## 2. How to compare on TACO

Set `SOMA_HAND_PATH` to your SOMAHand.npz for conversion, `MANO_DIR` to the licensed MANO model directory and `TACO_BASE` to your TACO root for evaluation. Use `--work_base` or `TACO_WORK_BASE` for the output tree. Keep the hand NPZ, sampling seeds and frame set fixed. The evaluator records the hand file hash and a hash of frame IDs and GT contact flags. Check both across methods before comparing wrist, contact or relative errors. The 15 mm contact threshold and the nearest-hand-normal penetration test are geometric proxies. Temporal differences measure motion magnitude and can decrease with over-smoothing.

```bash
# Run once per layout. The default is the original six scenes.
# Set TACO_BASE to the GT root. Use --manifest object_hoi/taco_extra.json
# to score the six additional scenes in their own work directory.
python object_hoi/eval_hoi_bench.py --work_base "$WORK" \
  --layout_name layout_route4_object_only.json \
  --hand_name egohand_vipe/all_hand_meshes_egohand_vipe.npz \
  --out_json scores_route4.json
```

Each manifest row lists the short name, sequence directory, TACO sequence path and object name / GT key pairs. Missing layouts are skipped and must be excluded from **all** compared methods on a matched subset. Use the same hand archive on both runs. Historical Route 4 Joint metrics and `assets/route3_vs_route4_brush_bowl.gif` use shifted hands and cannot represent this version.

## 3. Route 3 and earlier baselines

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
├── fixed_hands.py              # Hand NPZ identity checks
├── moge2_depth.py              # Optional ViPE MoGe-2 inference and hand calibration
├── taco166.json                # Video IDs and object keys for the paired comparison
├── run_foundationpose.py       # Route 3 tracking with ViPE intrinsics and EgoHand
├── run_hoi_joint_opt.py        # Route 4: object-only contact, occlusion-order and temporal refinement
├── render_hoi.py               # General PyTorch3D side-by-side 3D Hand + Object video renderer
├── eval_hoi_bench.py           # M1+M2+M3 evaluator (Scale, Jitter, Rel-CD, GFD, Penetration, Contact F1)
└── eval_taco_obj.py            # Per-object TACO geometry & pose evaluator
```

### Quick Usage Example

Assumes the external model environments and weights are installed. Before tracking, prepare the extracted frames, MoGe pointmaps and intrinsics, hand masks and reference SAM 3D object mesh/layout expected by `run_foundationpose.py`. Segmentation alone does not create those inputs.

```bash
# 1. Convert EgoHandWorld output to unified hand npz
python object_hoi/egohand_to_hawor_npz.py \
  --egohand_color_dir <video_dir>/egohand/<video_id> \
  --world_result <video_dir>/result.npz \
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
  --intrinsics_txt <vipe_K.txt> \
  --out_json <work_dir>/tracking_<object_name>/layout_fp_vipe_egohand.json \
  --gpu 0

# 4. Refine only the object. Reuse the original hand NPZ in step 5.
python object_hoi/run_hoi_joint_opt.py \
  --work_dir <work_dir> \
  --obj <object_name> \
  --in_json <work_dir>/tracking_<object_name>/layout_fp_vipe_egohand.json \
  --out_json <work_dir>/tracking_<object_name>/layout_route4_object_only.json \
  --hand_npz <work_dir>/egohand_hands.npz \
  --intrinsics_txt <vipe_K.txt> \
  --gpu 0

# 5. Render side-by-side 3D Hand + Object overlay video
python object_hoi/render_hoi.py \
  --work_dir <work_dir> \
  --obj <object_name> \
  --layout_json <work_dir>/tracking_<object_name>/layout_route4_object_only.json \
  --hand_npz <work_dir>/egohand_hands.npz \
  --intrinsics_txt <vipe_K.txt> \
  --output_mp4 <work_dir>/hoi_vis.mp4 \
  --gpu 0
```

---

## MoGe-2 with fixed-hand scale calibration

This optional depth experiment reuses a Route 3 mesh and its global scale. Keep the same RGB frame sequence, intrinsics, instance masks, camera-space hand NPZ and object mesh for the two runs. The MoGe-2 path re-registers the object from frame zero. It takes no pose initialization from the scale layout.

For the paired setup, set `WORK` to the video directory, `HANDS` to the original camera-space NPZ, `K` to the same ViPE matrix text file used at Route 3, `OBJ` to the object name, and `MOGE2_CHECKPOINT` to the local model file. Set `FP_ROOT` and `DAID_SCRIPTS` to your FoundationPose checkout and Do As I Do reconstruction scripts directory.

Run the depth export once per video in the [ViPE](https://github.com/nv-tlabs/vipe) environment with its vendored MoGe-2 implementation importable and the [MoGe-2 ViT-L checkpoint](https://huggingface.co/Ruicheng/moge-2-vitl) available. Use an empty directory and the original 3×3 ViPE intrinsic matrix in pixel units.

```bash
python object_hoi/moge2_depth.py --video "$WORK/color.mp4" \
  --intrinsics_txt "$K" --checkpoint "$MOGE2_CHECKPOINT" --output "$WORK/moge2"
```

In the FoundationPose environment, run the tracker for each object. Use the original decoded RGB frames under `all_frames/000000.png`, `all_frames/000001.png`, etc. The scale layout must contain the SHA-256 fingerprint of the same EgoHandWorld NPZ. The right-hand masks must be at input resolution under `video_segmentation/masks/frame_XXXXXX_masks/right_hand_0.png`. The experiment creates these masks by projecting the valid right-hand mesh with the original K, rounding projected vertices to the nearest pixel and filling every projected triangle. Omit masks on invalid frames. Supply the same tracker resolution as the export. The default maximum side is 960 pixels.

```bash
python object_hoi/run_foundationpose.py --work_dir "$WORK" --obj "$OBJ" \
  --hand_source egohand --hand_npz "$HANDS" --intrinsics_txt "$K" \
  --scale_layout "$WORK/tracking_$OBJ/layout_fp_vipe_egohand.json" \
  --moge2_dir "$WORK/moge2" --out_json "$WORK/tracking_$OBJ/moge2_r3.json"
# Run the last step in the refinement environment. For two objects pass
# both --obj / --in_json / --out_json triples to the same process.
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 python object_hoi/run_hoi_joint_opt.py --work_dir "$WORK" --obj "$OBJ" \
  --hand_npz "$HANDS" --intrinsics_txt "$K" \
  --in_json "$WORK/tracking_$OBJ/moge2_r3.json" \
  --out_json "$WORK/tracking_$OBJ/moge2_r4.json"
```

The export stores unsigned 16-bit camera Z in millimetres, with zero reserved for missing values. Tracking estimates the hand-to-depth scale on up to 300 rays per frame and smooths it over 11 frames. Missing anchors fall back to the clip median. Without any usable anchors the fallback is 1. Check `anchor_frames` before interpreting the output. Rendering and scoring must use the original `$HANDS` for both runs.

<!-- paired-166 -->
## Paired TACO depth experiment

The [sample manifest](taco166.json) lists the 166 videos for which the earlier pipeline had complete object and hand inputs. Of 255 originally attempted videos, 89 failed upstream. This is a matched reconstruction study on available sequences from multiple splits, including training videos. It does not measure official TACO test-set performance. The first 151 entries were held out of depth-model selection. The last 15 were used for selection and reuse the prior tracks.

The comparison fixes the camera intrinsics, EgoHandWorld hand archive, object masks, initial mesh scale, mesh, and frame set. Both pipelines use a right-hand scale anchor. The new one predicts depth with ViPE's MoGe-2 ViT-L implementation at 1,800 tokens and re-registers both objects from frame zero. The DAID column uses only the Do As I Do translation postprocessor on the old Route 3 output. The full Do As I Do pipeline was evaluated separately in a historical three-object comparison.

Both runs used the same object-only optimization code. The archived Route 4 baseline ran on GPU. Refinement of the 151 additional videos ran on CPU. The 15 selection videos reused their earlier tracks. The Route 3 comparison measures the depth change before this potential source of numerical differences.

Camera-space Chamfer distance (Cam-CD, mm, lower is better) averages bidirectional nearest surface distances in camera coordinates. We average the two objects in each clip and give every video equal weight. The three delta columns compare replacing depth at Route 3, applying Route 4 to the new tracks, and replacing depth across the full Route 4 pipeline.

| Videos | n | Old R3 | R3 + DAID post | Old R4 | New R3 | New R4 | Δ R3 | New R4 − new R3 | Δ R4 | Improved R4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 166 | 227.04 | 221.82 | 224.51 | 162.48 | 161.81 | -64.56 | -0.68 | -62.70 | 126 |
| Validation | 151 | 229.58 | 224.49 | 227.29 | 165.54 | 164.78 | -64.04 | -0.75 | -62.51 | 112 |
| Selection | 15 | 201.54 | 194.94 | 196.49 | 131.78 | 131.86 | -69.76 | +0.08 | -64.64 | 14 |

The full-sample 95% paired bootstrap interval for Δ R4 is [-80.61, -46.65] mm across 5,000 video resamples. The median change is -22.86 mm. The intervals describe uncertainty within this selected sample.

For the 165 videos with measurements for both objects, visible-object depth MAE changed from 110.29 to 87.85 mm. The reference is rendered from TACO camera, object and hand annotations. We exclude a two-pixel silhouette margin at 960 × 540 and require at least 100 shared valid pixels per object-frame. This compares estimated axial depth against rendered geometry, so annotation errors and occlusions matter.

The annotated meshes of both objects in 20231010_183 transform behind the camera in all 190 frames under the evaluation convention. We could not determine the cause. We kept the clip in the primary Cam-CD comparison and omitted it from the depth MAE calculation because it has no visible reference surface. Restricting Cam-CD to the other 165 videos changes the comparison to 217.36 versus 154.40 mm (Δ −62.95 mm). Of the 122 videos where depth MAE decreased, 113 also had lower Cam-CD.

Most of the Cam-CD improvement appeared at the depth replacement stage. Refining the new tracks further reduced mean Cam-CD by 0.68 mm and the translation second difference from 20.64 to 2.94 mm/frame². Compared with the old Route 4, penetration and motion magnitude increased. The per-frame rotation rose from 3.20 to 3.48 degrees.

| Other paired metrics, n = 166 videos | Old R4 | New R4 | Change |
| --- | ---: | ---: | ---: |
| Absolute center Z error (mm ↓) | 197.17 | 133.38 | -63.80 |
| F-score at 20 mm (% ↑) | 22.00 | 25.65 | +3.66 |
| Absolute scale error (% ↓) | 13.07 | 13.09 | +0.01 |
| Mean rotation per frame (°) | 3.20 | 3.48 | +0.28 |
| Mean second difference of translation (mm/frame²) | 2.81 | 2.94 | +0.12 |
| Wrist-relative CD (mm ↓) | 169.15 | 130.64 | -38.51 |
| Contact F1 at 15 mm (% ↑) | 76.03 | 76.95 | +0.91 |
| Penetration proxy (mm ↓) | 3.14 | 4.28 | +1.14 |
| Wrist error (mm ↓) | 108.85 | 108.85 | +0.00 |

Changes in percentage metrics are in percentage points. All differences use unrounded values. Smooth trajectories may still be inaccurate. Distance-based contact and nearest-hand normal tests are proxies for physical interaction. We verified the same hand NPZ and ground-truth contact frames across all five methods. Scores vary with reconstruction inputs and GPU kernels.

Use the [evaluation command](#2-how-to-compare-on-taco) with `--manifest object_hoi/taco166.json` and one subdirectory per video ID under the work root. Provide matching masks, camera, hand and mesh inputs. The manifest contains public sequence identifiers and annotation keys only. Check that 332 object rows are present and match on video ID, object name, frame count, hand digest and ground-truth contact digest before reporting the aggregate.

## 5. Acknowledgements

This 3D Hand-Object Interaction (HOI) extension builds upon, evaluates against, or draws conceptual inspiration from the following works:
- [FoundationPose](https://github.com/NVlabs/FoundationPose) (CVPR 2024 — unified 6DoF object pose estimation & tracking)
- [SAM 3](https://github.com/facebookresearch/sam3) & [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects) (automated video object segmentation & single-view 3D object reconstruction)
- [Do As I Do](https://github.com/do-as-i-do/do-as-i-do) (reference HOI reconstruction pipeline & baseline)
- [EgoMatrix](https://spikew726.github.io/EgoMatrix/) (`arXiv:2610.18822`) & [OmniHOI](https://hydrofoooil.github.io/OmniHOI/) (`arXiv:2610.10855`) (conceptual inspiration for occlusion depth-ordering, and contact/penetration refinement; implemented independently in PyTorch)
- [NVIDIA EgoHand](https://github.com/NVlabs/egohand) & [NVIDIA ViPE](https://github.com/nv-tlabs/vipe) (3D egocentric hands & zero-GT-intrinsics metric camera estimation)
- [TACO Dataset](https://taco2024.github.io/) (egocentric bimanual tool-action-object benchmark)
