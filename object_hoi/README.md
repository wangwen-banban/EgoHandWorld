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
├── sam3_candidates.py          # Per-video SAM 3 image proposals
├── recover_object.py           # Optional hand-guided instance recovery
├── refine_contact.py           # Optional fixed-hand contact refinement
├── contact_visual.py           # Depth, silhouette and retry constraints
├── contact_solver.py           # Sparse temporal translation solver
├── depth_raster.py             # CPU object Z buffer
├── taco166_prompts.json        # Text prompts used for instance recovery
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

## Hand-guided instance recovery

This optional step follows [object-only Route 4](#1-fixed-hands-two-object-stages). It targets clips in which the tracker followed a different instance of the requested object. It keeps both hands, the camera, mesh, scale and rotations fixed. The only allowed change is a constant translation in camera coordinates over the whole track. Keep the input layout for comparison.

### Running recovery

Start with the same `WORK`, `HANDS`, `K`, MoGe-2 raw export and `moge2_r4.json` from the [MoGe-2 workflow](#moge-2-with-fixed-hand-scale-calibration). Use a separate output path for each run. The code reads the original decoded RGB frames and right-hand masks. It never needs ground-truth poses, masks or contact labels.

1. In the [SAM 3](https://github.com/facebookresearch/sam3) CUDA environment, generate a cache for one video. Use one `--obj` and `--prompt` pair per object. The example assumes a video containing a bowl and a plate. Use the same maximum image side as the MoGe-2 export (default 960).

```bash
python object_hoi/sam3_candidates.py --work_dir "$WORK" \
  --obj bowl --prompt bowl --obj plate --prompt plate \
  --checkpoint "$SAM3_CHECKPOINT" --output "$WORK/candidates.npz"
```

For a video in [the paired manifest](taco166.json), replace all object/prompt pairs with `--taco_id "$VIDEO_ID"` to load its [recorded text prompts](taco166_prompts.json). These include synonyms used by the original pipeline. The cache contains confidence scores and packed binary masks on the tracking grid. Its metadata binds it to the number of RGB frames and the exact three sampled PNGs.

2. In the FoundationPose environment, run the following once per object. Set `DAID_SCRIPTS` as above. The existing depth calibration uses `optimize_translation_scale.raycast_first_hits` and needs a working trimesh ray backend (the tested environment has `rtree`). Recovery uses NumPy, OpenCV, Pillow, SciPy and a trimesh version that supports seeded sampling. The included CPU depth renderer requires no build step.

```bash
python object_hoi/recover_object.py --work_dir "$WORK" --obj "$OBJ" \
  --hand_npz "$HANDS" --intrinsics_txt "$K" \
  --in_json "$WORK/tracking_$OBJ/moge2_r4.json" \
  --moge2_dir "$WORK/moge2" --candidates "$WORK/candidates.npz" \
  --out_json "$WORK/tracking_$OBJ/moge2_recovered.json"
```

Use the original hand archive for rendering and evaluation. The result records `translation_scale_optimization.instance_recovery`, including the input layout hash, lower-quartile gap in metres, accepted frame indices, shift in metres and status. A rejected correction leaves all object poses intact. Missing or inconsistent inputs, a changed hand archive, an already processed track and an existing destination raise errors.

### How the correction works

* **Detect a distant track.** Estimate the closest hand-to-object surface gap at up to 32 valid frames per hand. For each hand require at least 20 valid frames and 40% coverage. Consider recovery only when the smaller hand-specific 25th percentile exceeds 100 mm. A preliminary hand-directed displacement also has to pass a near-plane check.
* **Select the active instance.** At frames 0, floor(T/3) and floor(2T/3), keep SAM 3 candidates with confidence above 0.10 and at least 20 tracking pixels. Score each as `log(p) - min(8, 4d)`. Here d is the smaller distance across visible hands, using the second percentile of projected vertex-to-mask distances divided by the projected width of an 80 mm palm (clipped to 28–200 pixels). No left/right object-role labels are used.
* **Validate in 3D.** Reuse the original ViPE intrinsics and right-hand calibration. Back-project the selected mask and the rendered object surface. Each needs 20 valid samples. The second percentile of observed surface distances to fixed hand vertices must be at most 120 mm.
* **Apply one offset.** Take the coordinate-wise median observed point minus the median rendered point for each accepted frame. Combine offsets by coordinate-wise median and cap the vector norm at 750 mm. Skip the change without supporting frames or if the shifted mesh's bounding sphere could approach within 50 mm of the camera plane. This preserves the original temporal differences. It cannot repair the wrong mesh, articulation, rotation or a time-varying drift.

### Matched TACO results

All methods below use the same 166 videos, 332 object tracks and 25,888 frames. Average both objects within each video, then weight videos equally. The DAID baseline uses only its translation postprocessor. The older full Do As I Do comparison was limited to three objects. Of 255 videos originally attempted, 89 failed upstream. These are exploratory results on a subset spanning multiple splits, including training clips. We used the same videos to diagnose failures and develop this rule, so the study does not establish generalization to new scenes.

| Videos | n | Old R3 | R3 + DAID post | Old R4 | MoGe-2 R4 | Hand-guided recovery | Δ vs MoGe-2 R4 | Improved / tied / worse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| All | 166 | 227.04 | 221.82 | 224.51 | 161.81 | 102.22 | −59.59 | 36 / 130 / 0 |
| Primary | 106 | 246.82 | 241.67 | 244.53 | 179.33 | 114.15 | −65.18 | 26 / 80 / 0 |
| Reserve | 60 | 192.10 | 186.74 | 189.13 | 130.85 | 81.14 | −49.72 | 10 / 50 / 0 |

Cam-CD is mean bidirectional nearest-surface distance in camera coordinates (mm, lower is better). It decreased by 36.8% across the full sample. A 5,000-resample paired video bootstrap gave a 95% interval of [−78.65, −41.42] mm for the change. All differences use unrounded values. The original rule flagged 45 tracks and corrected 40. The median shift among corrected tracks was 710 mm, with 13 reaching the 750 mm cap. The full-sample median Cam-CD fell from 70.26 to 53.97 mm.

| Ranking control, n = 166 | Cam-CD (mm ↓) | Δ vs MoGe-2 R4 (mm) | Changed tracks |
| --- | ---: | ---: | ---: |
| MoGe-2 R4 | 161.81 | 0.00 | 0 |
| Highest candidate confidence | 137.71 | −24.09 | 18 |
| Confidence and proximity to image center | 119.70 | −42.11 | 30 |
| Confidence and proximity to hands | 102.22 | −59.59 | 40 |

The three recovery rows share the distance trigger and 3D checks. The center control uses candidate-mask centroid distance to image center divided by 80 pixels in place of d. In the 45 flagged tracks, excluding the three selection frames per clip left 6,736 object-frames. Cam-CD on those frames fell from 627.95 to 188.25 mm (mean per track, then across tracks). Selection and tracking still used information from the same videos.

| Paired metrics, n = 166 | MoGe-2 R4 | Recovery | Change |
| --- | ---: | ---: | ---: |
| Absolute center Z error (mm ↓) | 133.38 | 101.07 | −32.30 |
| F-score at 20 mm (% ↑) | 25.65 | 26.92 | +1.26 pp |
| Wrist-relative CD (mm ↓) | 130.64 | 76.65 | −53.99 |
| Contact F1 at 15 mm (% ↑) | 76.95 | 84.35 | +7.40 pp |
| Penetration proxy (mm ↓) | 4.28 | 4.89 | +0.61 |
| Translation second difference (mm/frame²) | 2.94 | 2.94 | 0.00 |

Here pp denotes percentage points. All 40 corrected tracks had higher estimated penetration. Their previous positions had almost no contact, which also suppressed the penetration proxy. The nearest-hand-normal test is sensitive to local geometry. Inspect the original video before accepting a correction, especially when the object is intentionally away from both hands.

The release check regenerated calibrated depths for flagged tracks and replayed the public recovery command with the original SAM 3 proposals. All 51,776 object-frame translations matched the scored trajectories. New SAM 3 runs can vary with model weights, numeric precision and software versions. Only code and text manifests are included. To run CPU tests from the repository root, use `python -m unittest discover -s tests -v`.

## Fixed-hand contact refinement

This optional pass starts from the output of [hand-guided instance recovery](#hand-guided-instance-recovery), including its decision to leave a track unchanged. Keep the original masks, object mesh, RGB frames, camera-space hand NPZ, ViPE matrix, SAM 3 candidate cache and raw MoGe-2 depth folder. In the same environment as recovery, set `DAID_SCRIPTS` and install a working trimesh ray backend. Use a fresh destination for each object.

```bash
python object_hoi/refine_contact.py --work_dir "$WORK" --obj "$OBJ" \
  --in_json "$WORK/tracking_$OBJ/moge2_recovered.json" \
  --out_json "$WORK/tracking_$OBJ/contact_f.json" \
  --hand_npz "$HANDS" --intrinsics_txt "$K" \
  --candidates "$WORK/candidates.npz" --moge2_dir "$WORK/moge2" \
  --retry_candidates
```

Omit `--retry_candidates` for **C2**, the contact and visual refinement alone. **F** enables an additional candidate search before C2. Check `translation_scale_optimization.contact_refinement` for the variant, recovery input hash, previous scale and any additional translation in camera metres. Pass the same hand file to the renderer and evaluator. Keep the recovery inputs to compare results. A second pass over the refined output is rejected.

### Method

We adapted the separation of collision repulsion and contact attraction discussed in [Open-CHOIR](https://hxwork.github.io/collections/2026_CHOIR/index.html) and its [contact module](https://github.com/hxwork/CHOIR/blob/dda0d727603a6fcc75b9a6a059a801eacfbd7a91/stage3_temporal_optimization/diffusion-vas/choir_stage3/geometry/contact_constraint.py). Our solver uses fixed hand observations, area-weighted hand normals, nearest surface samples and a short temporal history. It has no learned hand correction, hand optimization or persistent barycentric face cache. All results here are from our TACO pipeline.

1. **Optional retry.** For previously unchanged tracks with a lower-quartile surface gap above 70 mm, rank candidate masks using both their 2D relationship to the hands and their calibrated 3D support. Require multiple consistent offsets or strong support for a particularly distant object. Check that the new location brings the object closer to a hand and keeps the vertices in front of the camera. Four tracks in three videos were changed by this additional gate.
2. **Image anchors.** On regular tracks, compare the projected extent and depth of the mesh to the original masks at 13 frames. On recovered tracks, use the previously accepted SAM 3 frames and bound the extra visual translation to 25 mm. Estimate a single scale per object and preserve its center during rescaling. For additional retries use the new location directly because the previous masks can represent a different instance.
3. **Object-only solve.** Smooth the rotation matrices and project back to proper rotations. Recompute object-to-hand correspondences over six translation updates. Use a unilateral penalty on interior samples, and attract only nearby exterior samples with contact evidence. A temporal prior suppresses isolated gaps and second differences. Frames without valid hand observations contribute no contact terms. All settings are in [the contact solver](contact_solver.py) and [visual constraints](contact_visual.py).

### TACO comparison

All columns use the same 166 complete videos and 332 object tracks. Average the two objects within each video, then weight videos equally. The baseline is the [previous recovery commit](https://github.com/wangwen-banban/EgoHandWorld/commit/d22813ecc7e15464094ca4d1775aa5c0e646f252). The earlier DAID translation-only and depth comparisons are above. We developed the settings on 15 clips, ran C2 on the other 151 and explored the additional retry using the same dataset. The original 89 upstream failures remain excluded. This comparison does not establish performance on unseen data.

| Metric | Recovery | C2 | F | F − recovery |
| --- | ---: | ---: | ---: | ---: |
| Camera-space CD (mm ↓) | 102.215 | 101.616 | 97.506 | −4.709 |
| Absolute center Z error (mm ↓) | 101.073 | 100.471 | 98.316 | −2.757 |
| F-score at 20 mm (% ↑) | 26.918 | 26.939 | 26.942 | +0.024 |
| Scale error (% ↓) | 13.087 | 11.899 | 11.891 | −1.196 |
| Translation second difference (mm/frame² ↓) | 2.937 | 1.539 | 1.540 | −1.397 |
| Rotation change (degrees/frame) | 3.475 | 2.155 | 2.155 | −1.321 |
| Wrist-relative CD (mm ↓) | 76.650 | 76.948 | 73.214 | −3.436 |
| Contact-frame gap (mm ↓) | 19.907 | 19.605 | 16.696 | −3.211 |
| Penetration proxy (mm ↓) | 4.890 | 4.078 | 4.115 | −0.775 |
| Contact F1 (% ↑) | 84.346 | 85.037 | 85.668 | +1.323 |

Differences use unrounded values. Percentage changes are in percentage points. Wrist error (108.85 mm), similarity-aligned shape CD (5.58 mm) and within-track scale variation (approximately zero) were unchanged by design. Less rotational motion does not guarantee better orientation accuracy.

**Trade-offs.** F reduced the penetration proxy on 155 videos and increased it on 11. The paired 95% bootstrap interval for the mean change was [−0.896, −0.652] mm (5,000 video resamples). Contact F1 improved on 97 videos, tied on 6 and declined on 63. Wrist-relative CD decreased on 66 videos and increased on 100 despite its lower mean. Most of the mean camera-space gain came from three retry videos. The plate in `20230930_067` worsened from 79.37 to 156.24 mm versus C2. Use C2 to avoid extra reassociation when object identity is already established. Intervals for F@20 and wrist-relative CD included zero. These intervals describe the sample without correcting for model selection or multiple comparisons.

Release verification used the recorded mask candidates and calibrated depth maps from the study. Replaying all 332 tracks reproduced the evaluated pose and scale layouts. Two videos were also replayed from raw MoGe-2 depth. Run `python -m unittest discover -s tests -v` from the repository root for the CPU tests.

## 5. Acknowledgements

This 3D Hand-Object Interaction (HOI) extension builds upon, evaluates against, or draws conceptual inspiration from the following works:
- [FoundationPose](https://github.com/NVlabs/FoundationPose) (CVPR 2024 — unified 6DoF object pose estimation & tracking)
- [SAM 3](https://github.com/facebookresearch/sam3) & [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects) (automated video object segmentation & single-view 3D object reconstruction)
- [Do As I Do](https://github.com/do-as-i-do/do-as-i-do) (reference HOI reconstruction pipeline & baseline)
- [EgoMatrix](https://spikew726.github.io/EgoMatrix/) (`arXiv:2610.18822`) & [OmniHOI](https://hydrofoooil.github.io/OmniHOI/) (`arXiv:2610.10855`) (conceptual inspiration for occlusion depth-ordering, and contact/penetration refinement; implemented independently in PyTorch)
- [NVIDIA EgoHand](https://github.com/NVlabs/egohand) & [NVIDIA ViPE](https://github.com/nv-tlabs/vipe) (3D egocentric hands & zero-GT-intrinsics metric camera estimation)
- [TACO Dataset](https://taco2024.github.io/) (egocentric bimanual tool-action-object benchmark)
