# Offline evaluation (Section 4)

Method-level code for the two offline ablations: information sources (Section 4.2) and temporal mechanisms (Section 4.3).

| File | Content |
|---|---|
| `eyespan_pipeline.py` | EyeSpan pipeline with an on/off switch for each component; the variants used in the ablations; per-frame timing |
| `metrics.py` | Localization error, error rate, jitter, and the two content-independent baselines |

## Ablation design

The pipeline has two groups of switches:

- **Information source:** `use_semantic` (DINOv2 patch similarity) and `use_geometric` (CroCo v2 cross-attention, extracted as in ZeroCo). With both on, the fused heatmap is `norm(H_sem) * (1 + 0.5 * norm(H_geo))`.
- **Temporal mechanisms:** `use_ema`, `use_spatial_prior`, `use_saccade`, `use_lazy_recalib`.

| Variant | Information source | Temporal mechanisms | Section |
|---|---|---|---|
| `eyespan` | semantic × geometric | all four on | 4.2, 4.3 |
| `dinov2_temporal` | semantic only | all four on | 4.2 |
| `zeroco_temporal` | geometric only | all four on | 4.2 |
| `eyespan_no_temporal` | semantic × geometric | all four off | 4.3 |

- **4.2** keeps the temporal mechanisms on and changes only the information source of the final heatmap. In `zeroco_temporal`, DINOv2 still runs to provide the semantic token used for saccade detection, so the temporal mechanisms are identical across the three variants. Its inference time therefore does not reflect the cost of a geometry-only deployment.
- **4.3** fixes the information source to fusion and switches the four mechanisms on or off together, because they jointly constitute the temporal modeling.
- **Center** (constant image-centre prediction) and **Random** (uniform random prediction) serve as content-independent references for task difficulty.

## Metrics

Error is the Euclidean distance between the predicted point and the ground truth in the 224 × 224 exo image. All metrics are aggregated per frame, and lower is better throughout.

| Metric | Function | What it captures |
|---|---|---|
| Mean / median error | `localization_error` | typical accuracy; a mean well above the median indicates a few severely deviating frames |
| Error rate > 30 / 40 / 50 % of the image diagonal | `error_rate` | share of frames where the prediction has left the target object (≈ 95 / 127 / 158 px); successively deeper regions of the tail |
| Jitter | `stable_segments` + `jitter_displacements` | mean inter-frame displacement of the prediction within stable-fixation segments |
| ms/frame | `run_sequence` in `eyespan_pipeline.py` | per-frame inference time |

Stable-fixation segments are runs of at least 3 consecutive annotated frames in which the annotated target moves at most 12 px. The target is not moving within these segments, so any movement of the prediction measures its frame-to-frame consistency. All methods are measured on the same segments, and segments are found within each sequence separately.

## Minimal use

```python
from eyespan_pipeline import load_models, EyeSpanPipeline, VARIANTS, run_sequence
from metrics import point_errors, summarize

croco, dino = load_models()
pipe = EyeSpanPipeline(croco, dino, **VARIANTS['eyespan'])
preds, ms = zip(*run_sequence(pipe, frames))      # frames: (ego, exo, gx, gy) in temporal order
print(summarize(point_errors(preds, gt_points)))
```
