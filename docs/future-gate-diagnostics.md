# Future gate reliability experiment

This experiment tests whether larger future-feature prediction errors lead to
smaller future-gate weights. It also keeps correlation evidence separate from
the stronger causal corruption test.

## What the current decoder can support

`typed_dual_pool_gated_v1` spatially pools both current and future visual tokens
before computing its gate. Its gate therefore has shape `[B, hidden_dim]`: it is
a global channel gate, not a patch gate. With the current checkpoint, report:

- sample mean future error versus sample mean gate;
- sample-level Spearman correlation;
- detection of the 20% highest-error samples using `1 - mean_gate`;
- equal-frequency calibration, split by ID/OOD domain.

Do not overlay this global gate as a spatial heatmap. A true patch experiment
requires a gate shaped `[B, N]` or `[B, N, D]` before spatial pooling.

The fine-tuning code also directly supervises the gate from sample-level future
MSE in `Wrapped_Model.build_future_gate_targets`. Validation-set calibration is
therefore useful, but it is not independent causal evidence.

## Export format

Use the collector to run the trained model in `eval()` mode over the held-out
RLDS split:

```bash
python vla-scripts/collect_future_gate_validation.py \
  --repo-root "${PHI_WAM_ROOT}" \
  --vla-path runs/<run-name> \
  --action-decoder-path runs/<run-name>/action_decoder-30000.pt \
  --lam-path latent_action_model/logs/task_centric_lam_stage2/epoch=0-step=200000.ckpt \
  --data-root-dir "${RLDS_ROOT}" \
  --dataset-name libero_spatial_no_noops \
  --domain ID \
  --max-samples 512 \
  --batch-size 2 \
  --include-visual-evidence \
  --output artifacts/future_gate_val.npz
```

The collector reads window size, camera configuration, future-token count, and
gate configuration from the action-decoder checkpoint. It uses `train=False`,
disables image augmentation, calls `model.eval()`, and atomically writes the
result. Pass `--load-in-4bit` when the full VLA does not fit in GPU memory.

The resulting file is equivalent to:

```python
import numpy as np

np.savez_compressed(
    "artifacts/future_gate_val.npz",
    pred_future=np.concatenate(pred_future_batches),       # [S, N, D_dino]
    target_future=np.concatenate(target_future_batches),   # [S, N, D_dino]
    gate=np.concatenate(gate_batches),                     # current model: [S, D_hidden]
    domain=np.asarray(domain_names),                        # optional: [S]
    sample_id=np.asarray(sample_ids),                       # optional: [S]
    current_rgb=np.concatenate(current_rgb),                # optional: [S,224,224,3], uint8
    target_rgb=np.concatenate(target_rgb),                  # optional: [S,224,224,3], uint8
    action_relevance=np.concatenate(action_relevance),      # optional: [S,N], float
    frame_indices=np.concatenate(frame_indices),            # optional: [S,2]
    language_instruction=np.asarray(language_instructions), # optional: [S]
)
```

The arrays are already available in the current code path:

- prediction: `batch["future_dino_patches"]`;
- target: `batch["future_dino_targets"]`;
- gate: `action_info["future_gate_values"]` (detached by the training wrapper).

Use `allow_pickle=False` compatible string arrays (`dtype="<U..."`), rather
than object arrays.

The five visual-evidence arrays are emitted only with
`--include-visual-evidence`. `current_rgb` and `target_rgb` use the exact
`randomized_overlap` indices used to construct each prediction/target pair.
The spatial `action_relevance` array follows the existing LAM visualization:
it is the patch-wise feature change between the predicted controllable codes
and a fixed reference code (codebook entry 0 by default). It is an
action-conditioned feature effect, not the decoder's reliability gate and not
a mathematically defined zero-action intervention.

The collector intentionally matches the held-out path used by the current
Figure S1 analysis. In that path, the transition specification is obtained by
encoding the current/chunk-end RLDS pair. The resulting experiment evaluates
consequence prediction and gate calibration conditional on the
tokenizer-derived transition specification; it is not a deployment-time
rollout using autoregressively generated transition tokens.

## Generate the report

```bash
python vla-scripts/analyze_future_gate.py \
  --input artifacts/future_gate_val.npz \
  --output-dir artifacts/future_gate_report \
  --gate-level sample \
  --error-metric cosine \
  --bad-quantile 0.8 \
  --num-bins 10
```

Outputs:

- `metrics.json` and `metrics.csv`: overall and per-domain Spearman, AUROC,
  AUPRC, mean gate, and mean error;
- `calibration.csv`: equal-frequency bin means and 95% normal confidence
  intervals;
- `error_gate_scatter.png`;
- `calibration_curve.png`;
- spatial case panels only when the exported gate is truly patch-aligned.

Metrics use every observation. Only the scatter rendering is subsampled.
Thresholds for bad-item detection are recomputed within each domain, avoiding
an ID-dominated global threshold.

## Generate Figure S2

The qualitative renderer consumes the same 512-sample NPZ and creates the
six-column, three-row supplementary figure:

```bash
python vla-scripts/visualize_future_gate_qualitative.py \
  --input artifacts/future_gate_val.npz \
  --output artifacts/future_gate_report/qualitative_prediction_reliability.png \
  --gate-level sample \
  --error-metric cosine \
  --num-bins 10 \
  --dpi 300
```

By default, the script splits samples into ten equal-frequency error bins and
selects the transition nearest the `(mean error, mean gate)` centroid of bins
0, 5, and 9. This gives a deterministic low/medium/high set aligned with the
calibration bins used in Figure S1. To freeze a curated selection after visual
inspection, pass either:

```bash
--sample-ids ID_LOW,ID_MEDIUM,ID_HIGH
```

or:

```bash
--sample-indices 12,247,501
```

The script writes a `<figure-stem>_selection.json` sidecar containing the
selected IDs, actual error/gate values, PCA definition, color limits, language
instructions, and source-frame indices. Predicted and target features across
all six feature panels share one PCA basis and one set of channel limits.
Patch-error and spatial-effect panels also use shared dataset-wide scales.

For the current typed dual-pool checkpoint, the last column is titled
**Action-conditioned effect** and overlays the exported spatial effect on the
current observation. The true vector-valued reliability gate appears only as
the scalar **Mean gate** at the right of each row. This distinction should
also be retained in the paper caption. A suitable caption is:

```latex
\caption{\textbf{Qualitative relationship between consequence prediction
quality and evidence calibration.}
Rows show representative transitions from low-, medium-, and high-error
equal-frequency bins. From left to right, we show the current observation,
the true chunk-end observation, the predicted consequence representation,
the target chunk-end features, patch-wise cosine prediction error, and the
action-conditioned feature effect relative to a fixed controllable-code
reference. Predicted and target feature panels use a shared PCA basis and
color scale. The reported mean gate is the mean of the vector-valued
sample-level reliability gate; the spatial effect map is not a patch-wise
gate. Accurate predictions preserve the active robot--object transition and
receive larger mean gate values, whereas inconsistent predictions exhibit
stronger spatial errors and receive smaller predictive weights.}
```

## Causal corruption experiment

For each held-out batch, keep current features and latent-action tokens fixed.
Prefer injecting normalized noise into DINO future patches, then rerun the
future projector, gate, and action decoder. The helper below performs the
closely related projected-token stress test:

```python
from prismatic.training.future_gate_metrics import run_corruption_sweep

rows = run_corruption_sweep(
    wrapped_model.action_decoder,
    latent_action_tokens,
    current_visual_embed,
    future_visual_embed,
    sigmas=(0.0, 0.05, 0.1, 0.2, 0.4),
    action_target=action_target,
    seed=0,
)
```

Run the same corrupted future tokens through a no-gate ablation. Aggregate by
`sigma` and report mean gate, gated/ungated action L1, and rollout success. Use
matched episode seeds and report confidence intervals across episodes.

This test answers two distinct questions:

1. Does the gate fall as the supplied future evidence is corrupted?
2. Does gating make control degrade more slowly than ungated fusion?

Feature-noise action L1 can be evaluated offline. Claims about policy robustness
should use closed-loop rollout success as the primary causal result.

## Patch-gate extension

To make spatial claims, compute an aligned scalar gate before future pooling:

```python
# current_tokens, future_tokens: [B, N, H]
patch_gate = torch.sigmoid(
    patch_gate_mlp(torch.cat([current_tokens, future_tokens], dim=-1))
)                                                       # [B, N, 1]
gated_future = patch_gate * future_projection(future_tokens)
future_summary = future_pool(gated_future)
```

Supervise it with a detached patch target:

```python
pred = torch.nn.functional.normalize(pred_dino, dim=-1)
target = torch.nn.functional.normalize(target_dino, dim=-1)
patch_error = 1.0 - (pred * target).sum(dim=-1)          # [B, N]
patch_quality = torch.exp(-patch_error / tau)
gate_loss = torch.nn.functional.mse_loss(
    patch_gate.squeeze(-1),
    gate_min + (gate_max - gate_min) * patch_quality.detach(),
)
```

Retain the global-gate checkpoint as the baseline. A patch-gate checkpoint is a
new architecture and must be retrained; it cannot be inferred from existing
global gate weights.
