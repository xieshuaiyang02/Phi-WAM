<div align="center">

# Φ-WAM V2

### Action-Relevant Feature-Space World Action Model for Vision-Language Manipulation

[Method](#method) · [Installation](#installation) · [LIBERO-Plus Long](#libero-plus-long) · [Results](#results) · [RoboTwin](#robotwin-20)

</div>

Φ-WAM is a future-aware vision-language-action policy that predicts the task-relevant consequences
of an action directly in a frozen visual feature space. It represents intended transitions with a
task-conditioned discrete specification, predicts chunk-aligned consequence features, and uses an
evidence-calibrated decoder to decide how strongly predictive evidence should influence each action
chunk.

This repository snapshot is the **V2** implementation, including the RoboTwin 2.0 bimanual policy
adapter in addition to the LIBERO and LIBERO-Plus evaluation pipeline.

> [!IMPORTANT]
> This repository is a research snapshot. Model weights and datasets are not included. The
> reproducible simulation recipe in this README covers **zero-shot LIBERO-Plus Long**; the RoboTwin
> policy, data conversion, training, and evaluation code is available, while RoboTwin benchmark
> results are still in progress.

## Method

<p align="center">
  <img src="assets/phi-wam/paradigm-comparison.png" width="94%" alt="Comparison of RGB-predictive, generic feature-space, and action-relevant feature-space world action models">
</p>

Unlike RGB-predictive world models, Φ-WAM does not spend capacity reconstructing appearance details
that do not affect control. Unlike generic feature-space prediction, it explicitly learns
task-conditioned transitions and exposes the predicted consequence as calibrated evidence to the
action policy.

<p align="center">
  <img src="assets/phi-wam/method-overview.png" width="100%" alt="Φ-WAM method overview">
</p>

The system has three parts:

1. **Specify the transition.** A two-stage tokenizer learns task-centric transition labels while
   suppressing nuisance variation.
2. **Predict the consequence.** A frozen consequence predictor produces DINOv2 feature targets at
   the action-chunk horizon.
3. **Calibrate the evidence.** Typed pooling separates grounded and predictive evidence; a learned
   reliability gate modulates the future signal before continuous action decoding.

The current implementation uses a sample-level, channel-wise evidence gate after spatial pooling;
it is not a patch-level spatial attention mechanism.

## Release Status

| Component | Status |
| --- | --- |
| Core training and evaluation code | Available |
| LIBERO-Plus Long recipe | Available |
| Pretrained checkpoints | Coming soon |
| Public paper and BibTeX | Coming soon |
| RoboTwin policy integration | Available |
| RoboTwin benchmark results | TODO |

## Installation

The tested stack uses Linux, Python 3.10, PyTorch 2.2, and an NVIDIA CUDA GPU. Multi-GPU training is
recommended; adjust per-device batch size and gradient accumulation for the available memory.

```bash
git clone git@github.com:xieshuaiyang02/Phi-WAM.git
cd Phi-WAM

conda create -n phi-wam python=3.10 -y
conda activate phi-wam

# Install the CUDA build appropriate for the host before the project package.
pip install torch==2.2.0 torchvision==0.17.0
pip install -e .

# Recommended for full-precision GPU training.
pip install packaging ninja
pip install "flash-attn==2.5.5" --no-build-isolation
```

All local resources are passed explicitly. The commands below use these placeholders:

| Variable | Expected resource |
| --- | --- |
| `${VLA_CHECKPOINT}` | Hugging Face-compatible base VLA checkpoint |
| `${LAM_CHECKPOINT}` | Stage-2 task-centric transition model checkpoint |
| `${RLDS_ROOT}` | Parent directory containing `libero_10_no_noops/1.0.0` |
| `${RUN_ROOT}` | Output directory for training runs |
| `${POLICY_CHECKPOINT}` | Merged policy checkpoint produced by training |
| `${ACTION_DECODER}` | Matching `action_decoder-<step>.pt` file |
| `${LIBERO_PLUS_ROOT}` | Checkout of the official LIBERO-Plus repository |

## LIBERO-Plus Long

### Protocol

Φ-WAM follows a zero-shot robustness protocol: the policy is trained only on the standard
`libero_10_no_noops` demonstrations and is evaluated on the expanded LIBERO-Plus Long tasks without
additional fine-tuning. Evaluation uses third-person RGB, seed `7`, one rollout per expanded task,
and at most 550 policy steps after simulator stabilization. Success rate is the number of successful
episodes divided by the number of attempted episodes.

### Benchmark and data

LIBERO-Plus is a drop-in replacement for the Python package named `libero`; do not keep both
packages installed in the same environment. Install the official benchmark and its additional
dependencies:

```bash
export LIBERO_PLUS_ROOT=<LIBERO_PLUS_REPOSITORY>

git clone https://github.com/sylvestf/LIBERO-plus.git "${LIBERO_PLUS_ROOT}"
pip uninstall -y libero
pip install -e "${LIBERO_PLUS_ROOT}"
pip install -r "${LIBERO_PLUS_ROOT}/extra_requirements.txt"
pip install -r experiments/robot/libero/libero_requirements.txt
```

Download the official LIBERO-Plus assets and extract `assets.zip` into
`${LIBERO_PLUS_ROOT}/libero/libero/`. The expected tree is:

```text
${LIBERO_PLUS_ROOT}/libero/libero/assets/
├── articulated_objects/
├── new_objects/
├── scenes/
├── textures/
└── ...
```

For zero-shot training, download the
[`libero_10_no_noops` RLDS data](https://huggingface.co/datasets/openvla/modified_libero_rlds/tree/main/libero_10_no_noops)
and set `${RLDS_ROOT}` to its parent directory. Do not use the LIBERO-Plus training mixture for the
reported zero-shot setting.

### Training

The command below matches the reported third-person setting. It trains on the standard LIBERO-10
demonstrations solely to produce the policy evaluated on LIBERO-Plus Long.

```bash
torchrun --standalone --nnodes 1 --nproc-per-node 8 \
  vla-scripts/finetune_libero.py \
  --vla_path "${VLA_CHECKPOINT}" \
  --lam_path "${LAM_CHECKPOINT}" \
  --data_root_dir "${RLDS_ROOT}" \
  --dataset_name libero_10_no_noops \
  --run_root_dir "${RUN_ROOT}" \
  --use_future_prompt True \
  --use_future_gate True \
  --future_gate_loss_coef 0.02 \
  --multi_image False \
  --camera_names primary \
  --lam_camera_name primary \
  --window_size 12 \
  --max_steps 40000 \
  --save_steps 40000 \
  --wandb_mode offline
```

Each saved run contains the merged policy checkpoint, the action decoder, dataset statistics, and
the decoder metadata required for evaluation. `${POLICY_CHECKPOINT}` and `${ACTION_DECODER}` must
come from the same training step.

### Evaluation

The evaluator maps the public suite label `libero_plus_10` to the installed benchmark's internal
`libero_10` suite. It automatically discovers `task_classification.json` from the installed
LIBERO-Plus package, then writes both category summaries and a per-episode CSV.

```bash
python experiments/robot/libero/run_libero_dual.py \
  --pretrained_checkpoint "${POLICY_CHECKPOINT}" \
  --action_decoder_path "${ACTION_DECODER}" \
  --lam_path "${LAM_CHECKPOINT}" \
  --task_suite_name libero_plus_10 \
  --benchmark_suite_name libero_10 \
  --unnorm_key libero_10_no_noops \
  --libero_plus_results_csv_path results/libero-plus-long.csv \
  --window_size 12 \
  --exec_horizon 6 \
  --num_trials_per_task 1 \
  --save_video False \
  --seed 7
```

If the benchmark metadata is installed in a nonstandard layout, pass
`--libero_plus_task_classification_path "${LIBERO_PLUS_ROOT}/libero/libero/benchmark/task_classification.json"`.

## Results

### LIBERO Long

Success rates (%) under the standard LIBERO Long protocol reported in the paper:

| Method | Success |
| --- | ---: |
| LAPA | 55.4 |
| UniVLA | 92.0 |
| pi0.5 | 92.4 |
| OpenVLA-OFT | 94.5 |
| Fast-WAM | 95.2 |
| VLA-JEPA | 95.8 |
| **Phi-WAM** | **96.5** |

### LIBERO-Plus Long

All values below are success rates (%) using matched third-person RGB and zero-shot evaluation after
training only on LIBERO-10 demonstrations.

| Model | Overall |
| --- | ---: |
| OpenVLA | 14.3 |
| OpenVLA-OFTw | 52.2 |
| NORA | 36.6 |
| WorldVLA | 8.2 |
| UniVLA | 39.9 |
| VLANeXt | 50.9 |
| **Φ-WAM** | **55.0** |

Φ-WAM category breakdown:

| Camera | Robot | Language | Light | Background | Noise | Layout | Overall |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5.3 | 52.2 | 91.6 | 74.1 | 91.0 | 22.3 | 77.2 | **55.0** |

Ablation on the same benchmark:

| Variant | Success | Drop |
| --- | ---: | ---: |
| Reactive VLA (no future features) | 39.9 | -15.1 |
| Generic future features | 45.6 | -9.4 |
| Φ-WAM without calibration loss | 50.1 | -4.9 |
| **Φ-WAM** | **55.0** | - |

### Real-world manipulation

Success rates (%) over 30 trials per task:

| Method | Single-stage placement | Compositional placement | Drawer-bowl sequence | Average |
| --- | ---: | ---: | ---: | ---: |
| pi0.5 | 60.0 | 46.7 | 33.3 | 46.7 |
| Fast-WAM | 56.7 | 43.3 | 36.7 | 45.6 |
| VLA-JEPA | 66.7 | 60.0 | 40.0 | 55.6 |
| **Phi-WAM** | **83.3** | **76.7** | **66.7** | **75.6** |

## RoboTwin 2.0

The repository now includes a RoboTwin 2.0 adapter with three-camera observations, head-camera
future feature prediction, typed current/future pooling, gated fusion, proprioception, and 14-D
bimanual action chunks. See [`experiments/robot/robotwin/README.md`](experiments/robot/robotwin/README.md)
for data conversion, training, and evaluation instructions.

| Benchmark | Observation | Training scope | Result |
| --- | --- | --- | ---: |
| RoboTwin 2.0 clean tasks | Head + left wrist + right wrist RGB | Multi-task bimanual fine-tuning | **TODO** |

The TODO is intentional: RoboTwin evaluation is ongoing, and no preliminary or incomplete number is
reported as a final benchmark result.

## Repository Layout

| Path | Purpose |
| --- | --- |
| `latent_action_model/` | Task-centric transition learning and consequence prediction |
| `prismatic/` | VLA backbone, RLDS pipeline, evidence gate, and action decoder |
| `vla-scripts/finetune_libero.py` | LIBERO-Plus Long zero-shot training entry point |
| `experiments/robot/libero/run_libero_dual.py` | LIBERO-Plus Long rollout evaluator |
| `experiments/robot/robotwin/` | RoboTwin conversion, training, and policy adapter |
| `assets/phi-wam/` | Method figures used by this README |

## Citation

The public manuscript and BibTeX entry will be added when released.

## Acknowledgements

This codebase builds on [OpenVLA](https://github.com/openvla/openvla),
[DINOv2](https://github.com/facebookresearch/dinov2),
[LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus), and
[RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin). We also took documentation cues from the
official repositories for [OpenVLA-OFT](https://github.com/moojink/openvla-oft),
[openpi](https://github.com/Physical-Intelligence/openpi), and
[Octo](https://github.com/octo-models/octo).

## License

The top-level project is released under the [Apache License 2.0](LICENSE). Bundled third-party
components retain their original licenses and notices.
