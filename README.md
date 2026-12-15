<div align="center">

# Φ-WAM

### A Latent World Action Model Conditioned on Control-Relevant Transitions for Vision-Language Manipulation

[Method](#method) · [Installation](#installation) · [Model Assets](#model-assets) · [LIBERO Long](#libero-long) · [Results](#results)

</div>

Φ-WAM predicts control-relevant latent transition specifications, uses them to forecast future
representations at the action-chunk horizon, and selectively fuses this predictive evidence into a
continuous-action policy through a consistency-calibrated gate. The policy retains the current
observation as its primary control pathway and does not reconstruct future RGB frames.

This public release is intentionally scoped to the **standard LIBERO Long (`libero_10`) benchmark**.
RoboTwin and VLABench integrations, local datasets, training outputs, and machine-specific paths are
not part of the repository.

## Method

<p align="center">
  <img src="assets/phi-wam/figure1-overview.png" width="100%" alt="Latest Φ-WAM overview from the paper">
</p>

The method has two stages:

1. **Control-relevant transition learning.** A two-stage latent-action model first absorbs
   control-irrelevant changes and then learns four task-conditioned transition tokens from paired
   observations.
2. **Selective foresight policy.** A 7B Prismatic VLM predicts the transition specification from
   the current observation and instruction. A frozen latent world model predicts the corresponding
   future DINOv2 features, while an evidence-calibration gate controls their contribution to the
   action decoder.

<p align="center">
  <img src="assets/phi-wam/figure2-architecture.png" width="100%" alt="Latest Φ-WAM architecture from the paper">
</p>

The released LIBERO policy uses an action horizon of 12, four transition tokens, a 16-entry
codebook, and 128-dimensional transition embeddings. The training code supports third-person-only
or third-person-plus-wrist input and optional proprioception; the example below uses the
primary+wrist+proprio configuration stored by the current checkpoint format.

## Release Status

| Component | Status |
| --- | --- |
| LIBERO Long training and evaluation | Available |
| Latent transition / world-model implementation | Available |
| Multi-camera and proprioceptive policy inputs | Available |
| Public base VLA and Stage-2 LAM assets | Available from the upstream UniVLA release |
| Fine-tuned Φ-WAM checkpoints | Not bundled in Git; supply a local checkpoint path |

## Installation

The tested stack uses Linux, Python 3.10, PyTorch 2.2, and an NVIDIA CUDA GPU.

```bash
git clone https://github.com/xieshuaiyang02/Phi-WAM.git
cd Phi-WAM

conda create -n phi-wam python=3.10 -y
conda activate phi-wam

# Select the PyTorch wheel appropriate for the host CUDA driver if this command is unsuitable.
pip install torch==2.2.0 torchvision==0.17.0
pip install -e .
pip install -r experiments/robot/libero/libero_requirements.txt

# Recommended for full-precision GPU training.
pip install packaging ninja
pip install "flash-attn==2.5.5" --no-build-isolation
```

Install the official LIBERO simulator separately:

```bash
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git third_party/LIBERO
pip install -e third_party/LIBERO
```

Follow LIBERO's setup prompt to configure its benchmark, BDDL, initialization-state, and asset
directories. These simulator assets are not copied into this repository.

## Model Assets

Prepare the following assets before training or evaluation:

| Asset | Source | Used for |
| --- | --- | --- |
| UniVLA 7B checkpoint | [`qwbu/univla-7b`](https://huggingface.co/qwbu/univla-7b) | VLM initialization |
| Stage-2 latent-action checkpoint (`lam-stage-2.ckpt`) | [`qwbu/univla-latent-action-model`](https://huggingface.co/qwbu/univla-latent-action-model) | Teacher transition tokens and frozen latent world model |
| DINOv2 ViT-B/14-reg | [`facebookresearch/dinov2`](https://github.com/facebookresearch/dinov2) | Frozen spatial features |
| LIBERO RLDS data | [`openvla/modified_libero_rlds`](https://huggingface.co/datasets/openvla/modified_libero_rlds/tree/main/libero_10_no_noops) | `libero_10_no_noops` demonstrations |
| LIBERO simulator assets | [official LIBERO repository](https://github.com/Lifelong-Robot-Learning/LIBERO) | Closed-loop evaluation |

One convenient local layout is:

```text
assets-local/
├── univla-7b/
├── univla-latent-action-model/
│   └── lam-stage-2.ckpt
└── modified_libero_rlds/
    └── libero_10_no_noops/
        └── 1.0.0/
```

DINOv2 is downloaded through `torch.hub` by default. For an offline installation, clone DINOv2
locally, place its pretrained checkpoint in the configured Torch Hub cache, and set:

```bash
export PHIWAM_DINOV2_REPO=/path/to/dinov2
export TORCH_HOME=/path/to/torch-cache
```

Stage-1 latent-action pretraining additionally uses T5-base. Set `PHIWAM_T5_PATH` to a local
T5-base directory in an offline environment; downstream LIBERO fine-tuning with the supplied
Stage-2 checkpoint does not retrain T5.

## LIBERO Long

### Data and action semantics

The example uses `libero_10_no_noops`. Each training sample contains current RGB observation(s),
language, optional 9-D proprioception, and a 12×7 relative end-effector action chunk. The action
normalization statistics are computed per dataset and saved with the policy checkpoint. Evaluation
must use the matching `libero_10_no_noops` statistics and the action decoder from the same training
step.

### Training

Set paths explicitly; no server-specific path is embedded in the code.

```bash
export VLA_CHECKPOINT=/path/to/univla-7b
export LAM_CHECKPOINT=/path/to/lam-stage-2.ckpt
export RLDS_ROOT=/path/to/modified_libero_rlds
export RUN_ROOT=/path/to/output-runs

# NUM_GPUS defaults to 1. Override it for torchrun-based multi-GPU training.
NUM_GPUS=4 bash scripts/train_libero_long.sh
```

The script uses the teacher-conditioned future-consistency calibration in Eq. (5). It defaults to
LoRA rank 32, learning rate `3.5e-4`, per-device batch size 8, gradient
accumulation 2, a 12-step action horizon, primary+wrist images, 9-D proprioception, and calibration
loss weight `0.02`. All values can be overridden with environment variables documented at the top
of the script. A one-step installation smoke test is:

```bash
NUM_GPUS=1 MAX_STEPS=1 SAVE_STEPS=1 WANDB_MODE=disabled \
  bash scripts/train_libero_long.sh
```

Each saved step produces a merged Hugging Face policy directory and an
`action_decoder-<step>.pt`. Always evaluate a decoder and policy from the same step.

### Evaluation

The official LIBERO protocol evaluates all 10 Long tasks for 50 episodes each. The evaluator
predicts 12 actions per chunk and replans after 6 executed actions by default.

```bash
export POLICY_CHECKPOINT=/path/to/merged-policy-checkpoint
export ACTION_DECODER=/path/to/action_decoder-10000.pt
export LAM_CHECKPOINT=/path/to/lam-stage-2.ckpt

CUDA_VISIBLE_DEVICES=0 bash scripts/eval_libero_long.sh
```

For a quick functional check, set `NUM_TRIALS=1`. This is not a reportable benchmark result.

## Results

Success rates (%) reported in the latest paper use 50 evaluation episodes per task. Φ-WAM is
reported over three random seeds.

| Model | Spatial | Object | Goal | Long | Average |
| --- | ---: | ---: | ---: | ---: | ---: |
| UniVLA | 96.5 | 96.8 | 95.6 | 92.0 | 95.2 |
| π0.5 | 98.8 | 98.2 | 98.0 | 92.4 | 96.9 |
| X-VLA | 98.2 | 98.6 | 97.8 | 97.6 | 98.1 |
| **Φ-WAM** | **99.2±0.3** | **99.0±0.5** | **98.8±0.2** | **97.0±0.2** | **98.5±0.2** |

## Repository Layout

| Path | Purpose |
| --- | --- |
| `latent_action_model/` | Two-stage transition learning and frozen latent world model |
| `prismatic/` | VLA backbone, RLDS pipeline, evidence gate, and action decoder |
| `vla-scripts/finetune_libero_lam_teacher_gate.py` | LIBERO Long fine-tuning with teacher-conditioned gate calibration |
| `experiments/robot/libero/run_libero_dual.py` | Closed-loop LIBERO evaluator |
| `scripts/train_libero_long.sh` | Path-safe training launcher |
| `scripts/eval_libero_long.sh` | Path-safe official evaluation launcher |

## Citation

```bibtex
@article{xie2026phiwam,
  title   = {{\Phi}-WAM: A Latent World Action Model Conditioned on Control-Relevant Transitions for Vision-Language Manipulation},
  author  = {Xie, Shuaiyang and Zhang, Jingyi and Wang, Yuxi and Guan, He and Xia, Xiuze and Jia, Mingren and Dong, Junyu},
  journal = {arXiv preprint arXiv:2612.06836},
  year    = {2026}
}
```

## Acknowledgements

This repository builds on [UniVLA](https://github.com/OpenDriveLab/UniVLA),
[OpenVLA](https://github.com/openvla/openvla),
[DINOv2](https://github.com/facebookresearch/dinov2), and the
[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) benchmark. We thank the authors for
releasing their code, models, and data. Please cite the corresponding projects when using this
repository.

## License

This repository is released under the [Apache License 2.0](LICENSE). Third-party code, checkpoints,
datasets, and simulator assets remain subject to their original licenses and terms.
