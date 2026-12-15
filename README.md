<div align="center">

# Φ-WAM

### A Latent World Action Model Conditioned on Control-Relevant Transitions for Vision-Language Manipulation

📑 [arXiv](https://arxiv.org/abs/2612.06836) ·
🏠 [Project Page](https://phi-wam.netlify.app/) ·
🤗 [LIBERO Long Model](https://huggingface.co/shuaiyangX/Phi-WAM-LIBERO-Long) ·
[🚀 Quick Start](#quick-start-libero-long)

</div>

<p align="center">
  <img src="assets/phi-wam/figure1-overview.png" width="100%" alt="Φ-WAM overview">
</p>

Φ-WAM is a latent world action model for vision-language manipulation. It predicts
control-relevant transition specifications from the current observation and instruction, uses a
frozen latent world model to forecast their consequences in feature space, and calibrates the
resulting evidence before generating an action chunk.

This guide uses **LIBERO Long** as a complete example. The underlying data loader and evaluator also
support LIBERO Spatial, Object, Goal, and LIBERO-Plus Long when their matching datasets, benchmark
packages, checkpoints, and normalization statistics are supplied.

## Model

<p align="center">
  <img src="assets/phi-wam/figure2-architecture.png" width="100%" alt="Φ-WAM architecture">
</p>

The model combines a 7B vision-language backbone, a two-stage latent transition model, and an
evidence-calibrated action decoder. It uses four transition tokens, a 16-entry codebook with
128-dimensional embeddings, and a 12-step action horizon. The example below uses primary and wrist
images together with 9-D proprioception; the implementation also supports single-view policies.

**Implementation note.** The current frozen world-model path uses control-irrelevant codebook index
0 when the control-irrelevant code is disabled. This codebook entry is not a zero vector, so it is
not numerically identical to setting the corresponding embedding to zero as written in the paper.
The released checkpoint retains the behavior used by the current implementation; its exact
historical Stage-2 checkpoint provenance has not been independently established.
The included Stage-2 pretraining code also loads only Stage-1 parameters whose names contain `vq`
or `action_latent`, and freezes the control-irrelevant codebook but not its query branch. These
details differ from the paper's description of Stage-2 initialization and freezing; they do not
establish how the separately distributed upstream Stage-2 checkpoint was trained.

## Quick Start: LIBERO Long

The example assumes Linux, an NVIDIA GPU, CUDA, and Conda. Commands are run from the repository
root. The downloadable VLA initialization and Stage-2 latent-action model are upstream pretrained
assets, not a fine-tuned Φ-WAM policy. The separately released Φ-WAM LIBERO Long checkpoint can
be downloaded for evaluation as shown below.

### 1. Set up the environment

```bash
git clone https://github.com/xieshuaiyang02/Phi-WAM.git
cd Phi-WAM

conda create -n phi-wam python=3.10 -y
conda activate phi-wam

# Install a PyTorch build compatible with your CUDA driver.
pip install torch==2.2.0 torchvision==0.17.0
pip install -e .
pip install -r experiments/robot/libero/libero_requirements.txt

# FlashAttention is recommended when supported by the CUDA toolkit and GPU.
pip install packaging ninja
pip install 'flash-attn==2.5.5' --no-build-isolation

git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git third_party/LIBERO
pip install -e third_party/LIBERO

# The first import prompts for the LIBERO paths if they are not configured yet.
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
  python -c 'from libero.libero import benchmark; print("LIBERO ready")'
```

Follow the [LIBERO setup instructions](https://github.com/Lifelong-Robot-Learning/LIBERO) to
configure its assets, BDDL files, and initialization states. Verify that the simulator assets are
available before evaluation. LIBERO-Plus is a separate benchmark installation; use the appropriate
`libero` package for the benchmark being evaluated. Headless EGL rendering also requires a working
system EGL loader and graphics driver; for example, on Ubuntu the `libegl1` and `libgl1` packages
provide the loader libraries.

### 2. Download model assets and demonstrations

The following commands use the `huggingface-cli` installed with this project's pinned
`huggingface_hub` version. Both training and evaluation need the Stage-2 latent-action checkpoint
and DINOv2 encoder:

```bash
export PHIWAM_ASSETS="$PWD/assets-local"
export TORCH_HOME="$PHIWAM_ASSETS/torch"
mkdir -p "$PHIWAM_ASSETS"

huggingface-cli download qwbu/univla-latent-action-model lam-stage-2.ckpt \
  --local-dir "$PHIWAM_ASSETS/lam"

# Cache the DINOv2 ViT-B/14-reg encoder and its pretrained weights.
python -c 'import torch; torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14_reg", pretrained=True, trust_repo=True)'
```

For training, additionally download the upstream VLA initialization and LIBERO Long RLDS data. If
you only want to evaluate the released Φ-WAM checkpoint, skip these two downloads and Step 3:

```bash
huggingface-cli download qwbu/univla-7b \
  --local-dir "$PHIWAM_ASSETS/vla-base"
huggingface-cli download openvla/modified_libero_rlds \
  --repo-type dataset --include 'libero_10_no_noops/**' \
  --local-dir "$PHIWAM_ASSETS/modified_libero_rlds"
```

The base VLA and released fine-tuned policy are each about 15 GB, the Stage-2 checkpoint is about
2.8 GB, and the Long RLDS data about 3.7 GB; allow additional space for DINOv2 and caches. Access
to model assets may require accepting upstream license terms and signing in with `huggingface-cli login`.
For offline use, set `PHIWAM_DINOV2_REPO` to a local DINOv2 checkout and `TORCH_HOME` to its
prepopulated weight cache. Stage-1 latent-action pretraining additionally needs T5-base; use
`PHIWAM_T5_PATH` to select a local copy if needed.

### 3. Train Φ-WAM on LIBERO Long

```bash
export VLA_CHECKPOINT="$PHIWAM_ASSETS/vla-base"
export LAM_CHECKPOINT="$PHIWAM_ASSETS/lam/lam-stage-2.ckpt"
export RLDS_ROOT="$PHIWAM_ASSETS/modified_libero_rlds"
export RUN_ROOT="$PWD/runs/libero"

# Example: four GPUs, 10,000 optimizer updates, and a checkpoint at 10,000.
CUDA_VISIBLE_DEVICES=0,1,2,3 NUM_GPUS=4 \
  MAX_STEPS=10000 SAVE_STEPS=10000 \
  bash scripts/train_libero_long.sh
```

The launcher uses `libero_10_no_noops`, LoRA rank 32, a learning rate of `3.5e-4`, per-GPU batch
size 8, gradient accumulation 2, and the teacher-conditioned gate-calibration objective. With four
GPUs, its effective batch size is `4 × 8 × 2 = 64`. `MAX_STEPS` counts optimizer updates, not
epochs. Change `NUM_GPUS`, `PER_DEVICE_BATCH_SIZE`, `GRAD_ACCUMULATION_STEPS`, `MAX_STEPS`, or
`SAVE_STEPS` to suit the available resources; the example is not a claim that every reported
experiment used these exact settings.

For an installation smoke test, set `NUM_GPUS=1 MAX_STEPS=1 SAVE_STEPS=1 WANDB_MODE=disabled`.
This still loads the real model and dataset and requires sufficient GPU memory. The default W&B
mode is offline.

At a save step, training writes two matching artifacts:

```text
$RUN_ROOT/
├── <run-name>/action_decoder-10000.pt
└── <run-name>--10000_chkpt/     # merged VLA, processor and dataset statistics
```

The run name and full output paths are printed during training. Select the decoder and merged
policy from the **same step**; both are required for evaluation.

### 4. Evaluate LIBERO Long

To evaluate the released 10,000-step checkpoint instead of training, download the merged policy,
matching action decoder, and dataset statistics from our model repository:

**Upload in progress:** wait until all model shards and the decoder are available before running
the following commands. The repository may be incomplete while the upload is running.

```bash
huggingface-cli download shuaiyangX/Phi-WAM-LIBERO-Long \
  --local-dir "$PHIWAM_ASSETS/phiwam-libero-long"

export POLICY_CHECKPOINT="$PHIWAM_ASSETS/phiwam-libero-long/policy"
export ACTION_DECODER="$PHIWAM_ASSETS/phiwam-libero-long/action_decoder-10000.pt"
export LAM_CHECKPOINT="$PHIWAM_ASSETS/lam/lam-stage-2.ckpt"

CUDA_VISIBLE_DEVICES=0 bash scripts/eval_libero_long.sh
```

The separately downloaded Stage-2 latent-action checkpoint and DINOv2 encoder in Step 2 are also
required at evaluation time. The released checkpoint uses primary and wrist images with 9-D
proprioception; it should not be equated with the paper's third-person-only LIBERO-Plus setup.
Its training step is not itself an estimate of success rate.

To evaluate a checkpoint produced by your own training run, use matching artifacts instead:

```bash
export POLICY_CHECKPOINT="$RUN_ROOT/<run-name>--10000_chkpt"
export ACTION_DECODER="$RUN_ROOT/<run-name>/action_decoder-10000.pt"

# Replace <run-name> above with the name printed by training.
CUDA_VISIBLE_DEVICES=0 bash scripts/eval_libero_long.sh
```

The default evaluates all ten Long tasks with 50 episodes per task. The policy predicts 12 actions
and executes 6 before replanning; set `EXEC_HORIZON` to change this evaluation setting. Logs are
written to `experiments/eval_logs/`, and the latest frame is overwritten at
`rollouts/live_libero_long.jpg`. `NUM_TRIALS=1` is useful for a smoke test but is not a comparable
benchmark result. The launcher defaults to EGL rendering on headless systems.

To select another supported suite, configure `DATASET_NAME` for training and `TASK_SUITE_NAME` and
`UNNORM_KEY` for evaluation. For LIBERO-Plus Long, install the LIBERO-Plus benchmark and assets,
select `TASK_SUITE_NAME=libero_plus_10`, and use the normalization key matching the Long training
checkpoint. The evaluator's optional LIBERO-Plus classification and results flags can be passed
after the launcher name. Do not mix normalization statistics or action-decoder checkpoints from
different training runs.

## Results

The following Φ-WAM success rates (%) are from the paper. Each LIBERO suite contains ten tasks,
with 50 episodes per task; values are mean ± standard error across three random seeds.

| LIBERO Spatial | LIBERO Object | LIBERO Goal | LIBERO Long | Average |
| ---: | ---: | ---: | ---: | ---: |
| 99.2±0.3 | 99.0±0.5 | 98.8±0.2 | 97.0±0.2 | 98.5±0.2 |

The paper reports **55.0%** zero-shot success on LIBERO-Plus Long and **75.6%** average success
across the three real-world tasks. Refer to the paper for protocols, comparisons, and ablations.

## Repository Layout

| Path | Purpose |
| --- | --- |
| `latent_action_model/` | Transition learning and frozen latent world model |
| `prismatic/` | VLA backbone, RLDS loading, evidence gate, and action decoder |
| `vla-scripts/finetune_libero_lam_teacher_gate.py` | Policy fine-tuning with teacher-conditioned gate calibration |
| `experiments/robot/libero/run_libero_dual.py` | LIBERO and LIBERO-Plus rollout evaluator |
| `scripts/` | Training and evaluation launchers |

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

We thank [UniVLA](https://github.com/OpenDriveLab/UniVLA) for the pretrained VLA and Stage-2
latent-action model, [OpenVLA](https://github.com/openvla/openvla),
[DINOv2](https://github.com/facebookresearch/dinov2), and
[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) for their publicly released work. Please
also follow the original licenses and citation requirements for these assets.

## License

The repository code is released under the [Apache License 2.0](LICENSE). Released model weights
incorporate a Llama-2 backbone and are subject to the Llama 2 Community License and applicable
upstream terms; see the model card and accompanying license. Other third-party checkpoints,
datasets, and simulator assets remain subject to their own licenses and terms.
