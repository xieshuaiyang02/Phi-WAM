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

Φ-WAM predicts control-relevant transitions and their future effects, then calibrates this evidence
to generate robot actions. The quick start below covers **LIBERO Long**; other LIBERO suites and
LIBERO-Plus Long are also supported with their corresponding data and benchmark installations.

## Model

<p align="center">
  <img src="assets/phi-wam/figure2-architecture.png" width="100%" alt="Φ-WAM architecture">
</p>

The model uses a 7B vision-language backbone, four transition tokens, and a 12-step action horizon.
The released LIBERO Long checkpoint uses primary and wrist images with 9-D proprioception. It is
not the checkpoint used for the paper's zero-shot LIBERO-Plus Long evaluation; please follow the
paper's protocol to reproduce that experiment.

**Reproducibility note:** The current code selects control-irrelevant codebook index 0 rather than
a zero vector. Its Stage-2 initialization and freezing also differ from the paper's description;
the provenance of the distributed Stage-2 checkpoint has not been independently verified. The
released dual-view policy does not use the paper's single-view LIBERO-Plus evaluation setting.

## Quick Start: LIBERO Long

Run the following commands from the repository root on Linux with an NVIDIA GPU, CUDA, and Conda.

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
configure its assets and initialization states. LIBERO-Plus requires a separate installation.
Headless evaluation requires a working EGL driver.

### 2. Download model assets and demonstrations

Training and evaluation both require the Stage-2 latent-action model and DINOv2 encoder:

```bash
export PHIWAM_ASSETS="$PWD/assets-local"
export TORCH_HOME="$PHIWAM_ASSETS/torch"
mkdir -p "$PHIWAM_ASSETS"

huggingface-cli download qwbu/univla-latent-action-model lam-stage-2.ckpt \
  --local-dir "$PHIWAM_ASSETS/lam"

# Cache the DINOv2 ViT-B/14-reg encoder and its pretrained weights.
python -c 'import torch; torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14_reg", pretrained=True, trust_repo=True)'
```

For training, also download the VLA initialization and LIBERO Long demonstrations. Skip this block
and Step 3 if you only want to evaluate:

```bash
huggingface-cli download qwbu/univla-7b \
  --local-dir "$PHIWAM_ASSETS/vla-base"
huggingface-cli download openvla/modified_libero_rlds \
  --repo-type dataset --include 'libero_10_no_noops/**' \
  --local-dir "$PHIWAM_ASSETS/modified_libero_rlds"
```

Some model assets require accepting their upstream licenses and signing in with `huggingface-cli login`.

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

The default global batch size is `4 × 8 × 2 = 64`; `MAX_STEPS` counts optimizer updates. Adjust
`PER_DEVICE_BATCH_SIZE` and `GRAD_ACCUMULATION_STEPS` for your hardware. Training saves:

```text
$RUN_ROOT/
├── <run-name>/action_decoder-10000.pt
└── <run-name>--10000_chkpt/     # merged VLA, processor and dataset statistics
```

Use the decoder and merged policy from the **same step** for evaluation.

### 4. Evaluate LIBERO Long

To evaluate the released 10,000-step checkpoint instead of training, download the merged policy,
matching action decoder, and dataset statistics from our model repository:

**Upload in progress:** wait until all model files are available before downloading.

```bash
huggingface-cli download shuaiyangX/Phi-WAM-LIBERO-Long \
  --local-dir "$PHIWAM_ASSETS/phiwam-libero-long"

export POLICY_CHECKPOINT="$PHIWAM_ASSETS/phiwam-libero-long/policy"
export ACTION_DECODER="$PHIWAM_ASSETS/phiwam-libero-long/action_decoder-10000.pt"
export LAM_CHECKPOINT="$PHIWAM_ASSETS/lam/lam-stage-2.ckpt"

CUDA_VISIBLE_DEVICES=0 bash scripts/eval_libero_long.sh
```

To evaluate your own checkpoint, set the two paths to its matching artifacts instead:

```bash
export POLICY_CHECKPOINT="$RUN_ROOT/<run-name>--10000_chkpt"
export ACTION_DECODER="$RUN_ROOT/<run-name>/action_decoder-10000.pt"

# Replace <run-name> above with the name printed by training.
CUDA_VISIBLE_DEVICES=0 bash scripts/eval_libero_long.sh
```

The default evaluates 50 episodes per task, predicts 12 actions, and executes 6 before replanning.
Set `EXEC_HORIZON` to change the execution horizon. The latest frame is saved to
`rollouts/live_libero_long.jpg` and logs to `experiments/eval_logs/`.

For other LIBERO suites, set `DATASET_NAME` for training and `TASK_SUITE_NAME` and `UNNORM_KEY`
for evaluation. To reproduce zero-shot LIBERO-Plus Long, train on LIBERO Long using the paper's
third-person-only observation setting, then evaluate according to its protocol.

## Results

The following Φ-WAM success rates (%) are from the paper. Each LIBERO suite contains ten tasks,
with 50 episodes per task; values are mean ± standard error across three random seeds.

| LIBERO Spatial | LIBERO Object | LIBERO Goal | LIBERO Long | Average |
| ---: | ---: | ---: | ---: | ---: |
| 99.2±0.3 | 99.0±0.5 | 98.8±0.2 | 97.0±0.2 | 98.5±0.2 |

The paper reports **55.0%** zero-shot success on LIBERO-Plus Long and **75.6%** average success
across the three real-world tasks. Refer to the paper for protocols, comparisons, and ablations.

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
