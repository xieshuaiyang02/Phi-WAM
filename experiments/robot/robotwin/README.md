# Phi-WAM on RoboTwin 2.0

This adapter trains and evaluates the Phi-WAM RoboTwin policy with:

- three independently encoded current views (`head`, `left wrist`, `right wrist`);
- a single-view LAM future prediction from the head camera;
- typed current/future visual streams with quality-supervised gated residual fusion;
- proprioception-conditioned, joint 14-D bimanual action chunks;
- continuous L1 regression over both arms and both grippers by default.

The optional gripper BCE path is retained only for loading older checkpoints and ablation. RoboTwin
records continuous gripper positions, so `GRIPPER_BCE_LOSS=False` is the default.

## Train

The converted dataset must contain `cam_high`, `cam_left_wrist`, and `cam_right_wrist`, with qpos and
action layout `[left_arm(6), left_gripper, right_arm(6), right_gripper]`.

```bash
export PHIWAM_ROOT=/path/to/Phi-WAM
cd "${PHIWAM_ROOT}"
conda activate phiwam

export ROBOTWIN_ROOT="${PHIWAM_ROOT}/RoboTwin"
export UNIVLA_ROOT="${PHIWAM_ROOT}"
export NPROC_PER_NODE=4
export USE_FUTURE_PROMPT=True
export MULTI_IMAGE=True
export LAM_CAMERA_NAME=cam_high
export GRIPPER_BCE_LOSS=False

bash RoboTwin/policy/univla/train.sh \
  move_can_pot demo_clean \
  resources/univla-7b \
  resources/univla-latent-action-model/lam-stage-2.ckpt \
  0,1,2,3 \
  data/robotwin/move_can_pot-demo_clean
```

`train.sh` already defaults to the Phi-WAM settings above. Set the variables explicitly in logged
experiments so the run configuration remains self-documenting.

## Evaluate

The decoder checkpoint records camera order, multi-image mode, LAM camera, future-prompt setting,
action loss, and normalization metadata. Evaluation infers future prompting from that checkpoint;
pass `True` or `False` as argument 10 only to override it deliberately.

```bash
cd "${PHIWAM_ROOT}/RoboTwin/policy/phiwam"

bash eval.sh \
  move_can_pot demo_clean \
  /path/to/run/10000 \
  /path/to/run/10000/action_decoder-10000.pt \
  0 0 \
  /path/to/run/dataset_stats.pkl \
  "${PHIWAM_ROOT}" \
  qpos
```

`window_size` controls the predicted action-chunk length and `exec_horizon` controls how many actions
are executed before replanning. Report both values with benchmark results.

## Results

| Benchmark | Setting | Result |
| --- | --- | ---: |
| RoboTwin 2.0 clean tasks | Three-view, 14-D bimanual control | **TODO** |

Evaluation is ongoing; this TODO deliberately avoids publishing preliminary numbers as final results.

Before a long run, overfit one to five episodes and verify that the policy can reproduce a training
scene. A failure there normally indicates action normalization, camera order, temporal alignment, or
control-interface problems rather than insufficient model capacity.
