import os
import math
import copy
import re
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import draccus
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
import torch.distributed as dist
import tqdm
from accelerate import PartialState
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoModelForVision2Seq, AutoProcessor, BitsAndBytesConfig
from transformers import AutoConfig, AutoImageProcessor

import wandb
from prismatic.models.backbones.llm.prompting import PurePromptBuilder, VicunaV15ChatPromptBuilder
from prismatic.util.data_utils import PaddedCollatorForActionPrediction_LIBERO
from prismatic.vla.datasets import RLDSBatchTransformLIBERO_withHis, RLDSDataset
from prismatic.vla.datasets.rlds.utils.data_utils import save_dataset_statistics

from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor

# Sane Defaults
os.environ["TOKENIZERS_PARALLELISM"] = "false"


from prismatic.models.policy.transformer_utils import MAPBlock

class ActionDecoder(torch.nn.Module):
    def __init__(self, window_size = 12, hidden_dim = 512):
        super().__init__()
        self.latent_action_pool = MAPBlock(n_latents = 1, vis_dim = 4096, embed_dim = hidden_dim, n_heads = hidden_dim // 64)
        self.visual_pool = MAPBlock(n_latents = 1, vis_dim = 4096, embed_dim = hidden_dim, n_heads = hidden_dim // 64)

        self.proj = nn.Sequential(
                                nn.Linear(hidden_dim, 7 * window_size),
                                nn.Tanh(),
                    )

    def forward(self, latent_action_tokens, visual_embed):
        visual_embed = self.visual_pool(visual_embed)
        latent_action_tokens = latent_action_tokens[:, -4:]
        action_token = self.latent_action_pool(latent_action_tokens, init_embed = visual_embed)

        action = self.proj(action_token)

        return action

class Wrapped_Model(torch.nn.Module):
    def __init__(
        self,
        vla,
        freeze_vla = False,
        window_size = 12,
        use_future_prompt: bool = False,
        future_prompt_num_tokens: Optional[int] = None,
        future_dino_dim: int = 768,
    ):
        super().__init__()
        self.vla = vla
        self.window_size = window_size
        self.use_future_prompt = use_future_prompt
        self.future_prompt_num_tokens = (
            future_prompt_num_tokens
            if future_prompt_num_tokens is not None
            else self.vla.vision_backbone.featurizer.patch_embed.num_patches
        )
        self.action_decoder = ActionDecoder(window_size=window_size)
        hidden_dim = self.vla.config.text_config.hidden_size
        if self.use_future_prompt:
            self.future_prompt_projector = nn.Sequential(
                nn.LayerNorm(future_dino_dim),
                nn.Linear(future_dino_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.future_prompt_norm = nn.LayerNorm(hidden_dim)

        if freeze_vla:
            self.vla.requires_grad_(False)

    def forward(
        self,
        batch,
        action_noise_std: float = 0.0,
        repeat_group_size: int = 1,
        compute_lm_loss: bool = False,
    ):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            future_projected_patch_embeddings = self.build_future_prompt_embeddings(batch)
            vla_context = torch.enable_grad() if any(p.requires_grad for p in self.vla.parameters()) else torch.no_grad()
            with vla_context:
                vla_output = self.vla(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    pixel_values=batch["pixel_values"],
                    labels=batch["labels"] if compute_lm_loss else None,
                    output_hidden_states=True,
                )
        action_info = self.action_decoder_forward(
            batch, vla_output, future_projected_patch_embeddings
        )
        if not compute_lm_loss:
            vla_output.logits = None
        if repeat_group_size > 1:
            action_info["visual_embed"] = action_info["visual_embed"].repeat_interleave(repeat_group_size, dim=0)
            action_info["latent_action_tokens"] = action_info["latent_action_tokens"].repeat_interleave(
                repeat_group_size, dim=0
            )
        action_info["latent_noise"] = None
        if action_noise_std > 0:
            action_info["latent_noise"] = torch.randn_like(action_info["latent_action_tokens"]) * action_noise_std
            action_info["latent_action_tokens"] = action_info["latent_action_tokens"] + action_info["latent_noise"]
        action_info["pred_action"] = self.action_decoder(
            action_info["latent_action_tokens"], action_info["visual_embed"]
        ).reshape(-1, self.window_size, 7)

        return vla_output, action_info

    def build_future_prompt_embeddings(self, batch, projector=None, norm=None):
        if not self.use_future_prompt or "future_dino_patches" not in batch:
            return None

        projector = self.future_prompt_projector if projector is None else projector
        norm = self.future_prompt_norm if norm is None else norm
        future_dino_patches = batch["future_dino_patches"].to(
            device=next(projector.parameters()).device,
            dtype=next(projector.parameters()).dtype,
        )
        bsz, num_patches, channels = future_dino_patches.shape
        target_num_tokens = self.future_prompt_num_tokens
        if num_patches != target_num_tokens:
            side = int(math.sqrt(num_patches))
            target_side = int(math.sqrt(target_num_tokens))
            if side * side != num_patches or target_side * target_side != target_num_tokens:
                raise ValueError(
                    "`future_dino_patches` and `future_prompt_num_tokens` must be square token grids "
                    "when their token counts differ."
                )
            future_dino_patches = future_dino_patches.transpose(1, 2).reshape(bsz, channels, side, side)
            future_dino_patches = F.adaptive_avg_pool2d(
                future_dino_patches, (target_side, target_side)
            )
            future_dino_patches = future_dino_patches.flatten(2).transpose(1, 2)

        future_prompt_embeddings = projector(future_dino_patches)
        return norm(future_prompt_embeddings)

    def visual_prompt_token_count(self, batch):
        return self.vla.vision_backbone.featurizer.patch_embed.num_patches

    def action_decoder_forward(self, batch, vla_output, future_projected_patch_embeddings=None):
        visual_prompt_token_count = self.visual_prompt_token_count(batch)
        visual_embed = vla_output.hidden_states[-1][:, : visual_prompt_token_count ].to(torch.float)
        if future_projected_patch_embeddings is not None:
            future_visual_embed = future_projected_patch_embeddings.to(
                device=visual_embed.device,
                dtype=visual_embed.dtype,
            )
            visual_embed = torch.cat([visual_embed, future_visual_embed], dim=1)
        latent_tokens = vla_output.hidden_states[-1][:, visual_prompt_token_count : ]
        action_gt = batch["labels"].to(latent_tokens.device)
        mask = action_gt > 32000

        latent_action_tokens = []
        for idx, per_sample_latent_tokens in enumerate(latent_tokens):
            per_sample_latent_action_tokens = per_sample_latent_tokens[mask[idx], :]
            latent_action_tokens.append(per_sample_latent_action_tokens)
        latent_action_tokens = torch.stack(latent_action_tokens).to(torch.float)

        return {
            "visual_embed": visual_embed,
            "latent_action_tokens": latent_action_tokens,
        }

    def decode_with_reference(self, batch, vla_output, ref_action_decoder, ref_future_prompt_projector=None, ref_future_prompt_norm=None):
        with torch.no_grad():
            future_projected_patch_embeddings = self.build_future_prompt_embeddings(
                batch,
                projector=ref_future_prompt_projector,
                norm=ref_future_prompt_norm,
            )
            action_info = self.action_decoder_forward(batch, vla_output, future_projected_patch_embeddings)
            ref_action = ref_action_decoder(
                action_info["latent_action_tokens"],
                action_info["visual_embed"],
            ).reshape(-1, self.window_size, 7)
        return ref_action



@dataclass
class RLFineTuneConfig:
    # fmt: off
    vla_path: str = "openvla/openvla-7b"
    sft_checkpoint_dir: str = ""                                    # Merged SFT model dir; falls back to vla_path.
    action_decoder_path: str = ""                                   # SFT action_decoder-*.pt; auto-detects in checkpoint dir if empty.
    lam_path: str = "latent_action_model/logs/task_centric_lam_stage2/epoch=0-step=200000.ckpt"

    data_root_dir: Path = Path("data/modified_libero_rlds")
    dataset_name: str = "libero_spatial_no_noops"
    run_root_dir: Path = Path("runs")
    adapter_tmp_dir: Path = Path("adapter-tmp")

    batch_size: int = 8
    max_steps: int = 10000
    save_steps: int = 1000
    log_freq: int = 1
    learning_rate: float = 1e-5
    grad_accumulation_steps: int = 2
    image_aug: bool = True
    shuffle_buffer_size: int = 16000
    save_latest_checkpoint_only: bool = True

    codebook_size: int = 16
    lam_model_dim: int = 768
    lam_latent_dim: int = 128
    lam_patch_size: int = 14
    lam_enc_blocks: int = 12
    lam_dec_blocks: int = 12
    lam_num_heads: int = 12
    window_size: int = 12
    use_future_prompt: bool = True
    future_prompt_num_tokens: Optional[int] = None

    train_vla: bool = False
    train_action_decoder: bool = True
    train_future_prompt: bool = True
    use_lora: bool = False
    lora_rank: int = 32
    lora_dropout: float = 0.0
    use_quantization: bool = False

    rl_group_size: int = 4
    rl_kl_coef: float = 0.01
    rl_sft_coef: float = 0.0
    rl_lm_coef: float = 0.0
    rl_noise_std: float = 0.01
    rl_ref_update_freq: int = 2000
    rl_advantage_eps: float = 1e-6
    rl_positive_adv_only: bool = True

    wandb_project: str = "finetune-LIBERO-RL"
    wandb_entity: str = "opendrivelab"
    wandb_mode: str = "offline"
    run_id_note: Optional[str] = None
    # fmt: on


def _barrier():
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def _latest_action_decoder_path(checkpoint_dir: str) -> Optional[Path]:
    if checkpoint_dir == "":
        return None
    checkpoint_dir = Path(checkpoint_dir)
    candidates = list(checkpoint_dir.glob("action_decoder-*.pt")) + list(checkpoint_dir.glob("rl_policy-*.pt"))
    if len(candidates) == 0:
        latest_path = checkpoint_dir / "rl_policy-latest.pt"
        return latest_path if latest_path.exists() else None

    def step_key(path: Path) -> int:
        match = re.search(r"-(\d+)\.pt$", path.name)
        return int(match.group(1)) if match is not None else -1

    return sorted(candidates, key=step_key)[-1]


def _load_low_level_policy(wrapped_model: Wrapped_Model, checkpoint_path: Path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, dict) and "action_decoder" in checkpoint:
        wrapped_model.action_decoder.load_state_dict(checkpoint["action_decoder"], strict=True)
        if wrapped_model.use_future_prompt:
            if "future_prompt_projector" in checkpoint:
                wrapped_model.future_prompt_projector.load_state_dict(checkpoint["future_prompt_projector"], strict=True)
            if "future_prompt_norm" in checkpoint:
                wrapped_model.future_prompt_norm.load_state_dict(checkpoint["future_prompt_norm"], strict=True)
    else:
        wrapped_model.action_decoder.load_state_dict(checkpoint, strict=True)


def _repeat_batch_for_group(batch, group_size: int):
    if group_size == 1:
        return batch
    repeated = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            repeated[key] = value.repeat_interleave(group_size, dim=0)
        elif isinstance(value, list):
            repeated[key] = [item for item in value for _ in range(group_size)]
        else:
            repeated[key] = value
    return repeated


def _move_batch_to_device(batch, device_id):
    batch["input_ids"] = batch["input_ids"].to(device_id)
    batch["attention_mask"] = batch["attention_mask"].to(device_id)
    batch["labels"] = batch["labels"].to(device_id)
    batch["pixel_values"] = batch["pixel_values"].to(torch.bfloat16).to(device_id)
    batch["actions"] = batch["actions"].to(device_id)
    batch["latent_action_idx"] = batch["latent_action_idx"].to(device_id)
    if "future_dino_patches" in batch:
        batch["future_dino_patches"] = batch["future_dino_patches"].to(device_id)
    return batch


def _set_trainable_modules(wrapped_model: Wrapped_Model, cfg: RLFineTuneConfig):
    wrapped_model.vla.requires_grad_(cfg.train_vla)
    wrapped_model.action_decoder.requires_grad_(cfg.train_action_decoder)
    if wrapped_model.use_future_prompt:
        wrapped_model.future_prompt_projector.requires_grad_(cfg.train_future_prompt)
        wrapped_model.future_prompt_norm.requires_grad_(cfg.train_future_prompt)


def _clone_reference_policy(wrapped_model: Wrapped_Model, device_id):
    ref_action_decoder = copy.deepcopy(wrapped_model.action_decoder).to(device_id).eval()
    ref_action_decoder.requires_grad_(False)
    ref_future_prompt_projector = None
    ref_future_prompt_norm = None
    if wrapped_model.use_future_prompt:
        ref_future_prompt_projector = copy.deepcopy(wrapped_model.future_prompt_projector).to(device_id).eval()
        ref_future_prompt_norm = copy.deepcopy(wrapped_model.future_prompt_norm).to(device_id).eval()
        ref_future_prompt_projector.requires_grad_(False)
        ref_future_prompt_norm.requires_grad_(False)
    return ref_action_decoder, ref_future_prompt_projector, ref_future_prompt_norm


def _serializable_config(cfg: RLFineTuneConfig):
    config = asdict(cfg)
    return {key: str(value) if isinstance(value, Path) else value for key, value in config.items()}


def _save_rl_checkpoint(
    cfg: RLFineTuneConfig,
    wrapped_model: Wrapped_Model,
    processor,
    run_dir: Path,
    adapter_dir: Path,
    step: int,
    save_name: str,
):
    policy_state = {
        "step": step,
        "action_decoder": wrapped_model.action_decoder.state_dict(),
        "config": _serializable_config(cfg),
    }
    if wrapped_model.use_future_prompt:
        policy_state.update(
            {
                "future_prompt_projector": wrapped_model.future_prompt_projector.state_dict(),
                "future_prompt_norm": wrapped_model.future_prompt_norm.state_dict(),
                "future_prompt_num_tokens": wrapped_model.future_prompt_num_tokens,
            }
        )
    torch.save(policy_state, run_dir / save_name)

    if cfg.train_vla:
        save_dir = adapter_dir if cfg.use_lora else run_dir
        processor.save_pretrained(run_dir)
        wrapped_model.vla.save_pretrained(save_dir)


@draccus.wrap()
def finetune(cfg: RLFineTuneConfig) -> None:
    model_source = cfg.sft_checkpoint_dir if cfg.sft_checkpoint_dir != "" else cfg.vla_path
    print(f"RL fine-tuning OpenVLA Model `{model_source}` on `{cfg.dataset_name}`")

    assert torch.cuda.is_available(), "Fine-tuning assumes at least one GPU is available!"
    distributed_state = PartialState()
    torch.cuda.set_device(device_id := distributed_state.local_process_index)
    torch.cuda.empty_cache()

    if cfg.rl_group_size < 1:
        raise ValueError(f"rl_group_size must be >= 1, got {cfg.rl_group_size}")

    exp_id = (
        f"{Path(model_source).name}+{cfg.dataset_name}+offline-rl"
        f"+b{cfg.batch_size * cfg.grad_accumulation_steps}"
        f"+lr-{cfg.learning_rate}"
        f"+g{cfg.rl_group_size}"
        f"+kl-{cfg.rl_kl_coef}"
    )
    if cfg.train_vla:
        exp_id += "+train-vla"
    if cfg.use_lora:
        exp_id += f"+lora-r{cfg.lora_rank}+dropout-{cfg.lora_dropout}"
    if cfg.use_quantization:
        exp_id += "+q-4bit"
    if cfg.run_id_note is not None:
        exp_id += f"--{cfg.run_id_note}"
    if cfg.image_aug:
        exp_id += "--image_aug"

    exp_id += f'=w-LowLevelDecoder-ws-{cfg.window_size}'

    run_dir, adapter_dir = cfg.run_root_dir / exp_id, cfg.adapter_tmp_dir / exp_id
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(adapter_dir, exist_ok=True)

    quantization_config = None
    if cfg.use_quantization:
        assert cfg.use_lora, "Quantized training only supported for LoRA fine-tuning!"
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4"
        )

    # Register OpenVLA model to HF Auto Classes (not needed if the model is on HF Hub)
    AutoConfig.register("openvla", OpenVLAConfig)
    AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
    AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
    AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)

    processor = AutoProcessor.from_pretrained(model_source, trust_remote_code=True)
    vla = AutoModelForVision2Seq.from_pretrained(
        model_source,
        torch_dtype=torch.bfloat16,
        quantization_config=quantization_config,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )

    if cfg.use_quantization:
        vla = prepare_model_for_kbit_training(vla)
    else:
        vla = vla.to(device_id)

    if cfg.train_vla and cfg.use_lora:
        lora_config = LoraConfig(
            r=cfg.lora_rank,
            lora_alpha=min(cfg.lora_rank, 16),
            lora_dropout=cfg.lora_dropout,
            target_modules="all-linear",
            init_lora_weights="gaussian",
        )
        vla = get_peft_model(vla, lora_config)
        vla.print_trainable_parameters()

    wrapped_model = Wrapped_Model(
        vla=vla,
        freeze_vla=not cfg.train_vla,
        window_size=cfg.window_size,
        use_future_prompt=cfg.use_future_prompt,
        future_prompt_num_tokens=cfg.future_prompt_num_tokens,
    ).to(device_id)

    action_decoder_path = Path(cfg.action_decoder_path) if cfg.action_decoder_path != "" else _latest_action_decoder_path(model_source)
    if action_decoder_path is None or not action_decoder_path.exists():
        raise FileNotFoundError(
            "Could not find an SFT low-level policy checkpoint. Set `action_decoder_path=...` "
            "or put action_decoder-*.pt / rl_policy-*.pt under `sft_checkpoint_dir`."
        )
    _load_low_level_policy(wrapped_model, action_decoder_path)
    _set_trainable_modules(wrapped_model, cfg)

    ref_action_decoder, ref_future_prompt_projector, ref_future_prompt_norm = _clone_reference_policy(
        wrapped_model, device_id
    )

    trainable_total_params = sum(p.numel() for p in wrapped_model.parameters() if p.requires_grad)
    print("Loaded low-level policy from:", action_decoder_path)
    print("Total Trainable Params:", trainable_total_params)
    if trainable_total_params == 0:
        raise ValueError("No trainable parameters selected. Enable train_action_decoder, train_future_prompt, or train_vla.")

    wrapped_model = DDP(wrapped_model, device_ids=[device_id], find_unused_parameters=False, gradient_as_bucket_view=True)

    trainable_params = [param for param in wrapped_model.parameters() if param.requires_grad]
    optimizer = AdamW(trainable_params, lr=cfg.learning_rate, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(1, int(cfg.max_steps * 0.8)), gamma=0.1)

    from latent_action_model.genie.modules.lam import ControllableDINOLatentActionModel

    latent_action_model = ControllableDINOLatentActionModel(
        in_dim=3,
        model_dim=cfg.lam_model_dim,
        latent_dim=cfg.lam_latent_dim,
        num_latents=cfg.codebook_size,
        patch_size=cfg.lam_patch_size,
        enc_blocks=cfg.lam_enc_blocks,
        dec_blocks=cfg.lam_dec_blocks,
        num_heads=cfg.lam_num_heads,
        dropout=0.,
    )

    lam_ckpt = torch.load(cfg.lam_path, map_location="cpu")['state_dict']
    new_ckpt = {}
    for key in lam_ckpt.keys():
        new_ckpt[key.replace("lam.", "")] = lam_ckpt[key]

    latent_action_model.load_state_dict(new_ckpt, strict=True)
    latent_action_model = latent_action_model.to(device_id).eval()

    batch_transform = RLDSBatchTransformLIBERO_withHis(
        latent_action_model,
        processor.tokenizer,
        image_transform=processor.image_processor.apply_transform,
        image_transform_lam=transforms.ToTensor(),
        prompt_builder_fn=PurePromptBuilder if "v01" not in model_source else VicunaV15ChatPromptBuilder,
        window_size=cfg.window_size,
        use_future_prompt=cfg.use_future_prompt,
    )

    vla_dataset = RLDSDataset(
        cfg.data_root_dir,
        cfg.dataset_name,
        batch_transform,
        resize_resolution=tuple(wrapped_model.module.vla.config.image_sizes),
        shuffle_buffer_size=cfg.shuffle_buffer_size,
        image_aug=cfg.image_aug,
        window_size=cfg.window_size + 1,        # for constructing history latent actions
        training_phase='post-training',
    )

    if distributed_state.is_main_process:
        save_dataset_statistics(vla_dataset.dataset_statistics, run_dir)

    collator = PaddedCollatorForActionPrediction_LIBERO(
        processor.tokenizer.model_max_length, processor.tokenizer.pad_token_id, padding_side="right"
    )
    dataloader = DataLoader(
        vla_dataset,
        batch_size=cfg.batch_size,
        sampler=None,
        collate_fn=collator,
        num_workers=0,  # Important =>> Set to 0 if using RLDS; TFDS rolls its own parallelism!
    )

    wandb_run = None
    if distributed_state.is_main_process and cfg.wandb_mode.lower() != "disabled":
        try:
            wandb_run = wandb.init(
                entity=cfg.wandb_entity,
                project=cfg.wandb_project,
                name=f"rl+{exp_id}",
                mode=cfg.wandb_mode,
                settings=wandb.Settings(init_timeout=30),
            )
        except Exception as exc:
            print(f"W&B init failed ({exc}); continuing without W&B logging.")

    recent_losses = deque(maxlen=cfg.grad_accumulation_steps)
    recent_rewards = deque(maxlen=cfg.grad_accumulation_steps)
    recent_selected = deque(maxlen=cfg.grad_accumulation_steps)

    def compute_reference_action(batch, vla_output, latent_noise):
        module = wrapped_model.module
        with torch.no_grad():
            future_projected_patch_embeddings = module.build_future_prompt_embeddings(
                batch,
                projector=ref_future_prompt_projector,
                norm=ref_future_prompt_norm,
            )
            ref_info = module.action_decoder_forward(batch, vla_output, future_projected_patch_embeddings)
            ref_latents = ref_info["latent_action_tokens"]
            ref_visual_embed = ref_info["visual_embed"]
            if cfg.rl_group_size > 1:
                ref_latents = ref_latents.repeat_interleave(cfg.rl_group_size, dim=0)
                ref_visual_embed = ref_visual_embed.repeat_interleave(cfg.rl_group_size, dim=0)
            if latent_noise is not None:
                ref_latents = ref_latents + latent_noise
            return ref_action_decoder(ref_latents, ref_visual_embed).reshape(-1, cfg.window_size, 7)

    with tqdm.tqdm(total=cfg.max_steps, leave=False) as progress:
        wrapped_model.train()
        optimizer.zero_grad()
        last_saved_step = -1
        last_ref_update_step = -1
        for batch_idx, batch in enumerate(dataloader):
            batch = _move_batch_to_device(batch, device_id)

            output, action_info = wrapped_model(
                batch,
                action_noise_std=cfg.rl_noise_std,
                repeat_group_size=cfg.rl_group_size,
                compute_lm_loss=cfg.rl_lm_coef > 0,
            )
            pred_action = action_info["pred_action"].float()
            target_action = batch["actions"].float().repeat_interleave(cfg.rl_group_size, dim=0)

            per_sample_mse = torch.square(pred_action - target_action).mean(dim=(1, 2))
            per_sample_l1 = torch.abs(pred_action - target_action).mean(dim=(1, 2))
            rewards = -per_sample_mse.detach()
            rewards_grouped = rewards.reshape(-1, cfg.rl_group_size)
            reward_mean = rewards_grouped.mean(dim=1, keepdim=True)
            reward_std = rewards_grouped.std(dim=1, keepdim=True, unbiased=False).clamp_min(cfg.rl_advantage_eps)
            advantages = ((rewards_grouped - reward_mean) / reward_std).reshape(-1).detach()

            if cfg.rl_positive_adv_only:
                weights = (advantages > 0).to(per_sample_mse.dtype)
            else:
                weights = advantages.clamp_min(0.0)
            if cfg.rl_group_size == 1:
                weights = torch.ones_like(weights)
            selected_frac = weights.mean()
            grpo_loss = (per_sample_mse * weights).mean()

            ref_action = compute_reference_action(batch, output, action_info["latent_noise"])
            kl_loss = torch.square(pred_action - ref_action.float()).mean()
            sft_loss = per_sample_l1.mean()
            lm_loss = output.loss.float() if output.loss is not None else pred_action.new_tensor(0.0)

            loss = grpo_loss + cfg.rl_kl_coef * kl_loss + cfg.rl_sft_coef * sft_loss + cfg.rl_lm_coef * lm_loss
            normalized_loss = loss / cfg.grad_accumulation_steps
            normalized_loss.backward()

            recent_losses.append(loss.item())
            recent_rewards.append(rewards.mean().item())
            recent_selected.append(selected_frac.item())
            gradient_step_idx = batch_idx // cfg.grad_accumulation_steps
            smoothened_loss = sum(recent_losses) / len(recent_losses)
            smoothened_reward = sum(recent_rewards) / len(recent_rewards)
            smoothened_selected = sum(recent_selected) / len(recent_selected)

            did_optimizer_step = False
            completed_step_idx = None
            if (batch_idx + 1) % cfg.grad_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(wrapped_model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()
                scheduler.step()
                progress.update()
                did_optimizer_step = True
                completed_step_idx = (batch_idx + 1) // cfg.grad_accumulation_steps
                if distributed_state.is_main_process:
                    progress.set_postfix(
                        loss=f"{smoothened_loss:.4f}",
                        reward=f"{smoothened_reward:.4f}",
                        grpo=f"{grpo_loss.item():.4f}",
                        kl=f"{kl_loss.item():.4f}",
                    )
                    if wandb_run is not None and completed_step_idx % cfg.log_freq == 0:
                        wandb.log(
                            {
                                "train/loss": smoothened_loss,
                                "reward/avg": smoothened_reward,
                                "reward/selected_frac": smoothened_selected,
                                "loss/grpo": grpo_loss.item(),
                                "loss/kl": kl_loss.item(),
                                "loss/sft_l1": sft_loss.item(),
                                "loss/lm": lm_loss.item(),
                                "action/per_sample_mse": per_sample_mse.mean().item(),
                                "action/per_sample_l1": per_sample_l1.mean().item(),
                                "advantage/mean": advantages.mean().item(),
                                "advantage/std": advantages.std(unbiased=False).item(),
                                "optim/lr": optimizer.state_dict()["param_groups"][0]["lr"],
                            },
                            step=completed_step_idx,
                        )

            if (
                did_optimizer_step
                and completed_step_idx > 0
                and completed_step_idx % cfg.save_steps == 0
                and completed_step_idx != last_saved_step
            ):
                if distributed_state.is_main_process:
                    print(f"Saving RL checkpoint for Step {completed_step_idx}")
                    save_name = "rl_policy-latest.pt" if cfg.save_latest_checkpoint_only else f"rl_policy-{completed_step_idx}.pt"
                    _save_rl_checkpoint(
                        cfg,
                        wrapped_model.module,
                        processor,
                        run_dir,
                        adapter_dir,
                        completed_step_idx,
                        save_name,
                    )
                last_saved_step = completed_step_idx
                _barrier()

            if (
                did_optimizer_step
                and cfg.rl_ref_update_freq > 0
                and completed_step_idx > 0
                and completed_step_idx % cfg.rl_ref_update_freq == 0
                and completed_step_idx != last_ref_update_step
            ):
                ref_action_decoder, ref_future_prompt_projector, ref_future_prompt_norm = _clone_reference_policy(
                    wrapped_model.module, device_id
                )
                last_ref_update_step = completed_step_idx

            if did_optimizer_step and completed_step_idx >= cfg.max_steps:
                print(f"Max step {cfg.max_steps} reached! Stopping training...")
                break


if __name__ == "__main__":
    finetune()
