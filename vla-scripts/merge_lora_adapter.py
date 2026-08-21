import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq, AutoProcessor

from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor


def parse_args():
    parser = argparse.ArgumentParser(description="Merge a saved UniVLA LoRA adapter into the base VLA checkpoint.")
    parser.add_argument("--base_vla", required=True, help="Path to the original pretrained UniVLA/OpenVLA checkpoint.")
    parser.add_argument("--adapter_dir", required=True, help="Path containing adapter_config.json and adapter_model.safetensors.")
    parser.add_argument("--output_dir", required=True, help="Directory to write the merged full checkpoint.")
    parser.add_argument(
        "--processor_source",
        default=None,
        help="Optional processor source. Defaults to output_dir if it exists, otherwise base_vla.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    AutoConfig.register("openvla", OpenVLAConfig)
    AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
    AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
    AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)

    processor_source = args.processor_source
    if processor_source is None:
        processor_source = args.output_dir if (output_dir / "preprocessor_config.json").exists() else args.base_vla

    processor = AutoProcessor.from_pretrained(processor_source, trust_remote_code=True)
    base_vla = AutoModelForVision2Seq.from_pretrained(
        args.base_vla,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        device_map="cpu",
    )
    merged_vla = PeftModel.from_pretrained(base_vla, args.adapter_dir)
    merged_vla = merged_vla.merge_and_unload()

    processor.save_pretrained(output_dir)
    merged_vla.save_pretrained(output_dir)
    print(f"Saved merged checkpoint to: {output_dir}")


if __name__ == "__main__":
    main()
