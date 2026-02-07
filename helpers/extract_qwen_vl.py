#!/usr/bin/env python3
"""
Extract the vision encoder weights from a QWen-VL-Chat model.

Saves the visual transformer weights (excluding the projection layer) to
``qwen_clip/pytorch_model.bin`` for use as the DSVL vision encoder.

Usage:
    python helpers/extract_qwen_vl.py
    python helpers/extract_qwen_vl.py --model_name Qwen/Qwen-VL-Chat --output_dir ./qwen_clip
"""

import argparse
import logging
import os

import torch
from transformers import AutoModelForCausalLM

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Extract QWen-VL vision encoder weights"
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="Qwen/Qwen-VL-Chat",
        help="HuggingFace model name for QWen-VL.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./qwen_clip",
        help="Directory to save extracted weights.",
    )
    args = parser.parse_args()

    logger.info("Loading model: %s", args.model_name)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, device_map="cuda", trust_remote_code=True
    ).eval()

    state_dict = model.state_dict()
    save_dict = {}
    for k, v in state_dict.items():
        if "visual" in k and "transformer.visual.proj" not in k:
            save_dict[k.replace("transformer.visual.", "")] = v

    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, "pytorch_model.bin")
    torch.save(save_dict, output_path)
    logger.info(
        "Saved %d visual encoder parameters to %s", len(save_dict), output_path
    )


if __name__ == "__main__":
    main()
