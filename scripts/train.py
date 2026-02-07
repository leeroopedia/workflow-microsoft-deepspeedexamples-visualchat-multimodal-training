#!/usr/bin/env python3
"""
Train a DeepSpeed VisualChat multimodal vision-language model.

This is the main entry point for distributed training.  It parses CLI
arguments (or reads from a YAML config), builds the DSVL model, and
launches the training loop with DeepSpeed.

Usage:
    # Single-GPU (debug)
    python scripts/train.py \
        --lm_model_name_or_path meta-llama/Llama-2-7b-hf \
        --output_dir ./output

    # Multi-GPU via DeepSpeed launcher
    deepspeed --num_gpus 4 scripts/train.py \
        --lm_model_name_or_path meta-llama/Llama-2-7b-hf \
        --vision_model_name_or_path openai/clip-vit-large-patch14 \
        --dataset_names llava minigpt4 \
        --dataset_samples all 5000 \
        --zero_stage 2 \
        --precision fp16 \
        --lang_lora_dim 128 \
        --only_optimize_lora \
        --output_dir ./output

    python scripts/train.py --help
"""

import argparse
import logging
import sys
import os

# Ensure the project root is on the path so that ``src`` is importable.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import deepspeed
from transformers import AutoTokenizer, SchedulerType

from src.models import create_dsvl_model_and_transforms
from src.training.trainer import train

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a DeepSpeed VisualChat multimodal model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # ── Data ────────────────────────────────────────────────────────────
    parser.add_argument("--data_path", type=str, default="./data/",
                        help="Root directory for training data.")
    parser.add_argument("--data_debug_path", type=str, default=None,
                        help="Save 10 debug samples to this path.")
    parser.add_argument("--data_train_split_ratio", type=float, default=0.9,
                        help="Fraction of data used for training (rest is eval).")
    parser.add_argument("--dataset_names", nargs="*", default=["minigpt4"],
                        help="Dataset names to train on.")
    parser.add_argument("--dataset_samples", nargs="*", default=["all"],
                        help="Samples per dataset ('all' or integer).")
    parser.add_argument("--dataset_concatenate_samples", nargs="*", default=[1],
                        help="Annotations to concatenate per sample.")
    parser.add_argument("--max_num_image_per_sample", type=int, default=8,
                        help="Maximum images per training sample.")

    # ── Training ────────────────────────────────────────────────────────
    parser.add_argument("--per_device_train_batch_size", type=int, default=2)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=2)
    parser.add_argument("--max_seq_len", type=int, default=4096,
                        help="Maximum sequence length (image tokens included).")
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--learning_rate_pretraining_components", type=float, default=0,
                        help="LR for pretrained components (0 = use main LR).")
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--num_train_epochs", type=int, default=6)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--lr_scheduler_type", type=SchedulerType, default="cosine",
                        choices=["linear", "cosine", "cosine_with_restarts",
                                 "polynomial", "constant", "constant_with_warmup"])
    parser.add_argument("--num_warmup_steps", type=float, default=0,
                        help=">1 = absolute steps, <=1 = ratio of total steps.")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Checkpoint output directory.")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--local_rank", type=int, default=-1)
    parser.add_argument("--gradient_checkpointing", action="store_true")

    # ── Model ───────────────────────────────────────────────────────────
    parser.add_argument("--lm_model_name_or_path", type=str, required=True,
                        help="HuggingFace language model name or path.")
    parser.add_argument("--vision_model_name_or_path", type=str,
                        default="openai/clip-vit-large-patch14")
    parser.add_argument("--enable_mmca_attention", action="store_true",
                        help="Enable Multi-Modal Causal Attention.")
    parser.add_argument("--vis_proj", type=str, default="baseline",
                        choices=["baseline", "vit", "perceiver"],
                        help="Vision-to-language projection type.")

    # ── DeepSpeed ───────────────────────────────────────────────────────
    parser.add_argument("--zero_stage", type=int, default=0,
                        help="ZeRO optimization stage (0-3).")
    parser.add_argument("--precision", type=str, default="fp16",
                        choices=["fp16", "bf16"])
    parser.add_argument("--enable_tensorboard", action="store_true")

    # ── LoRA ────────────────────────────────────────────────────────────
    parser.add_argument("--lang_lora_dim", type=int, default=0,
                        help="LoRA rank for language decoder (0 = disabled).")
    parser.add_argument("--lang_lora_module_name", type=str, default="model.layers.",
                        help="Name filter for language LoRA targets.")
    parser.add_argument("--vis_lora_dim", type=int, default=0,
                        help="LoRA rank for vision encoder (0 = disabled).")
    parser.add_argument("--vis_lora_module_name", type=str, default="encoder.layers.",
                        help="Name filter for vision LoRA targets.")
    parser.add_argument("--only_optimize_lora", action="store_true",
                        help="Freeze all non-LoRA parameters.")

    parser = deepspeed.add_config_arguments(parser)
    args = parser.parse_args()

    if args.learning_rate_pretraining_components == 0.0:
        args.learning_rate_pretraining_components = args.learning_rate
    assert args.num_warmup_steps >= 0, "--num_warmup_steps must be >= 0"
    if "qwen" in args.vision_model_name_or_path.lower():
        assert args.vis_proj == "baseline", (
            "QWen vision encoder only supports baseline projection"
        )
    return args


def main():
    args = parse_args()
    logger.info("Starting DeepSpeed VisualChat training")
    logger.info("Model: %s + %s", args.lm_model_name_or_path, args.vision_model_name_or_path)
    logger.info("Datasets: %s", args.dataset_names)

    tokenizer = AutoTokenizer.from_pretrained(
        args.lm_model_name_or_path, fast_tokenizer=True
    )
    tokenizer.padding_side = "right"

    model, image_processor, tokenizer = create_dsvl_model_and_transforms(
        text_tokenizer=tokenizer, args=args
    )

    train(args, model, image_processor, tokenizer)
    logger.info("Training complete.")


if __name__ == "__main__":
    main()
