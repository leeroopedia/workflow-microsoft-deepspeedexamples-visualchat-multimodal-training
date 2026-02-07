"""
DeepSpeed Configuration Builders — generate training and evaluation config
dicts programmatically.

Handles ZeRO stages 0–3, FP16/BF16, gradient clipping, hybrid engine, and
optional TensorBoard logging.
"""

from typing import Any


GLOBAL_BATCH_SIZE = 32
MICRO_BATCH_SIZE = 4


def get_train_ds_config(
    args: Any,
    offload: bool = False,
    stage: int = 2,
    enable_hybrid_engine: bool = False,
    inference_tp_size: int = 1,
    release_inference_cache: bool = False,
    pin_parameters: bool = True,
    tp_gather_partition_size: int = 8,
    max_out_tokens: int = 512,
) -> dict:
    """Build a DeepSpeed training configuration dict.

    Args:
        args: Namespace with ``precision`` (``"fp16"`` / ``"bf16"``),
              ``enable_tensorboard``, and ``output_dir``.
        offload: Enable CPU offloading for ZeRO.
        stage: ZeRO optimisation stage (0–3).
    """
    if args.precision == "fp16":
        enable_fp16, enable_bf16 = True, False
    elif args.precision == "bf16":
        enable_fp16, enable_bf16 = False, True
    else:
        raise ValueError(f"Invalid precision: {args.precision}")

    device = "cpu" if offload else "none"
    zero_opt = {
        "stage": stage,
        "offload_param": {"device": device},
        "offload_optimizer": {"device": device},
        "stage3_param_persistence_threshold": 1e4,
        "stage3_max_live_parameters": 3e7,
        "stage3_prefetch_bucket_size": 0,
        "memory_efficient_linear": False,
    }

    config = {
        "train_batch_size": GLOBAL_BATCH_SIZE,
        "train_micro_batch_size_per_gpu": MICRO_BATCH_SIZE,
        "steps_per_print": 10,
        "zero_optimization": zero_opt,
        "zero_allow_untested_optimizer": True,
        "zero_force_ds_cpu_optimizer": False,
        "fp16": {"enabled": enable_fp16, "loss_scale_window": 100},
        "bf16": {"enabled": enable_bf16},
        "gradient_clipping": 1.0,
        "prescale_gradients": False,
        "wall_clock_breakdown": False,
        "hybrid_engine": {
            "enabled": enable_hybrid_engine,
            "max_out_tokens": max_out_tokens,
            "inference_tp_size": inference_tp_size,
            "release_inference_cache": release_inference_cache,
            "pin_parameters": pin_parameters,
            "tp_gather_partition_size": tp_gather_partition_size,
        },
    }

    if getattr(args, "enable_tensorboard", False):
        config["tensorboard"] = {
            "enabled": True,
            "output_path": args.output_dir,
            "job_name": "tb_logging",
        }

    return config


def get_eval_ds_config(offload: bool = False, stage: int = 0) -> dict:
    """Build a lightweight DeepSpeed evaluation configuration."""
    device = "cpu" if offload else "none"
    return {
        "train_batch_size": GLOBAL_BATCH_SIZE,
        "train_micro_batch_size_per_gpu": MICRO_BATCH_SIZE,
        "steps_per_print": 10,
        "zero_optimization": {
            "stage": stage,
            "stage3_param_persistence_threshold": 1e4,
            "offload_param": {"device": device},
            "memory_efficient_linear": False,
        },
        "fp16": {"enabled": True},
        "gradient_clipping": 1.0,
        "prescale_gradients": False,
        "wall_clock_breakdown": False,
    }
