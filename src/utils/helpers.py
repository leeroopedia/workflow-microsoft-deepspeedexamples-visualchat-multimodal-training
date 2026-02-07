"""
General-purpose helpers for distributed training, model saving, and
reproducibility.
"""

import json
import os
import random
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch import nn
from transformers import set_seed

import deepspeed
from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus


def print_rank_0(msg: Any, rank: Optional[int] = None) -> None:
    """Print only on rank 0."""
    if rank is not None and rank <= 0:
        print(msg)
    elif is_rank_0():
        print(msg)


def is_rank_0() -> bool:
    if torch.distributed.is_initialized():
        return torch.distributed.get_rank() == 0
    return True


def get_rank() -> int:
    if torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return 0


def to_device(batch: dict, device) -> dict:
    """Move a batch dict to *device*, skipping non-tensor values."""
    output = {}
    for k, v in batch.items():
        try:
            output[k] = v.to(device)
        except (AttributeError, TypeError):
            output[k] = v
    return output


class MovingAverage:
    """Simple running mean tracker."""

    def __init__(self):
        self.count = 0
        self.total = 0.0
        self.mean = 0.0

    def update(self, num: float) -> float:
        self.total += num
        self.count += 1
        self.mean = self.total / self.count
        return self.mean


def set_random_seed(seed: Optional[int]) -> None:
    """Set seeds for reproducibility across all relevant libraries."""
    if seed is not None:
        set_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def get_all_reduce_mean(tensor: torch.Tensor) -> torch.Tensor:
    """All-reduce *tensor* and return the mean across ranks."""
    torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.SUM)
    return tensor / torch.distributed.get_world_size()


def get_optimizer_grouped_parameters(
    model: nn.Module,
    weight_decay: float,
    no_decay_name_list: Optional[List[str]] = None,
    small_learning_rate_list: Optional[List[str]] = None,
    small_lr: float = 1e-4,
) -> list:
    """Group model parameters for differentiated weight decay and LR.

    Creates four groups:
    1. Normal LR + weight decay
    2. Normal LR + no weight decay
    3. Small LR + weight decay  (embedding-like)
    4. Small LR + no weight decay
    """
    if no_decay_name_list is None:
        no_decay_name_list = ["bias", "LayerNorm.weight"]
    if small_learning_rate_list is None:
        small_learning_rate_list = ["embed"]

    return [
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if (
                    not any(nd in n for nd in no_decay_name_list)
                    and not any(nd in n for nd in small_learning_rate_list)
                    and p.requires_grad
                )
            ],
            "weight_decay": weight_decay,
        },
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if (
                    any(nd in n for nd in no_decay_name_list)
                    and not any(nd in n for nd in small_learning_rate_list)
                    and p.requires_grad
                )
            ],
            "weight_decay": 0.0,
        },
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if (
                    not any(nd in n for nd in no_decay_name_list)
                    and any(nd in n for nd in small_learning_rate_list)
                    and p.requires_grad
                )
            ],
            "weight_decay": weight_decay,
            "lr": small_lr,
        },
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if (
                    any(nd in n for nd in no_decay_name_list)
                    and any(nd in n for nd in small_learning_rate_list)
                    and p.requires_grad
                )
            ],
            "weight_decay": 0.0,
            "lr": small_lr,
        },
    ]


def _z3_params_to_fetch(param_list):
    return [
        p
        for p in param_list
        if hasattr(p, "ds_id") and p.ds_status == ZeroParamStatus.NOT_AVAILABLE
    ]


def save_hf_format(model, tokenizer, args, sub_folder: str = "") -> None:
    """Save model in HuggingFace format (``pytorch_model.bin`` + ``config.json``)."""
    model_to_save = model.module if hasattr(model, "module") else model
    output_dir = os.path.join(args.output_dir, sub_folder)
    os.makedirs(output_dir, exist_ok=True)

    torch.save(model_to_save.state_dict(), os.path.join(output_dir, "pytorch_model.bin"))
    try:
        model_to_save.config.to_json_file(os.path.join(output_dir, "config.json"))
    except AttributeError:
        torch.save(vars(args), os.path.join(output_dir, "train_args.pt"))
    tokenizer.save_pretrained(output_dir)


def save_zero_three_model(
    model_ema,
    global_rank: int,
    save_dir: str,
    zero_stage: int = 0,
    sub_folder: str = "",
) -> None:
    """Save a ZeRO-3 model by gathering partitioned parameters."""
    zero_stage_3 = zero_stage == 3
    output_dir = os.path.join(save_dir, sub_folder)
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, "pytorch_model.bin")

    model_to_save = model_ema.module if hasattr(model_ema, "module") else model_ema

    if not zero_stage_3:
        if global_rank == 0:
            torch.save(model_to_save.state_dict(), output_file)
    else:
        state = {}
        for k, v in model_to_save.named_parameters():
            if hasattr(v, "ds_id"):
                with deepspeed.zero.GatheredParameters(
                    _z3_params_to_fetch([v]), enabled=True
                ):
                    v_p = v.data.clone().detach().cpu()
            else:
                v_p = v.cpu()
            if global_rank == 0 and "lora" not in k:
                state[k] = v_p
        if global_rank == 0:
            torch.save(state, output_file)
        del state
