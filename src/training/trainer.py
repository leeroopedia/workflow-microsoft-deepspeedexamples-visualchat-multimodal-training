"""
Training Loop — orchestrates distributed multimodal training with DeepSpeed.

Handles epoch iteration, forward/backward passes, evaluation, LoRA
fusion/un-fusion, and checkpoint saving (both HuggingFace format and
DeepSpeed zero-stage-3 format).
"""

import logging
import math
import os
import random
from typing import Any, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from transformers import AdamW, get_scheduler

import deepspeed

from ..data import (
    DataCollatorPadToMaxLen,
    build_dataset,
    shuffle_dataset,
    split_dataset,
)
from ..models.lora import (
    convert_linear_layer_to_lora,
    fuse_lora,
    only_optimize_lora_parameters,
    unfuse_lora,
)
from ..utils.helpers import (
    get_all_reduce_mean,
    get_optimizer_grouped_parameters,
    print_rank_0,
    save_hf_format,
    save_zero_three_model,
    set_random_seed,
    to_device,
)
from .ds_config import get_train_ds_config

logger = logging.getLogger(__name__)


def _evaluation(model, eval_dataloader, device, global_rank: int) -> float:
    """Run evaluation and return average loss."""
    model.eval()
    acc_loss = 0.0
    for step, batch in enumerate(eval_dataloader):
        with torch.no_grad():
            batch = to_device(batch, device)
            loss = model(
                batch["image"].half(),
                batch["input_ids"],
                attention_mask=batch["attention_mask"],
                input_labels=batch["labels"],
                image_num=batch["image_num"],
            )[0]
        acc_loss += loss
    model.train()
    acc_loss = get_all_reduce_mean(acc_loss).item()
    ave_loss = acc_loss / (step + 1)
    print_rank_0(f"Eval average loss: {ave_loss}", global_rank)
    return ave_loss


def train(args: Any, model, image_processor, tokenizer) -> None:
    """Main training entry point.

    Args:
        args: Parsed argument namespace.
        model: ``DeepSpeedViLModel`` instance.
        image_processor: Vision preprocessor.
        tokenizer: HuggingFace tokenizer.
    """
    device = (
        torch.device("cuda")
        if args.local_rank == -1
        else torch.device("cuda", args.local_rank)
    )
    if args.local_rank != -1:
        torch.cuda.set_device(args.local_rank)
        deepspeed.init_distributed()

    args.global_rank = torch.distributed.get_rank()

    # ── DeepSpeed config ────────────────────────────────────────────────
    ds_config = get_train_ds_config(args, offload=False, stage=args.zero_stage)
    ds_config["train_micro_batch_size_per_gpu"] = args.per_device_train_batch_size
    ds_config["train_batch_size"] = (
        args.per_device_train_batch_size
        * torch.distributed.get_world_size()
        * args.gradient_accumulation_steps
    )

    set_random_seed(args.seed)
    torch.distributed.barrier()

    # ── LoRA ────────────────────────────────────────────────────────────
    if args.lang_lora_dim > 0:
        model.lang_decoder = convert_linear_layer_to_lora(
            model.lang_decoder, args.lang_lora_module_name, args.lang_lora_dim
        )
        if args.only_optimize_lora:
            model.lang_decoder = only_optimize_lora_parameters(model.lang_decoder)

    if args.vis_lora_dim > 0:
        model.vis_encoder = convert_linear_layer_to_lora(
            model.vis_encoder, args.vis_lora_module_name, args.vis_lora_dim
        )
        if args.only_optimize_lora:
            model.vis_encoder = only_optimize_lora_parameters(model.vis_encoder)

    print_rank_0(model, args.global_rank)

    # ── Data ────────────────────────────────────────────────────────────
    if len(args.dataset_samples) < len(args.dataset_names):
        args.dataset_samples = [args.dataset_samples[0]] * len(args.dataset_names)
    if len(args.dataset_concatenate_samples) < len(args.dataset_names):
        args.dataset_concatenate_samples = [args.dataset_concatenate_samples[0]] * len(
            args.dataset_names
        )
    args.dataset_concatenate_samples = [int(i) for i in args.dataset_concatenate_samples]

    dataset = build_dataset(
        args.data_path,
        args.data_debug_path,
        args.dataset_names,
        args.dataset_samples,
        args.dataset_concatenate_samples,
        args.max_num_image_per_sample,
        vis_processor=image_processor,
        tokenizer=tokenizer,
    )

    np_rng = np.random.RandomState(seed=args.seed)
    dataset = shuffle_dataset(dataset, np_rng)
    train_dataset, eval_dataset = split_dataset(dataset, args.data_train_split_ratio)

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.per_device_train_batch_size,
        sampler=DistributedSampler(train_dataset, shuffle=True, drop_last=True),
        collate_fn=DataCollatorPadToMaxLen(args.max_seq_len, tokenizer.pad_token_id),
    )
    eval_dataloader = DataLoader(
        eval_dataset,
        batch_size=args.per_device_eval_batch_size,
        sampler=DistributedSampler(eval_dataset, shuffle=False),
        collate_fn=DataCollatorPadToMaxLen(args.max_seq_len, tokenizer.pad_token_id),
    )

    # ── Optimiser & Scheduler ───────────────────────────────────────────
    opt_params = get_optimizer_grouped_parameters(
        model, args.weight_decay, small_lr=args.learning_rate_pretraining_components
    )
    optimizer = AdamW(opt_params, lr=args.learning_rate, betas=(0.9, 0.95))

    num_update_steps_per_epoch = math.ceil(
        len(train_dataloader) / args.gradient_accumulation_steps
    )
    if args.num_warmup_steps <= 1:
        args.num_warmup_steps = int(
            args.num_warmup_steps * args.num_train_epochs * num_update_steps_per_epoch
        )
    else:
        args.num_warmup_steps = int(args.num_warmup_steps)

    lr_scheduler = get_scheduler(
        name=args.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=args.num_warmup_steps,
        num_training_steps=args.num_train_epochs * num_update_steps_per_epoch,
    )

    # ── DeepSpeed init ──────────────────────────────────────────────────
    model, optimizer, _, lr_scheduler = deepspeed.initialize(
        model=model,
        optimizer=optimizer,
        args=args,
        config=ds_config,
        lr_scheduler=lr_scheduler,
        dist_init_required=True,
    )

    # ── Resume from checkpoint ──────────────────────────────────────────
    start_epoch = 0
    best_loss = 1e6
    if args.output_dir and os.path.exists(os.path.join(args.output_dir, "latest")):
        _, client_state = model.load_checkpoint(args.output_dir)
        start_epoch = client_state["epoch"]
        best_loss = client_state["best_loss"]
        random.setstate(client_state["random_rng_state"])
        np.random.set_state(client_state["np_rng_state"])
        torch.set_rng_state(client_state["torch_rng_state"])
        torch.cuda.set_rng_state(client_state["torch_cuda_rng_state"])

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    # ── Training loop ───────────────────────────────────────────────────
    if start_epoch == 0:
        print_rank_0("***** Before training *****", args.global_rank)
        _evaluation(model, eval_dataloader, device, args.global_rank)

    print_rank_0("***** Running training *****", args.global_rank)
    for epoch in range(start_epoch, args.num_train_epochs):
        print_rank_0(
            f"Epoch {epoch + 1}/{args.num_train_epochs}, "
            f"Total micro-batches: {len(train_dataloader)}",
            args.global_rank,
        )
        model.train()
        acc_loss = 0.0
        for step, batch in enumerate(train_dataloader):
            batch = to_device(batch, device)
            loss = model(
                batch["image"].half(),
                batch["input_ids"],
                attention_mask=batch["attention_mask"],
                input_labels=batch["labels"],
                image_num=batch["image_num"],
            )[0]
            acc_loss += loss.detach().clone()
            model.backward(loss)
            model.step()

        model.tput_timer.update_epoch_count()
        acc_loss = get_all_reduce_mean(acc_loss).item()
        print_rank_0(
            f"Epoch {epoch + 1}, average loss: {acc_loss / max(step, 1)}",
            args.global_rank,
        )

        eval_loss = _evaluation(model, eval_dataloader, device, args.global_rank)
        if eval_loss < best_loss:
            best_loss = eval_loss

        # ── Save checkpoint ─────────────────────────────────────────────
        model = fuse_lora(model)
        if args.global_rank == 0 and args.output_dir:
            save_hf_format(model, tokenizer, args, f"epoch-{epoch}")
        if args.zero_stage == 3 and args.output_dir:
            save_zero_three_model(
                model,
                args.global_rank,
                args.output_dir,
                zero_stage=args.zero_stage,
                sub_folder=f"epoch-{epoch}",
            )
        model = unfuse_lora(model)

        if args.output_dir:
            client_state = {
                "random_rng_state": random.getstate(),
                "np_rng_state": np.random.get_state(),
                "torch_rng_state": torch.get_rng_state(),
                "torch_cuda_rng_state": torch.cuda.get_rng_state(),
                "epoch": epoch + 1,
                "best_loss": best_loss,
            }
            model.save_checkpoint(args.output_dir, client_state=client_state)
