"""
LoRA (Low-Rank Adaptation) — parameter-efficient fine-tuning for linear layers.

Implements ``LinearLayer_LoRA``, a drop-in wrapper that adds a low-rank
decomposition to an existing ``nn.Linear`` weight, plus helper functions
for converting, fusing, and freezing LoRA parameters.

Reference: Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models", 2021.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

import deepspeed
from deepspeed.compression.helper import recursive_getattr, recursive_setattr


class LinearLayer_LoRA(nn.Module):
    """Linear layer wrapped with LoRA low-rank adapters.

    Args:
        weight: Original weight tensor from the base ``nn.Linear``.
        lora_dim: Rank of the low-rank decomposition.
        lora_scaling: Scaling factor for the LoRA output.
        lora_droppout: Dropout probability on the LoRA path.
        bias: Optional bias tensor from the base ``nn.Linear``.
    """

    def __init__(
        self,
        weight: torch.Tensor,
        lora_dim: int = 0,
        lora_scaling: float = 1.0,
        lora_droppout: float = 0.0,
        bias=None,
    ):
        super().__init__()
        self.weight = weight
        self.bias = bias

        if lora_dim <= 0:
            raise ValueError("LoRA reduced dim must be > 0")

        try:
            rows, columns = weight.ds_shape  # ZeRO Stage 3
        except AttributeError:
            rows, columns = weight.shape

        self.lora_right_weight = nn.Parameter(torch.zeros(columns, lora_dim))
        self.lora_left_weight = nn.Parameter(torch.zeros(lora_dim, rows))
        self.lora_scaling = lora_scaling / lora_dim

        self.lora_dropout = (
            nn.Dropout(lora_droppout) if lora_droppout > 0 else nn.Identity()
        )

        self.reset_parameters()
        self.weight.requires_grad = False
        self.fuse_lora = False

    def eval(self):
        self.lora_dropout.eval()

    def train(self, mode: bool = True):
        self.lora_dropout.train(mode)

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.lora_right_weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_left_weight)

    def fuse_lora_weight(self):
        """Merge LoRA weights into the base weight matrix."""
        if not self.fuse_lora:
            self.weight.data += self.lora_scaling * torch.matmul(
                self.lora_left_weight.t(), self.lora_right_weight.t()
            )
        self.fuse_lora = True

    def unfuse_lora_weight(self):
        """Remove fused LoRA contribution from the base weight."""
        if self.fuse_lora:
            self.weight.data -= self.lora_scaling * torch.matmul(
                self.lora_left_weight.t(), self.lora_right_weight.t()
            )
        self.fuse_lora = False

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.fuse_lora:
            return F.linear(input, self.weight, self.bias)
        return F.linear(input, self.weight, self.bias) + (
            self.lora_dropout(input) @ self.lora_right_weight @ self.lora_left_weight
        ) * self.lora_scaling


# ── Conversion helpers ──────────────────────────────────────────────────────


def convert_linear_layer_to_lora(
    model: nn.Module,
    part_module_name: str,
    lora_dim: int = 0,
    lora_scaling: float = 1.0,
    lora_droppout: float = 0.0,
) -> nn.Module:
    """Replace matching ``nn.Linear`` layers with ``LinearLayer_LoRA``."""
    names = [
        name
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear) and part_module_name in name
    ]
    for name in names:
        module = recursive_getattr(model, name)
        tmp = LinearLayer_LoRA(
            module.weight, lora_dim, lora_scaling, lora_droppout, module.bias
        ).to(module.weight.device).to(module.weight.dtype)
        recursive_setattr(model, name, tmp)
    return model


def _z3_params_to_fetch(param_list):
    return [
        p
        for p in param_list
        if hasattr(p, "ds_id")
        and p.ds_status
        == deepspeed.runtime.zero.partition_parameters.ZeroParamStatus.NOT_AVAILABLE
    ]


def convert_lora_to_linear_layer(model: nn.Module, fuse_lora: bool = True) -> nn.Module:
    """Fuse or un-fuse LoRA weights across the model."""
    names = [
        name
        for name, module in model.named_modules()
        if isinstance(module, LinearLayer_LoRA)
    ]
    for name in names:
        module = recursive_getattr(model, name)
        zero_stage_3 = hasattr(module.weight, "ds_id")
        with deepspeed.zero.GatheredParameters(
            _z3_params_to_fetch(
                [module.weight, module.bias, module.lora_left_weight, module.lora_right_weight]
            ),
            modifier_rank=0,
            enabled=zero_stage_3,
        ):
            if fuse_lora:
                module.fuse_lora_weight()
            else:
                module.unfuse_lora_weight()
    return model


def fuse_lora(model: nn.Module) -> nn.Module:
    """Fuse LoRA adapters into base weights."""
    return convert_lora_to_linear_layer(model, fuse_lora=True)


def unfuse_lora(model: nn.Module) -> nn.Module:
    """Remove fused LoRA from base weights."""
    return convert_lora_to_linear_layer(model, fuse_lora=False)


def only_optimize_lora_parameters(model: nn.Module) -> nn.Module:
    """Freeze all parameters except LoRA adapter weights."""
    for name, param in model.named_parameters():
        param.requires_grad = "lora_right_weight" in name or "lora_left_weight" in name
    return model
