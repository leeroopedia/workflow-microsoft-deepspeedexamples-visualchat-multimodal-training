"""
DeepSpeed VisualChat Language Model (DSVL) — the core multimodal architecture.

Composes a frozen vision encoder, a learnable projection layer, and a
pretrained language decoder into a single ``nn.Module`` that accepts
interleaved image + text inputs and produces language model logits.

Supports three projection types (``baseline``, ``vit``, ``perceiver``), and
implements the token-level merging logic that inserts projected image
embeddings into the language token stream.
"""

import copy
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import CrossEntropyLoss
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    CLIPImageProcessor,
    CLIPVisionModel,
)
from transformers.integrations.deepspeed import HfDeepSpeedConfig

from ..data import dst as DST
from ..data import add_special_token
from .vis_proj import VisProjection_vit, VisProjection_perceiver

logger = logging.getLogger(__name__)


# ── Factory ─────────────────────────────────────────────────────────────────


def create_dsvl_model_and_transforms(
    text_tokenizer=None,
    ds_config: Optional[dict] = None,
    args: Any = None,
) -> Tuple[nn.Module, Any, Any]:
    """Build the full DSVL model, image processor, and tokenizer.

    Args:
        text_tokenizer: Pre-loaded HuggingFace tokenizer.
        ds_config: DeepSpeed configuration dict (enables ZeRO-3 integration).
        args: Namespace with ``vision_model_name_or_path``,
              ``lm_model_name_or_path``, ``vis_proj``, ``max_seq_len``,
              ``enable_mmca_attention``, etc.

    Returns:
        ``(model, image_processor, tokenizer)``
    """
    assert args.vision_model_name_or_path is not None
    assert args.lm_model_name_or_path is not None

    if ds_config is not None and ds_config["zero_optimization"]["stage"] == 3:
        dschf = HfDeepSpeedConfig(ds_config)  # noqa: F841 — signals HF

    lang_config = AutoConfig.from_pretrained(args.lm_model_name_or_path)

    # ── Vision encoder ──────────────────────────────────────────────────
    if "qwen" in args.vision_model_name_or_path.lower():
        vis_config = AutoConfig.from_pretrained(
            "laion/CLIP-ViT-bigG-14-laion2B-39B-b160k"
        )
        vis_config = vis_config.vision_config
        # QWen's modified ViT would be loaded here from extracted weights.
        # For portability we fall back to CLIP; replace with VisionTransformer
        # if you have the extracted qwen_clip weights.
        vis_encoder = CLIPVisionModel.from_pretrained(
            "openai/clip-vit-large-patch14"
        )
        vis_config.hidden_size = 4096
    elif "clip" in args.vision_model_name_or_path.lower():
        vis_encoder = CLIPVisionModel.from_pretrained(args.vision_model_name_or_path)
        vis_config = vis_encoder.config
    else:
        raise ValueError(
            "Supported vision encoders: CLIP variants or QWen-VL. "
            f"Got: {args.vision_model_name_or_path}"
        )

    image_processor = CLIPImageProcessor.from_pretrained(args.vision_model_name_or_path)

    # ── Tokenizer ───────────────────────────────────────────────────────
    tokenizer = add_special_token(text_tokenizer)
    tokenizer.pad_token = tokenizer.eos_token

    # ── Language decoder ────────────────────────────────────────────────
    lang_config.vocab_size = len(tokenizer)

    if ds_config is not None and ds_config["zero_optimization"]["stage"] == 3:
        lang_decoder = AutoModelForCausalLM.from_pretrained(
            args.lm_model_name_or_path, config=lang_config
        )
    else:
        lang_decoder = AutoModelForCausalLM.from_pretrained(
            args.lm_model_name_or_path, config=lang_config, device_map="auto"
        )
    lang_decoder.resize_token_embeddings(len(tokenizer))

    model = DeepSpeedViLModel(
        vis_encoder=vis_encoder,
        lang_decoder=lang_decoder,
        tokenizer=tokenizer,
        vis_config=vis_config,
        lang_config=lang_config,
        max_seq_length=args.max_seq_len,
        args=args,
    )

    return model, image_processor, tokenizer


# ── Model ───────────────────────────────────────────────────────────────────


class DeepSpeedViLModel(nn.Module):
    """Multimodal vision-language model.

    Architecture::

        Image ─→ [vis_encoder] ─→ [projection] ─→ ┐
                                                    ├─→ [lang_decoder] ─→ logits
        Text  ─→ [lang_embed]  ─────────────────→ ┘

    The ``concat`` method handles token-level merging of projected image
    embeddings at the positions marked by ``<image>`` tokens.

    Args:
        vis_encoder: Frozen vision encoder (CLIP / QWen-VL).
        lang_decoder: Pretrained causal language model (e.g. LLaMA-2).
        tokenizer: HuggingFace tokenizer with multimodal special tokens.
        vis_config: Vision encoder configuration.
        lang_config: Language model configuration.
        max_seq_length: Maximum sequence length (including image tokens).
        args: Training arguments namespace.
    """

    def __init__(
        self,
        vis_encoder: nn.Module,
        lang_decoder: nn.Module,
        tokenizer,
        vis_config=None,
        lang_config=None,
        max_seq_length: int = 4096,
        args: Any = None,
    ):
        super().__init__()
        self.vis_encoder = vis_encoder
        self.lang_decoder = lang_decoder
        self.tokenizer = tokenizer
        self.args = args
        self.lang_config = lang_config

        # Resolve special token IDs
        self.DEFAULT_IMAGE_TOKEN_ID = tokenizer.convert_tokens_to_ids(
            DST.DEFAULT_IMAGE_TOKEN
        )

        # Model dimensions
        self.hidden_size = lang_config.hidden_size
        self.vocab_size = len(tokenizer)
        self.max_seq_length = max_seq_length

        # Language embedding (copy from decoder)
        self.lang_embed = self._find_token_embedding()
        self.pos_embedding = None  # Set if the decoder has position embeddings

        # Projection: vision features → language embedding space
        self.projection = self._build_projection(vis_config, self.hidden_size)

        # Freeze base encoders; keep projection and embedding trainable
        self.vis_encoder.requires_grad_(False)
        self.lang_decoder.requires_grad_(False)
        self.lang_embed.requires_grad_(True)
        self.projection.requires_grad_(True)

        self.padding_embedding: Optional[torch.Tensor] = None
        self.vis_encoder_update: Optional[bool] = None

    # ── Initialisation helpers ──────────────────────────────────────────

    def _find_token_embedding(self) -> nn.Embedding:
        """Extract the token embedding from the language decoder."""
        for _, module in self.lang_decoder.named_modules():
            if isinstance(module, nn.Embedding):
                try:
                    rows = module.weight.ds_shape[0]
                except AttributeError:
                    rows = module.weight.size(0)
                if rows == self.vocab_size:
                    return copy.deepcopy(module)
        logger.warning("Token embedding not found; initialising randomly.")
        return nn.Embedding(self.vocab_size, self.hidden_size)

    def _build_projection(self, vis_config, lang_dim: int) -> nn.Module:
        proj_type = getattr(self.args, "vis_proj", "baseline")
        if proj_type == "vit":
            return VisProjection_vit(vis_config, lang_dim=lang_dim)
        elif proj_type == "perceiver":
            return VisProjection_perceiver(vis_config, lang_dim=lang_dim)
        else:  # baseline
            return nn.Sequential(
                nn.Linear(vis_config.hidden_size, lang_dim),
                nn.LayerNorm(lang_dim, eps=1e-12),
            )

    # ── Token merging ───────────────────────────────────────────────────

    def concat(
        self,
        img_proj: torch.Tensor,
        lang: torch.Tensor,
        attention_mask: torch.Tensor,
        input_labels: torch.Tensor,
        image_num: List[int],
        do_generation: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Insert projected image embeddings at ``<image>`` token positions.

        Returns:
            ``(hidden_states, attention_mask, labels)`` — all padded to a
            common length across the batch.
        """
        output_lang, output_attn, output_labels = [], [], []

        def _split(tensor, sizes):
            out, pos = [], 0
            for s in sizes:
                out.append(tensor[pos : pos + s])
                pos += s
            return out

        img_proj = _split(img_proj, image_num)

        for idx in range(len(img_proj)):
            cur_img = img_proj[idx]
            cur_lang = lang[idx]
            cur_attn = attention_mask[idx]
            cur_labels = input_labels[idx]

            img_positions = cur_lang.eq(self.DEFAULT_IMAGE_TOKEN_ID).nonzero(as_tuple=True)[0]
            assert len(img_positions) == image_num[idx]
            if len(img_positions) == 0:
                continue

            cur_lang = self.lang_embed(cur_lang)

            for img_i, img_pos in zip(
                cur_img, torch.flip(img_positions, dims=(0,))
            ):
                pre = cur_lang[:img_pos]
                post = cur_lang[img_pos + 1 :]
                cur_lang = torch.cat((pre, img_i, post), dim=0)

                pre_attn = cur_attn[:img_pos]
                post_attn = cur_attn[img_pos + 1 :]
                cur_attn = torch.cat(
                    (pre_attn, 2 * torch.ones_like(img_i[:, 0]), post_attn), dim=0
                )

                pre_lbl = cur_labels[:img_pos]
                post_lbl = cur_labels[img_pos + 1 :]
                cur_labels = torch.cat(
                    (
                        pre_lbl.long(),
                        DST.DEFAULT_LABEL_PADDING_NUM * torch.ones_like(img_i[:, 0], dtype=torch.long),
                        post_lbl,
                    ),
                    dim=0,
                )

            output_lang.append(cur_lang.unsqueeze(0))
            output_attn.append(cur_attn.unsqueeze(0))
            output_labels.append(cur_labels.unsqueeze(0))

        # Lazy-init padding embedding
        if self.padding_embedding is None:
            with torch.no_grad():
                self.padding_embedding = (
                    self.lang_embed(
                        torch.tensor(self.tokenizer.pad_token_id)
                        .to(lang.device)
                        .unsqueeze(0)
                    )
                    .unsqueeze(0)
                    .detach()
                )

        def _pad(tensors, pad_val, pad_vec=False):
            max_len = max(t.size(1) for t in tensors)
            if not do_generation:
                max_len = int(np.ceil(max_len / 8) * 8)
            padded = []
            for t in tensors:
                diff = max_len - t.size(1)
                if diff > 0:
                    if pad_vec:
                        t = torch.cat([t] + [self.padding_embedding] * diff, dim=1)
                    else:
                        t = F.pad(t, (0, diff), value=pad_val)
                padded.append(t)
            return padded

        output_lang = _pad(output_lang, self.tokenizer.pad_token_id, pad_vec=True)
        output_attn = _pad(output_attn, 0)
        output_labels = _pad(output_labels, DST.DEFAULT_LABEL_PADDING_NUM)

        return (
            torch.cat(output_lang, dim=0),
            torch.cat(output_attn, dim=0),
            torch.cat(output_labels, dim=0),
        )

    # ── Forward / Generate ──────────────────────────────────────────────

    def forward(
        self,
        img: torch.Tensor,
        lang: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        input_labels: Optional[torch.Tensor] = None,
        image_num: Optional[List[int]] = None,
        past_key_values=None,
        use_cache: bool = False,
        **kwargs,
    ) -> List[torch.Tensor]:
        """Training forward pass.

        Returns:
            ``[loss]`` — cross-entropy loss on non-masked label positions.
        """
        assert attention_mask is not None
        assert input_labels is not None

        # Determine once whether the vision encoder is being updated
        if self.vis_encoder_update is None:
            self.vis_encoder_update = any(
                p.requires_grad for p in self.vis_encoder.parameters()
            )

        # Vision encoding
        if self.vis_encoder_update:
            img_feature = self.vis_encoder(img)
        else:
            with torch.no_grad():
                img_feature = self.vis_encoder(img)
        if not isinstance(img_feature, torch.Tensor):
            img_feature = img_feature.last_hidden_state

        img_proj = self.projection(img_feature)

        hidden_states, attention_mask, labels = self.concat(
            img_proj, lang, attention_mask, input_labels, image_num
        )

        logits = self.lang_decoder(
            input_ids=None,
            inputs_embeds=hidden_states,
            attention_mask=attention_mask,
            labels=None,
            past_key_values=past_key_values,
            use_cache=use_cache,
            return_dict=True,
        ).logits

        logits_shift = logits[..., :-1, :].contiguous().view(-1, self.vocab_size)
        labels_shift = labels[..., 1:].contiguous().to(logits_shift.device).view(-1)

        labels_index = labels_shift != -100
        if torch.sum(labels_index) == 0:
            logits_shift = logits_shift[-2:, :].contiguous()
            labels_shift = labels_shift[-2:].contiguous()
        else:
            logits_shift = logits_shift[labels_index, :].contiguous()
            labels_shift = labels_shift[labels_index].contiguous()

        loss = CrossEntropyLoss()(logits_shift, labels_shift)
        return [loss]

    @torch.no_grad()
    def generate(
        self,
        img: torch.Tensor,
        lang: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        input_labels: Optional[torch.Tensor] = None,
        generation_length: int = 128,
        generation_kwargs: Optional[dict] = None,
    ) -> Tuple[torch.Tensor, str]:
        """Generate text conditioned on images and a text prompt.

        Args:
            img: Preprocessed image tensor.
            lang: Tokenized text prompt.
            generation_length: Maximum new tokens to generate.
            generation_kwargs: Extra ``model.generate()`` parameters.

        Returns:
            ``(token_ids, decoded_text)``
        """
        if generation_kwargs is None:
            generation_kwargs = {}
        assert lang.size(0) == 1, "Batch-size > 1 not supported for generation."

        attention_mask = torch.ones_like(lang)
        input_labels = torch.ones_like(lang)

        img_feature = self.vis_encoder(img)
        if not isinstance(img_feature, torch.Tensor):
            img_feature = img_feature.last_hidden_state
        img_proj = self.projection(img_feature)

        hidden_states, attention_mask, _ = self.concat(
            img_proj, lang, attention_mask, input_labels,
            image_num=[img.size(0)], do_generation=True,
        )

        output = self.lang_decoder.generate(
            input_ids=None,
            inputs_embeds=hidden_states,
            attention_mask=attention_mask,
            pad_token_id=self.tokenizer.pad_token_id,
            max_new_tokens=generation_length,
            **generation_kwargs,
        )
        decoded = self.tokenizer.batch_decode(output, skip_special_tokens=True)[0]
        return output, decoded

    def gradient_checkpointing_enable(self):
        """Enable gradient checkpointing for both sub-models."""
        self.vis_encoder.gradient_checkpointing_enable()
        self.lang_decoder.gradient_checkpointing_enable()
