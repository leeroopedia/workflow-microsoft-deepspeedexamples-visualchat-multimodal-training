# DeepSpeed VisualChat — Multimodal Vision-Language Training

> Train a multimodal chat model that can see and discuss images in multi-round conversations, powered by DeepSpeed distributed training.

## Overview

### What is this?

This workflow trains a vision-language model that combines a pretrained image encoder (CLIP or QWen-VL) with a large language model (LLaMA-2) to create an AI assistant that can understand images and respond in natural language. The model handles multi-image, multi-turn conversations — you can show it several pictures and ask follow-up questions across multiple rounds.

### Why use this?

Building a multimodal chat model from scratch requires solving several hard problems: bridging the gap between vision and language representations, training efficiently on limited GPU memory, and blending diverse image-text datasets. This workflow solves all of these with:

- **Projection layers** that map vision features into the language model's space (linear, ViT, or perceiver-based)
- **LoRA adapters** for parameter-efficient fine-tuning (train <1% of parameters)
- **DeepSpeed ZeRO** (stages 0–3) for distributed training across multiple GPUs
- **13+ built-in datasets** covering VQA, captioning, dialogue, and multi-image scenarios

### When to use this?

Use this workflow when you want to:

- Create a visual chat assistant from a pretrained LLM
- Fine-tune a vision-language model on custom image-text data
- Train multimodal models on limited GPU hardware using DeepSpeed memory optimisation
- Experiment with different vision-language architectures (projection types, LoRA ranks)

**Example use cases:**

- Building a customer-support bot that can interpret product screenshots
- Training a medical imaging assistant that discusses X-rays or scans
- Creating a visual tutoring system that explains diagrams and charts

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA 11.7+ with at least one NVIDIA GPU (16 GB+ VRAM recommended)
- Access to a HuggingFace LLaMA-2 model (requires license acceptance)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-microsoft-deepspeedexamples-visualchat-multimodal-training.git
cd workflow-microsoft-deepspeedexamples-visualchat-multimodal-training
pip install -r requirements.txt
```

### Basic Usage

```bash
# Single-GPU training with default settings
python scripts/train.py \
    --lm_model_name_or_path meta-llama/Llama-2-7b-hf \
    --dataset_names minigpt4 \
    --output_dir ./output

# Multi-GPU training with DeepSpeed
deepspeed --num_gpus 4 scripts/train.py \
    --lm_model_name_or_path meta-llama/Llama-2-7b-hf \
    --vision_model_name_or_path openai/clip-vit-large-patch14 \
    --dataset_names llava minigpt4 \
    --dataset_samples all 5000 \
    --zero_stage 2 \
    --precision fp16 \
    --lang_lora_dim 128 \
    --only_optimize_lora \
    --num_train_epochs 6 \
    --output_dir ./output
```

---

## Project Structure

```
workflow-microsoft-deepspeedexamples-visualchat-multimodal-training/
├── README.md
├── requirements.txt
├── config/
│   └── default.yaml              # Default hyperparameters and settings
├── src/
│   ├── data/
│   │   ├── dst.py                # DeepSpeed Template: special tokens and prompts
│   │   ├── vqa_dataset.py        # Base VQA dataset with multi-image support
│   │   ├── dataset_builder.py    # Factory for 13+ supported datasets
│   │   └── collator.py           # Batch padding and dataset splitting
│   ├── models/
│   │   ├── dsvl_model.py         # Core DSVL model (vision + projection + LLM)
│   │   ├── vis_proj.py           # Vision projection layers (ViT, perceiver)
│   │   └── lora.py               # LoRA low-rank adapters
│   ├── training/
│   │   ├── trainer.py            # Training loop with eval and checkpointing
│   │   └── ds_config.py          # DeepSpeed config builders (ZeRO, FP16/BF16)
│   └── utils/
│       └── helpers.py            # Distributed helpers, seeding, model saving
├── scripts/
│   ├── train.py                  # Main training entry point
│   └── chat.py                   # Interactive multi-round visual chat
└── helpers/
    └── extract_qwen_vl.py        # Extract QWen-VL vision encoder weights
```

**Why this structure?** The repository follows standard ML training conventions: `src/` separates concerns by responsibility (data, models, training, utils), `scripts/` provides clear entry points, and `config/` externalises hyperparameters. This layout scales naturally as datasets or model variants are added.

---

## Configuration

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--lm_model_name_or_path` | HuggingFace language model | (required) |
| `--vision_model_name_or_path` | Vision encoder model | `openai/clip-vit-large-patch14` |
| `--vis_proj` | Projection type: `baseline`, `vit`, `perceiver` | `baseline` |
| `--dataset_names` | Space-separated dataset names | `minigpt4` |
| `--dataset_samples` | Samples per dataset (`all` or integer) | `all` |
| `--lang_lora_dim` | LoRA rank for language model (0 = disabled) | `0` |
| `--vis_lora_dim` | LoRA rank for vision encoder (0 = disabled) | `0` |
| `--only_optimize_lora` | Freeze all non-LoRA parameters | `false` |
| `--zero_stage` | DeepSpeed ZeRO stage (0–3) | `0` |
| `--precision` | `fp16` or `bf16` | `fp16` |
| `--num_train_epochs` | Training epochs | `6` |
| `--learning_rate` | Initial learning rate | `1e-3` |
| `--max_seq_len` | Max sequence length (including image tokens) | `4096` |
| `--gradient_checkpointing` | Enable gradient checkpointing | `false` |

### Supported Datasets

| Name | Description |
|------|-------------|
| `aokvqa` | A-OKVQA visual question answering |
| `coco_caption` | COCO image captioning |
| `llava` | LLaVA instruction-following |
| `llava_dial` | LLaVA multi-turn dialogue |
| `llava_otter_blend` | Blended LLaVA + Otter data |
| `minigpt4` | MiniGPT-4 CC-SBU alignment data |
| `ocr_vqa` | OCR-based visual QA |
| `otter_mimicit_cgd/sd/sn/tvc/vst` | MIMIC-IT multi-image scenarios |
| `sparkles_dialogue` | Sparkles multi-image dialogue |

---

## Detailed Usage

### Step 1: Vision Encoder Setup

The default CLIP encoder works out of the box. For QWen-VL:

```bash
python helpers/extract_qwen_vl.py \
    --model_name Qwen/Qwen-VL-Chat \
    --output_dir ./qwen_clip
```

Then use `--vision_model_name_or_path ./qwen_clip`.

### Step 2: Training with LoRA

For parameter-efficient fine-tuning (recommended for large models):

```bash
deepspeed --num_gpus 4 scripts/train.py \
    --lm_model_name_or_path meta-llama/Llama-2-7b-hf \
    --lang_lora_dim 128 \
    --only_optimize_lora \
    --vis_proj perceiver \
    --zero_stage 2 \
    --output_dir ./output
```

### Step 3: Interactive Chat

After training, run the chat interface:

```bash
python scripts/chat.py \
    --lm_model_name_or_path meta-llama/Llama-2-7b-hf \
    --checkpoint_path ./output/epoch-5 \
    --vis_proj baseline
```

### Advanced: Multi-Dataset Blending

Train on multiple datasets simultaneously with per-dataset sample limits:

```bash
deepspeed --num_gpus 8 scripts/train.py \
    --lm_model_name_or_path meta-llama/Llama-2-13b-hf \
    --dataset_names llava coco_caption aokvqa ocr_vqa \
    --dataset_samples all 10000 5000 all \
    --max_num_image_per_sample 4 \
    --zero_stage 3 \
    --precision bf16 \
    --output_dir ./output
```

---

## Architecture

```
Image(s) ──→ [Vision Encoder] ──→ [Projection Layer] ──→ ┐
                  (frozen)           (trainable)          │
                                                          ├──→ [Language Decoder] ──→ Text
Text     ──→ [Token Embedding] ────────────────────────→ ┘     (LoRA-adapted)
                 (trainable)
```

The model merges projected image embeddings at `<image>` token positions in the text stream. During training, the vision encoder is frozen, the projection layer and token embeddings are fully trained, and the language decoder is optionally adapted via LoRA.

---

## References

- [DeepSpeed-VisualChat (Microsoft)](https://github.com/microsoft/DeepSpeedExamples/tree/master/applications/DeepSpeed-VisualChat)
- [DeepSpeed Documentation](https://www.deepspeed.ai)
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [LLaVA: Visual Instruction Tuning](https://arxiv.org/abs/2304.08485)

---

## License

This project is released under the Apache-2.0 License. See the original [DeepSpeedExamples](https://github.com/microsoft/DeepSpeedExamples) repository for upstream licensing.
