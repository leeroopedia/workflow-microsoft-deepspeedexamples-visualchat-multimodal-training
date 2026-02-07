#!/usr/bin/env python3
"""
Interactive multi-round visual chat with a trained DSVL model.

Loads a checkpoint and provides a CLI for multi-turn, multi-image
conversations.

Usage:
    python scripts/chat.py \
        --lm_model_name_or_path meta-llama/Llama-2-7b-hf \
        --checkpoint_path ./output/epoch-5 \
        --vis_proj baseline

    python scripts/chat.py --help
"""

import argparse
import logging
import os
import re
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
from PIL import Image
from transformers import AutoTokenizer

from src.models import create_dsvl_model_and_transforms
from src.data import dst as DST

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactive visual chat with a trained DSVL model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--lm_model_name_or_path", type=str, required=True,
                        help="HuggingFace language model name or path.")
    parser.add_argument("--vision_model_name_or_path", type=str,
                        default="openai/clip-vit-large-patch14")
    parser.add_argument("--checkpoint_path", type=str, default=None,
                        help="Path to trained model checkpoint.")
    parser.add_argument("--max_seq_len", type=int, default=4096)
    parser.add_argument("--generation_length_per_round", type=int, default=256,
                        help="Maximum new tokens per conversation round.")
    parser.add_argument("--enable_mmca_attention", action="store_true")
    parser.add_argument("--vis_proj", type=str, default="baseline",
                        choices=["baseline", "vit", "perceiver"])
    return parser.parse_args()


def get_user_text() -> tuple:
    text = input("\033[92mEnter text (type 'quit' to exit, 'clear' to reset): \033[0m")
    return text, text == "quit", text == "clear"


def get_user_images() -> tuple:
    text = input("\033[94mEnter image path(s) separated by space ('na' for none): \033[0m")
    return text, text.strip().lower() != "na"


def main():
    args = parse_args()

    tokenizer = AutoTokenizer.from_pretrained(
        args.lm_model_name_or_path, fast_tokenizer=True
    )
    tokenizer.padding_side = "right"

    model, image_processor, tokenizer = create_dsvl_model_and_transforms(
        text_tokenizer=tokenizer, ds_config=None, args=args,
    )

    if args.checkpoint_path:
        ckpt = os.path.join(args.checkpoint_path, "pytorch_model.bin")
        logger.info("Loading checkpoint from %s", ckpt)
        model.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=False)

    model = model.eval().half()
    model.projection = model.projection.to("cuda")
    model.vis_encoder = model.vis_encoder.to("cuda")
    logger.info("Model loaded and ready for chat.")

    TEMPLATE = DST.Prompter()
    image_num_tokens = [
        DST.IMAGE_NUM_1, DST.IMAGE_NUM_2, DST.IMAGE_NUM_3, DST.IMAGE_NUM_4,
        DST.IMAGE_NUM_5, DST.IMAGE_NUM_6, DST.IMAGE_NUM_7, DST.IMAGE_NUM_8,
    ]

    num_rounds = 0
    images = []
    system_instruct = []
    available_tokens = list(image_num_tokens)

    while True:
        num_rounds += 1

        # ── Get images ──────────────────────────────────────────────────
        while True:
            image_input, with_image = get_user_images()
            if with_image:
                try:
                    paths = image_input.split()
                    tmp = []
                    for p in paths:
                        img = Image.open(p).convert("RGB")
                        t = image_processor.preprocess(img, return_tensors="pt")[
                            "pixel_values"
                        ][0].unsqueeze(0).cuda().half()
                        tmp.append(t)
                except Exception:
                    print("\033[91mInvalid image path, try again.\033[0m")
                    continue
                if len(images) + len(tmp) > 8:
                    print("\033[91mMax 8 images supported. Try again.\033[0m")
                    continue
                images.extend(tmp)
                image_num = len(tmp)
                break
            else:
                image_num = 0
                break

        assert len(images) >= 1, "At least one image is required."
        image_tensor = torch.cat(images, dim=0)

        # ── Get text ────────────────────────────────────────────────────
        text_input, quit_flag, clear_flag = get_user_text()
        if quit_flag:
            break
        if clear_flag:
            num_rounds = 0
            images = []
            system_instruct = []
            available_tokens = list(image_num_tokens)
            continue

        full_prompt = TEMPLATE(
            text_input,
            with_image=with_image,
            first_message=(num_rounds == 1),
            num_images=image_num,
        )
        if with_image:
            for _ in range(image_num):
                full_prompt = re.sub(
                    DST.DEFAULT_HUMAN_IMAGE_PRETOKEN,
                    available_tokens.pop(0),
                    full_prompt,
                    count=1,
                )

        prompt_ids = tokenizer(full_prompt).input_ids
        input_ids = torch.as_tensor([system_instruct + prompt_ids]).cuda()

        output = model.generate(
            image_tensor, input_ids,
            generation_length=args.generation_length_per_round,
        )
        extend_ids = output[0].cpu().tolist()[0]
        while extend_ids and extend_ids[-1] == tokenizer.pad_token_id:
            extend_ids.pop()
        while extend_ids and extend_ids[0] == tokenizer.bos_token_id:
            extend_ids.pop(0)

        system_instruct = system_instruct + prompt_ids + extend_ids + [tokenizer.eos_token_id]

        print(f"\n{'=' * 20} Round {num_rounds} {'=' * 20}")
        print(tokenizer.decode(system_instruct))
        print()


if __name__ == "__main__":
    main()
