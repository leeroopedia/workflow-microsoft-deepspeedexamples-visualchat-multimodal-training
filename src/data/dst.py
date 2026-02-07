"""
DeepSpeed Template (DST) — special tokens, prompt templates, and grouping
utilities for multimodal conversation formatting.

Defines the token vocabulary that separates human/assistant turns, marks image
placeholders, and structures multi-image conversations.  Adapted from
LLaVA / Multimodal-GPT / Otter prompt conventions.
"""

from typing import Iterable, List
import random
import numpy as np

# ── Special Tokens ──────────────────────────────────────────────────────────

DEFAULT_SYSTEM_TOKEN = "### System instuction:"
DEFAULT_PROMPT = (
    "You are a helpful language and vision assistant. "
    "You are able to understand the visual content that the user provides, "
    "and assist the user with a variety of tasks using natural language.\n\n"
)

DEFAULT_IMAGE_TOKEN = "<image>"
DEFAULT_HUMAN_TOKEN = "### Human:"
DEFAULT_HUMAN_QUESTION_PRETOKEN = "### Question:"
DEFAULT_QUESTION_TOKEN = "<question>"
DEFAULT_HUMAN_IMAGE_PRETOKEN = "### Image:"

DEFAULT_ASSISTANT_TOKEN = "### Answer:"
DEFAULT_ANSWER_TOKEN = "<answer>"

DEFAULT_ASSISTANT_END_ROUND_TOKEN = "<endofchunk>"
DEFAULT_IMAGE_PATCH_TOKEN = "<im_patch>"
DEFAULT_IM_START_TOKEN = "<im_start>"
DEFAULT_IM_END_TOKEN = "<im_end>"

# Numbered image markers (up to 8 images per sample)
IMAGE_NUM = "<image#x>"
IMAGE_NUM_1 = "### Image 1:"
IMAGE_NUM_2 = "### Image 2:"
IMAGE_NUM_3 = "### Image 3:"
IMAGE_NUM_4 = "### Image 4:"
IMAGE_NUM_5 = "### Image 5:"
IMAGE_NUM_6 = "### Image 6:"
IMAGE_NUM_7 = "### Image 7:"
IMAGE_NUM_8 = "### Image 8:"

image_mapping_dict = {
    "default": DEFAULT_HUMAN_IMAGE_PRETOKEN,
    "1": IMAGE_NUM_1,
    "2": IMAGE_NUM_2,
    "3": IMAGE_NUM_3,
    "4": IMAGE_NUM_4,
    "5": IMAGE_NUM_5,
    "6": IMAGE_NUM_6,
    "7": IMAGE_NUM_7,
    "8": IMAGE_NUM_8,
}

special_token_list = [DEFAULT_HUMAN_IMAGE_PRETOKEN, DEFAULT_IMAGE_TOKEN]

DEFAULT_LABEL_PADDING_NUM = -100

# ── Tokenizer helpers ───────────────────────────────────────────────────────


def add_special_token(tokenizer):
    """Add multimodal special tokens to the tokenizer."""
    tokenizer.add_tokens(special_token_list, special_tokens=True)
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "<PAD>"})
    return tokenizer


def get_image_num_map(tokenizer):
    """Build mapping from image-number strings to token IDs."""
    image_num_map = {}
    for key in image_mapping_dict:
        image_num_map[image_mapping_dict[key]] = tokenizer(
            image_mapping_dict[key]
        )["input_ids"][1:]  # remove <s>
    image_num_map[DEFAULT_HUMAN_IMAGE_PRETOKEN] = image_num_map[
        DEFAULT_HUMAN_IMAGE_PRETOKEN
    ][0]
    return image_num_map


# ── Prompt Templates ────────────────────────────────────────────────────────

TEMPLATE = {
    "description": "Template Modified by DeepSpeed Team for Chat.",
    "prompt_qa_with_image": (
        f"{DEFAULT_HUMAN_IMAGE_PRETOKEN}\n{DEFAULT_IMAGE_TOKEN}\n\n"
        f"{DEFAULT_HUMAN_QUESTION_PRETOKEN}\n{DEFAULT_QUESTION_TOKEN}\n\n"
        f"{DEFAULT_ASSISTANT_TOKEN}\n"
    ),
    "prompt_qa_without_image": (
        f"{DEFAULT_HUMAN_QUESTION_PRETOKEN}\n{DEFAULT_QUESTION_TOKEN}\n\n"
        f"{DEFAULT_ASSISTANT_TOKEN}\n"
    ),
}


class Prompter:
    """Builds conversation prompts with optional image placeholders."""

    def __call__(
        self,
        question: str,
        with_image: bool = True,
        first_message: bool = False,
        num_images: int = -1,
        options=None,
    ) -> str:
        if options:
            raise NotImplementedError("options not supported yet")

        if with_image:
            res = TEMPLATE["prompt_qa_with_image"].replace(
                DEFAULT_QUESTION_TOKEN, question
            )
            if num_images >= 1:
                single = f"{DEFAULT_HUMAN_IMAGE_PRETOKEN}\n{DEFAULT_IMAGE_TOKEN}\n"
                multi = "".join([single] * num_images) + "\n"
                res = res.replace(
                    f"{DEFAULT_HUMAN_IMAGE_PRETOKEN}\n{DEFAULT_IMAGE_TOKEN}\n\n",
                    multi,
                )
        else:
            res = TEMPLATE["prompt_qa_without_image"].replace(
                DEFAULT_QUESTION_TOKEN, question
            )

        if first_message:
            res = DEFAULT_PROMPT + res
        return res

    def get_response(self, output: str) -> str:
        return output.split(TEMPLATE["response_split"])[-1].strip()


# ── List Utilities ──────────────────────────────────────────────────────────


def _flatten(items):
    """Yield items from any nested iterable."""
    for x in items:
        if isinstance(x, Iterable) and not isinstance(x, (str, bytes)):
            yield from _flatten(x)
        else:
            yield x


def flatten(items):
    return list(_flatten(items))


def random_grouping(input_list: list, max_num: int) -> List[list]:
    """Randomly group *input_list* into sublists of up to *max_num* items."""
    random.shuffle(input_list)
    random_num = np.random.randint(1, max_num + 1, len(input_list))
    cum_sum = np.cumsum(random_num)
    left, right = 0, len(cum_sum) - 1
    while left < right:
        mid = (left + right) // 2
        if cum_sum[mid] >= len(input_list):
            right = mid
        else:
            left = mid + 1
    index = left
    cum_sum = list(cum_sum[: index + 1])
    if cum_sum[-1] > len(input_list):
        cum_sum[-1] = len(input_list)
    elif cum_sum[-1] < len(input_list):
        cum_sum.append(len(input_list))
    return [input_list[cum_sum[i] : cum_sum[i + 1]] for i in range(len(cum_sum) - 1)]
