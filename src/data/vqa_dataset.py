"""
VQA Dataset — base dataset class for visual-question-answering training.

Handles image loading, prompt tokenization, multi-image grouping, and batch
collation for the DeepSpeed VisualChat multimodal training pipeline.

Adapted from Multimodal-GPT / Salesforce BLIP-2 dataset conventions.
"""

import copy
import json
import os
import random
import re
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import ConcatDataset as _ConcatDataset
from torch.utils.data import Dataset

from . import dst as DST

import logging

logger = logging.getLogger(__name__)


class VQADataset(Dataset):
    """Base dataset for image-question-answer triplets.

    Supports multi-image samples, prompt formatting via the DST template,
    and dynamic grouping of annotations for multi-image training.

    Args:
        data_path: Root directory for data files.
        data_debug_path: If set, saves sample debug artefacts here.
        per_sample_image: Number of images to group per sample.
        tokenizer: HuggingFace tokenizer instance.
        vis_processor: Image preprocessor (e.g. CLIPImageProcessor).
        vis_root: Root directory for images.
        ann_paths: List of annotation JSON file paths.
        add_eos: Whether to append EOS token to tokenized sequences.
        ignore_instruction: Mask instruction tokens in labels.
        sample_image: If True, randomly sample one annotation per image.
        annotation_key: Optional key to extract annotations from JSON.
    """

    def __init__(
        self,
        data_path: str,
        data_debug_path: Optional[str],
        per_sample_image: int,
        tokenizer,
        vis_processor=None,
        vis_root: Optional[str] = None,
        ann_paths: Optional[List[str]] = None,
        add_eos: bool = True,
        ignore_instruction: bool = True,
        sample_image: bool = False,
        annotation_key: Optional[str] = None,
    ):
        if ann_paths is None:
            ann_paths = []

        self.tokenizer = tokenizer
        self.data_path = data_path
        self.data_debug_path = data_debug_path
        self.data_debug_counter = 0
        self.vis_root = vis_root
        self.per_sample_image = per_sample_image

        self.annotation: List[Any] = []
        for ann_path in ann_paths:
            with open(ann_path, "r") as f:
                data = json.load(f)
            if annotation_key is None:
                self.annotation.extend(data)
            else:
                self.annotation.extend(data[annotation_key])

        self.sample_image = sample_image
        if self.sample_image:
            logger.info("Randomly sampling one annotation per image")
            self.annotation = self._parse_annotation(self.annotation)

        self.annotation = DST.random_grouping(self.annotation, self.per_sample_image)

        self.vis_processor = vis_processor
        self.option_prob = 0.5
        self.prompter = DST.Prompter()
        self.add_eos = add_eos
        self.ignore_instruction = ignore_instruction
        self.image_token_dict = DST.get_image_num_map(self.tokenizer)

    @staticmethod
    def _parse_annotation(annotation: list) -> list:
        image_list: Dict[str, list] = defaultdict(list)
        for ann in annotation:
            image_list[ann["image"]].append(ann)
        return [random.choice(v) for v in image_list.values()]

    def __len__(self) -> int:
        return len(self.annotation)

    def process_image(self, ann: dict) -> torch.Tensor:
        """Load and preprocess a single image."""
        image_path = os.path.join(self.vis_root, ann["image"])
        image = Image.open(image_path).convert("RGB")
        image = self.vis_processor(image)
        try:
            return image["pixel_values"][0]
        except (TypeError, KeyError):
            return image

    def process_text(self, ann: dict, first_message: bool = False) -> dict:
        """Format question/answer into instruction and ground-truth."""
        question = ann["question"]

        answer_weight: Dict[str, float] = {}
        for answer in ann["answer"]:
            answer_weight[answer] = answer_weight.get(answer, 0) + 1 / len(
                ann["answer"]
            )
        answers = list(answer_weight.keys())
        weights = list(answer_weight.values())
        true_answer = answers[np.argmax(weights)]

        instruction = self.prompter(question, with_image=True, first_message=first_message)
        return {"instruction": instruction, "answer": true_answer}

    def tokenize(self, text: dict) -> dict:
        """Tokenize instruction + answer, masking instruction in labels."""
        res = self.tokenizer(
            text["instruction"] + text["answer"],
            return_tensors=None,
            padding="do_not_pad",
            truncation=True,
            max_length=512,
        )
        if res["input_ids"][-1] != self.tokenizer.eos_token_id and self.add_eos:
            res["input_ids"].append(self.tokenizer.eos_token_id)
            res["attention_mask"].append(1)

        labels = copy.deepcopy(res["input_ids"])
        if self.ignore_instruction:
            instruction_token = self.tokenizer(
                text["instruction"],
                return_tensors=None,
                padding="do_not_pad",
                truncation=True,
                max_length=512,
            )
            n_inst = len(instruction_token["input_ids"])
            labels = [DST.DEFAULT_LABEL_PADDING_NUM] * n_inst + labels[n_inst:]

        res["labels"] = labels
        return res

    def merge_all_images(self, res_list: list) -> dict:
        """Merge multi-image samples into a single training example."""

        def find_index_and_replace(input_list, attn_list, labels_list, image_number):
            index = input_list.index(
                self.image_token_dict[DST.DEFAULT_HUMAN_IMAGE_PRETOKEN]
            )
            replacement = self.image_token_dict[
                DST.image_mapping_dict[str(image_number)]
            ]
            input_list[index] = replacement
            attn_list[index] = [1] * len(replacement)
            labels_list[index] = [DST.DEFAULT_LABEL_PADDING_NUM] * len(replacement)
            return DST.flatten(input_list), DST.flatten(attn_list), DST.flatten(labels_list)

        image_number = 0
        output = {"input_ids": [], "attention_mask": [], "labels": [], "image": []}

        for res in res_list:
            if self.image_token_dict[DST.DEFAULT_HUMAN_IMAGE_PRETOKEN] in res["input_ids"]:
                image_number += 1
                res["input_ids"], res["attention_mask"], res["labels"] = (
                    find_index_and_replace(
                        res["input_ids"], res["attention_mask"], res["labels"], image_number
                    )
                )
                output["image"].append(res["image"])
            output["input_ids"] += res["input_ids"]
            output["attention_mask"] += res["attention_mask"]
            output["labels"] += res["labels"]

        if image_number == 0:
            raise ValueError("At least one image is required per sample.")
        output["image_num"] = image_number
        return output

    def __getitem__(self, index: int) -> dict:
        res_list = []
        for ann in self.annotation[index]:
            image = self.process_image(ann)
            text = self.process_text(ann, first_message=(not res_list))
            self.data_debug_counter += 1
            res = self.tokenize(text)
            res["image"] = image
            res.update(text)
            res_list.append(res)
        return self.merge_all_images(res_list)

    def collater(self, samples: List[dict]) -> dict:
        """Collate a list of samples into a padded batch."""
        input_id_list, attn_list, labels_list = [], [], []
        image_list, question_list, answer_list = [], [], []

        for s in samples:
            image_list.append(s["image"])
            question_list.append(s["instruction"])
            answer_list.append(s["answer"])
            input_id_list.append(s["input_ids"])
            attn_list.append(s["attention_mask"])
            labels_list.append(s["labels"])

        max_len = max(len(l) for l in labels_list)
        padding_side = self.tokenizer.padding_side
        padded_labels = []
        for l in labels_list:
            remainder = [DST.DEFAULT_LABEL_PADDING_NUM] * (max_len - len(l))
            if padding_side == "right":
                l = (l + remainder) if isinstance(l, list) else np.concatenate([l, remainder]).astype(np.int64)
            else:
                l = (remainder + l) if isinstance(l, list) else np.concatenate([remainder, l]).astype(np.int64)
            padded_labels.append(l)

        padded = self.tokenizer.pad(
            {"input_ids": input_id_list, "attention_mask": attn_list, "labels": padded_labels},
            return_tensors="pt",
            padding="longest",
        )

        labels = padded["labels"]
        labels[labels == self.tokenizer.pad_token_id] = DST.DEFAULT_LABEL_PADDING_NUM
        labels[:, 0] = DST.DEFAULT_LABEL_PADDING_NUM
        for v in self.image_token_dict.values():
            if isinstance(v, int):
                labels[labels == v] = DST.DEFAULT_LABEL_PADDING_NUM

        return {
            "image": torch.stack(image_list, dim=0),
            "input_ids": padded["input_ids"],
            "attention_mask": padded["attention_mask"],
            "labels": labels,
            "instruction": question_list,
            "answer": answer_list,
        }


class ConcatDataset(_ConcatDataset):
    """Concatenation of multiple VQA datasets with shared collation."""

    def __init__(self, datasets: Iterable[Dataset]) -> None:
        super().__init__(datasets)

    def collater(self, samples: list) -> dict:
        all_keys = set()
        for s in samples:
            all_keys.update(s)
        shared_keys = all_keys
        for s in samples:
            shared_keys &= set(s.keys())
        samples_shared = [{k: s[k] for k in shared_keys} for s in samples]
        return self.datasets[0].collater(samples_shared)
