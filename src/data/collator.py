"""
Collation and dataset splitting utilities.

Provides ``DataCollatorPadToMaxLen`` for padding batches to a fixed maximum
token length, plus simple helpers for shuffling and splitting datasets.
"""

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Subset
from torch.utils.data.dataloader import default_collate

from . import dst as DST


def split_dataset(dataset, split_ratio: float = 0.8):
    """Split a dataset into train / eval subsets by ratio."""
    split = int(len(dataset) * split_ratio)
    return (
        Subset(dataset, range(split)),
        Subset(dataset, range(split, len(dataset))),
    )


def shuffle_dataset(dataset, np_rng: np.random.RandomState):
    """Return a shuffled ``Subset`` view of *dataset*."""
    size = len(dataset)
    dtype = np.int64 if size >= (np.iinfo(np.uint32).max - 1) else np.uint32
    idx = np.arange(start=0, stop=size, step=1, dtype=dtype)
    np_rng.shuffle(idx)
    return Subset(dataset, idx.tolist())


class DataCollatorPadToMaxLen:
    """Pad variable-length samples to a common maximum token length.

    Args:
        max_token_len: Upper bound on sequence length.
        pad_token_id: Token ID used for padding ``input_ids``.
    """

    def __init__(self, max_token_len: int, pad_token_id: int):
        self.max_token_len = max_token_len
        self.pad_token_id = pad_token_id

    def __call__(self, data: list) -> dict:
        input_ids = pad_sequence(
            [default_collate(f["input_ids"]) for f in data],
            padding_value=self.pad_token_id,
            batch_first=True,
        )
        labels = pad_sequence(
            [default_collate(f["labels"]) for f in data],
            padding_value=DST.DEFAULT_LABEL_PADDING_NUM,
            batch_first=True,
        )
        attention_mask = pad_sequence(
            [default_collate(f["attention_mask"]) for f in data],
            padding_value=0,
            batch_first=True,
        )
        image = torch.concat(
            [default_collate(f["image"]) for f in data], dim=0
        ).reshape((-1,) + data[0]["image"][0].shape[-3:])
        image_num = [f["image_num"] for f in data]

        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
            "image": image,
            "image_num": image_num,
        }
