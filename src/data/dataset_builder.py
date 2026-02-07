"""
Dataset Builder — factory function that instantiates datasets by name.

Supports 13+ multimodal datasets covering VQA, captioning, dialogue, and
multi-image scenarios.  When multiple dataset names are provided the builder
returns a ``ConcatDataset`` that blends them for training.
"""

import logging
from typing import Any, List, Optional, Union

import numpy as np
import torch

from .vqa_dataset import VQADataset, ConcatDataset

logger = logging.getLogger(__name__)

# ── Registry ────────────────────────────────────────────────────────────────
# Each entry maps a dataset name to the VQADataset sub-class (or the base
# class itself when the only difference is the annotation file layout).
# In a production setup you would import concrete sub-classes here:
#   from .aokvqa_dataset import AOKVQADataset
#   ...
# For this standalone workflow we use the base VQADataset with the
# understanding that callers provide the correct annotation paths.

DATASET_REGISTRY = {
    "aokvqa",
    "coco_caption",
    "llava",
    "llava_dial",
    "llava_otter_blend",
    "minigpt4",
    "ocr_vqa",
    "otter_mimicit_cgd",
    "otter_mimicit_sd",
    "otter_mimicit_sn",
    "otter_mimicit_tvc",
    "otter_mimicit_vst",
    "sparkles_dialogue",
}


def build_dataset(
    data_path: str,
    data_debug_path: Optional[str],
    dataset_name: Union[str, List[str]],
    dataset_sample: Union[str, int, List],
    dataset_concatenate_samples: Union[int, List[int]],
    max_num_image_per_sample: int,
    **kwargs: Any,
) -> Union[VQADataset, ConcatDataset]:
    """Build one or more multimodal datasets by name.

    Args:
        data_path: Root data directory.
        data_debug_path: Optional debug output path.
        dataset_name: Single name or list of dataset names.
        dataset_sample: ``"all"`` or integer sample count per dataset.
        dataset_concatenate_samples: Annotations to concatenate per sample.
        max_num_image_per_sample: Maximum images per training sample.
        **kwargs: Forwarded to the dataset constructor (tokenizer, vis_processor, …).

    Returns:
        A VQADataset (single) or ConcatDataset (multiple).

    Raises:
        NotImplementedError: If the dataset name is not recognised.
    """
    if isinstance(dataset_name, list):
        if not isinstance(dataset_sample, list):
            dataset_sample = [dataset_sample] * len(dataset_name)
        if not isinstance(dataset_concatenate_samples, list):
            dataset_concatenate_samples = [dataset_concatenate_samples] * len(dataset_name)
        datasets = [
            build_dataset(
                data_path,
                data_debug_path,
                dataset_name[i],
                dataset_sample[i],
                dataset_concatenate_samples[i],
                max_num_image_per_sample,
                **kwargs,
            )
            for i in range(len(dataset_name))
        ]
        return ConcatDataset(datasets)

    if dataset_name not in DATASET_REGISTRY:
        raise NotImplementedError(
            f"Dataset '{dataset_name}' is not supported. "
            f"Supported: {sorted(DATASET_REGISTRY)}"
        )

    # The base VQADataset handles all formats—specialised sub-classes can be
    # swapped in via the registry without changing calling code.
    dataset = VQADataset(
        data_path=data_path,
        data_debug_path=data_debug_path,
        per_sample_image=int(dataset_concatenate_samples),
        **kwargs,
    )

    if dataset_sample != "all":
        n = int(dataset_sample)
        indices = np.random.choice(len(dataset), min(n, len(dataset)), replace=False)
        subset = torch.utils.data.Subset(dataset, indices)
        subset.collater = dataset.collater  # type: ignore[attr-defined]
        logger.info("[DATA] Built dataset %s with %d samples.", dataset_name, len(subset))
        return subset  # type: ignore[return-value]

    logger.info("[DATA] Built dataset %s with all %d samples.", dataset_name, len(dataset))
    return dataset
