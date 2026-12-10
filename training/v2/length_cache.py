"""CPU-only length export: use image headers, preserving both resize calculations.

This context never belongs in training. It replaces pixel decoding only while
computing cached token lengths. The actual trainer still loads every real image.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import math
import os
from pathlib import Path

import torch
from PIL import Image


@dataclass
class ImageSize:
    width: int
    height: int

    @property
    def size(self):
        return self.width, self.height


def load_size(image):
    if isinstance(image, ImageSize):
        return image
    if not isinstance(image, str) or not Path(image).is_file():
        raise ValueError('Length-only cache requires a local image path')
    with Image.open(image) as im:
        return ImageSize(im.width, im.height)


def rescale_size(im, max_pixels):
    if max_pixels is None or max_pixels <= 0 or im.width * im.height <= max_pixels:
        return im
    ratio = im.width / im.height
    height = math.sqrt(max_pixels / ratio)
    return ImageSize(int(height * ratio), int(height))


def fetch_size(ele, image_patch_size=14):
    from qwen_vl_utils import vision_process as v
    image = ele.get('image', ele.get('image_url'))
    size = load_size(image)
    factor = image_patch_size * v.SPATIAL_MERGE_SIZE
    if 'resized_height' in ele and 'resized_width' in ele:
        h, w = v.smart_resize(ele['resized_height'], ele['resized_width'], factor=factor)
    else:
        h, w = v.smart_resize(
            size.height, size.width, factor=factor,
            min_pixels=ele.get('min_pixels', v.IMAGE_MIN_TOKEN_NUM * factor**2),
            max_pixels=ele.get('max_pixels', v.IMAGE_MAX_TOKEN_NUM * factor**2))
    if h * w > 1048576:
        raise RuntimeError('Image token rounding exceeded the configured pixel cap')
    return ImageSize(w, h)


class GridOnlyProcessor:
    def __init__(self, original):
        self.original = original

    def __getattr__(self, name):
        return getattr(self.original, name)

    def __call__(self, *, images, return_tensors, do_resize):
        assert return_tensors == 'pt' and do_resize is False
        p = self.patch_size
        assert p == 16 and self.merge_size == 2
        assert all(i.width % p == i.height % p == 0 for i in images)
        return {'image_grid_thw': torch.tensor([[1, i.height // p, i.width // p] for i in images])}


@contextmanager
def length_only(template):
    import qwen_vl_utils
    import swift.template.base as base
    if type(template).__name__ != 'Qwen3_5Template':
        raise RuntimeError('Length shortcut is verified only for Qwen3.5 image rows')
    processor = template.processor
    original = (base.load_image, base.rescale_image, qwen_vl_utils.fetch_image, processor.image_processor)
    try:
        base.load_image = load_size
        base.rescale_image = rescale_size
        qwen_vl_utils.fetch_image = fetch_size
        processor.image_processor = GridOnlyProcessor(original[-1])
        yield
    finally:
        base.load_image, base.rescale_image, qwen_vl_utils.fetch_image, processor.image_processor = original


def apply():
    from swift.dataset.utils import AddLengthPreprocessor
    original = AddLengthPreprocessor.preprocess
    def preprocess(self, row):
        if row.get('videos') or row.get('audios') or row.get('objects'):
            raise ValueError('The V2 cache supports image-only candidates')
        with length_only(self.template):
            return original(self, row)
    AddLengthPreprocessor.preprocess = preprocess


if os.environ.get('MDRM_LENGTH_CACHE') == '1':
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('Length-only optimization must run in a CPU-only export process')
    apply()
