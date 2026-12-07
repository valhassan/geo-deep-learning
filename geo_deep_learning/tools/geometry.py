"""Patch-stride padding shared by EoMT masks and the loss."""

import torch
from torch import Tensor


def pad_offsets(image_size: tuple[int, int], stride: int) -> tuple[int, int, int, int]:
    """Return H_pad, top, W_pad, left. Same rule as DOFA `_pad_to_multiple`."""
    height, width = image_size
    pad_h = (stride - height % stride) % stride
    pad_w = (stride - width % stride) % stride
    return height + pad_h, pad_h // 2, width + pad_w, pad_w // 2


def image_to_logit_coords(
    points: Tensor,
    image_size: tuple[int, int],
    stride: int,
) -> Tensor:
    """Map image-normalized (x, y) onto the reflect-padded grid."""
    height_pad, top, width_pad, left = pad_offsets(image_size, stride)
    height, width = image_size
    x = (points[..., 0] * width + left) / width_pad
    y = (points[..., 1] * height + top) / height_pad
    return torch.stack((x, y), dim=-1)
