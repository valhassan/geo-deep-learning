"""EoMT on DOFA. Block math follows tue-mps/eomt (MIT); drop-path stays on."""

import torch
import torch.nn.functional as fn
from torch import Tensor, nn

from geo_deep_learning.models.encoders.dofa_v2 import (
    create_dofa_base,
    create_dofa_large,
)
from geo_deep_learning.models.instance.scale_block import ScaleBlock
from geo_deep_learning.tools.geometry import image_to_logit_coords, pad_offsets

_ENCODERS = {
    "dofa_base": create_dofa_base,
    "dofa_large": create_dofa_large,
}


def _wavelengths(wavelengths: Tensor) -> Tensor:
    if wavelengths.ndim > 1:
        return wavelengths[0]
    return wavelengths


class EoMTDOFA(nn.Module):
    """DOFA encoder with query tokens in the last blocks."""

    def __init__(  # noqa: PLR0913
        self,
        encoder: str = "dofa_large",
        image_size: tuple[int, int] = (512, 512),
        num_classes: int = 3,
        num_q: int = 256,
        num_blocks: int = 4,
        num_upscale: int = 2,
        *,
        pretrained: bool = True,
        masked_attn_enabled: bool = True,
    ) -> None:
        """Initialize EoMTDOFA."""
        super().__init__()
        if encoder not in _ENCODERS:
            msg = f"Invalid encoder: {encoder}"
            raise ValueError(msg)
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.encoder = _ENCODERS[encoder](
            img_size=self.image_size,
            pretrained=pretrained,
        )
        self.num_q = num_q
        self.num_blocks = num_blocks
        self.num_classes = num_classes
        self.num_prefix = 1
        self.masked_attn_enabled = masked_attn_enabled
        dim = self.encoder.embed_dim
        self.q = nn.Embedding(num_q, dim)
        self.class_head = nn.Linear(dim, num_classes + 1)
        self.mask_head = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.upscale = nn.Sequential(
            *[ScaleBlock(dim) for _ in range(num_upscale)],
        )
        self.register_buffer("attn_mask_probs", torch.ones(num_blocks))

    def image_to_logit_coords(
        self,
        points: Tensor,
        image_size: tuple[int, int],
    ) -> Tensor:
        """Image [0, 1] points to padded-grid [0, 1] points."""
        return image_to_logit_coords(points, image_size, self.encoder.patch_stride)

    def to_image(self, mask_logits: Tensor, image_size: tuple[int, int]) -> Tensor:
        """Upsample to the padded canvas and crop the original image."""
        height, width = image_size
        height_pad, top, width_pad, left = pad_offsets(
            image_size,
            self.encoder.patch_stride,
        )
        up = fn.interpolate(
            mask_logits,
            size=(height_pad, width_pad),
            mode="bilinear",
            align_corners=False,
        )
        return up[..., top : top + height, left : left + width]

    def _grid(self, image_size: tuple[int, int]) -> tuple[int, int]:
        stride = self.encoder.patch_stride
        height_pad, _, width_pad, _ = pad_offsets(image_size, stride)
        return height_pad // stride, width_pad // stride

    def _predict(self, tokens: Tensor, grid: tuple[int, int]) -> tuple[Tensor, Tensor]:
        queries = tokens[:, : self.num_q]
        class_logits = self.class_head(queries)
        patches = tokens[:, self.num_q + self.num_prefix :]
        height, width = grid
        patches = patches.transpose(1, 2).reshape(tokens.shape[0], -1, height, width)
        mask_logits = torch.einsum(
            "bqc,bchw->bqhw",
            self.mask_head(queries),
            self.upscale(patches),
        )
        return mask_logits, class_logits

    def _attn_mask(
        self,
        tokens: Tensor,
        mask_logits: Tensor,
        prob: float,
        grid: tuple[int, int],
    ) -> Tensor | None:
        if prob <= 0:
            return None
        batch, length, _ = tokens.shape
        attn = torch.ones(batch, length, length, dtype=torch.bool, device=tokens.device)
        interp = fn.interpolate(
            mask_logits,
            size=grid,
            mode="bilinear",
            align_corners=False,
        )
        patch = interp.flatten(2) > 0
        start = self.num_q + self.num_prefix
        attn[:, : self.num_q, start:] = patch
        if prob < 1:
            drop = torch.rand(batch, self.num_q, device=tokens.device) > prob
            attn[:, : self.num_q, start:][drop] = True
        return attn

    def _block(
        self,
        block: nn.Module,
        tokens: Tensor,
        attn_mask: Tensor | None,
    ) -> Tensor:
        mask = None
        if attn_mask is not None:
            mask = attn_mask[:, None]
            if not block.attn.fused_attn:
                additive = torch.zeros(
                    mask.shape,
                    dtype=tokens.dtype,
                    device=tokens.device,
                )
                mask = additive.masked_fill(
                    ~attn_mask[:, None],
                    torch.finfo(tokens.dtype).min,
                )
        attn_out = block.attn(block.norm1(tokens), attn_mask=mask)
        tokens = tokens + block.drop_path1(block.ls1(attn_out))
        return tokens + block.drop_path2(block.ls2(block.mlp(block.norm2(tokens))))

    def forward(self, x: Tensor, wavelengths: Tensor) -> list[tuple[Tensor, Tensor]]:
        """Return (mask_logits, class_logits) for each prediction stage."""
        image_size = (int(x.shape[-2]), int(x.shape[-1]))
        grid = self._grid(image_size)
        tokens = self.encoder.patch_embed(x, _wavelengths(wavelengths))
        tokens = tokens + self.encoder.pos_embed[:, 1:]
        cls = self.encoder.cls_token.expand(tokens.shape[0], -1, -1)
        tokens = self.encoder.pos_drop(torch.cat((cls, tokens), dim=1))

        depth = len(self.encoder.blocks)
        inject_at = depth - self.num_blocks
        outputs: list[tuple[Tensor, Tensor]] = []
        for index, block in enumerate(self.encoder.blocks):
            if index == inject_at:
                queries = self.q.weight[None].expand(tokens.shape[0], -1, -1)
                tokens = torch.cat((queries, tokens), dim=1)
            attn_mask = None
            if self.masked_attn_enabled and index >= inject_at:
                stage = self._predict(self.encoder.norm(tokens), grid)
                outputs.append(stage)
                slot = index - inject_at
                attn_mask = self._attn_mask(
                    tokens,
                    stage[0],
                    float(self.attn_mask_probs[slot]),
                    grid,
                )
            tokens = self._block(block, tokens, attn_mask)
        outputs.append(self._predict(self.encoder.norm(tokens), grid))
        return outputs
