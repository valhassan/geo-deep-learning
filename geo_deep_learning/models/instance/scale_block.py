"""2x mask upscaler. Ported from tue-mps/eomt (MIT)."""

from timm.layers import LayerNorm2d
from torch import Tensor, nn


class ScaleBlock(nn.Module):
    """ConvTranspose x2, depthwise conv, LayerNorm."""

    def __init__(self, embed_dim: int) -> None:
        """Initialize ScaleBlock."""
        super().__init__()
        self.conv1 = nn.ConvTranspose2d(embed_dim, embed_dim, kernel_size=2, stride=2)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(
            embed_dim,
            embed_dim,
            kernel_size=3,
            padding=1,
            groups=embed_dim,
            bias=False,
        )
        self.norm = LayerNorm2d(embed_dim)

    def forward(self, x: Tensor) -> Tensor:
        """Upsample by 2."""
        x = self.conv1(x)
        x = self.act(x)
        x = self.conv2(x)
        return self.norm(x)
