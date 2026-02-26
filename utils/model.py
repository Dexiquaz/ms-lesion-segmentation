import torch
import torch.nn as nn
import torch.nn.functional as F


class UNet3D(nn.Module):
    """
    Lightweight 3-D U-Net with MC-Dropout for uncertainty estimation.

    Encoder:  3 × (Conv → ReLU → Conv → ReLU → MaxPool)
    Bottleneck: Conv block + Dropout3d(0.3)
    Decoder:  3 × (ConvTranspose → skip-cat → Conv block)
    Output:   1×1×1 conv → raw logits (single channel)
    """

    def __init__(self):
        super().__init__()

        def blk(in_ch: int, out_ch: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv3d(in_ch, out_ch, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv3d(out_ch, out_ch, 3, padding=1),
                nn.ReLU(inplace=True),
            )

        # Encoder
        self.e1   = blk(1, 16)
        self.e2   = blk(16, 32)
        self.e3   = blk(32, 64)
        self.pool = nn.MaxPool3d(2)

        # Bottleneck
        self.b    = blk(64, 128)
        self.drop = nn.Dropout3d(0.3)

        # Decoder
        self.u3 = nn.ConvTranspose3d(128, 64, 2, 2)
        self.d3 = blk(128, 64)

        self.u2 = nn.ConvTranspose3d(64, 32, 2, 2)
        self.d2 = blk(64, 32)

        self.u1 = nn.ConvTranspose3d(32, 16, 2, 2)
        self.d1 = blk(32, 16)

        self.out = nn.Conv3d(16, 1, 1)

    @staticmethod
    def _pad(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        """Centre-pad x to match ref's spatial dimensions."""
        dz = ref.size(2) - x.size(2)
        dy = ref.size(3) - x.size(3)
        dx = ref.size(4) - x.size(4)
        return F.pad(
            x,
            [
                dx // 2, dx - dx // 2,
                dy // 2, dy - dy // 2,
                dz // 2, dz - dz // 2,
            ],
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encode
        c1 = self.e1(x)
        c2 = self.e2(self.pool(c1))
        c3 = self.e3(self.pool(c2))

        # Bottleneck
        b = self.drop(self.b(self.pool(c3)))

        # Decode
        u3 = self._pad(self.u3(b), c3)
        d3 = self.d3(torch.cat([u3, c3], dim=1))

        u2 = self._pad(self.u2(d3), c2)
        d2 = self.d2(torch.cat([u2, c2], dim=1))

        u1 = self._pad(self.u1(d2), c1)
        d1 = self.d1(torch.cat([u1, c1], dim=1))

        return self.out(d1)
