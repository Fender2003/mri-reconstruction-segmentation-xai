import torch
import torch.nn as nn
from monai.networks.nets import UNet


class ResidualReconNet(nn.Module):

    def __init__(self):

        super().__init__()

        self.unet = UNet(
            spatial_dims=2,
            in_channels=1,
            out_channels=16,
            channels=(32, 64, 128, 256),
            strides=(2, 2, 2),
            num_res_units=2,
        )

        # Explicit reconstruction head
        self.output = nn.Conv2d(
            16,
            1,
            kernel_size=1,
        )

        # Start with zero residual
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x):

        features = self.unet(x)

        residual = self.output(features)

        return residual