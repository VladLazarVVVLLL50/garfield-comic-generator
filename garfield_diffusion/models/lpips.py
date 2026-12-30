"""Perceptual loss based on VGG16 features.

Simplified version of LPIPS (Zhang et al., 2018): distances between normalized VGG16
features are averaged without the learned per-channel weights of the original.
"""

import torch
import torch.nn as nn
import torchvision


class LPIPS(nn.Module):
    """Perceptual distance between two images."""

    def __init__(self):
        super().__init__()
        vgg = torchvision.models.vgg16(weights='DEFAULT').features

        # Layers used: relu1_2, relu2_2, relu3_3, relu4_3, relu5_3.
        self.slice1 = nn.Sequential(*[vgg[i] for i in range(4)])
        self.slice2 = nn.Sequential(*[vgg[i] for i in range(4, 9)])
        self.slice3 = nn.Sequential(*[vgg[i] for i in range(9, 16)])
        self.slice4 = nn.Sequential(*[vgg[i] for i in range(16, 23)])
        self.slice5 = nn.Sequential(*[vgg[i] for i in range(23, 30)])

        for param in self.parameters():
            param.requires_grad = False

        # ImageNet statistics, expected by VGG16
        self.register_buffer(
            'shift', torch.tensor([-.030, -.088, -.188]).view(1, 3, 1, 1))
        self.register_buffer(
            'scale', torch.tensor([.458, .448, .450]).view(1, 3, 1, 1))

    def forward(self, x, y):
        """Distance per sample, shape (B, 1, 1, 1), for images in [-1, 1]."""
        x = (x - self.shift) / self.scale
        y = (y - self.shift) / self.scale

        loss = 0.0
        for layer in [self.slice1, self.slice2, self.slice3, self.slice4, self.slice5]:
            x = layer(x)
            y = layer(y)
            loss += torch.mean(
                (nn.functional.normalize(x, dim=1)
                 - nn.functional.normalize(y, dim=1)) ** 2,
                dim=[1, 2, 3],
                keepdim=True,
            )
        return loss
