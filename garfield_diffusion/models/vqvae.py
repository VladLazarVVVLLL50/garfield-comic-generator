"""VQ-VAE that compresses images into the latent space of the latent diffusion model."""

import torch
import torch.nn as nn


# Same blocks as in unet.py, without the timestep embedding.


class DownBlock(nn.Module):
    """Residual conv block with optional self-attention, then downsample."""

    def __init__(self, in_channels, out_channels, num_layers=2,
                 num_heads=4, use_attn=False, norm_channels=32, down_sample=True):
        super().__init__()
        self.num_layers = num_layers
        self.use_attn = use_attn

        self.resnet_conv_first = nn.ModuleList([
            nn.Sequential(
                nn.GroupNorm(norm_channels, in_channels if i == 0 else out_channels),
                nn.SiLU(),
                nn.Conv2d(in_channels if i == 0 else out_channels, out_channels,
                          kernel_size=3, stride=1, padding=1),
            )
            for i in range(num_layers)
        ])

        self.resnet_conv_second = nn.ModuleList([
            nn.Sequential(
                nn.GroupNorm(norm_channels, out_channels),
                nn.SiLU(),
                nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
            )
            for _ in range(num_layers)
        ])

        if self.use_attn:
            self.attention_norms = nn.ModuleList([
                nn.GroupNorm(norm_channels, out_channels)
                for _ in range(num_layers)
            ])
            self.attentions = nn.ModuleList([
                nn.MultiheadAttention(out_channels, num_heads, batch_first=True)
                for _ in range(num_layers)
            ])

        self.residual_input_conv = nn.ModuleList([
            nn.Conv2d(in_channels if i == 0 else out_channels, out_channels, kernel_size=1)
            for i in range(num_layers)
        ])

        self.down_sample_conv = (
            nn.Conv2d(out_channels, out_channels, kernel_size=4, stride=2, padding=1)
            if down_sample else nn.Identity()
        )

    def forward(self, x):
        out = x
        for i in range(self.num_layers):
            resnet_input = out
            out = self.resnet_conv_first[i](out)
            out = self.resnet_conv_second[i](out)
            out = out + self.residual_input_conv[i](resnet_input)

            if self.use_attn:
                B, C, H, W = out.shape
                in_attn = out.reshape(B, C, H * W)
                in_attn = self.attention_norms[i](in_attn)
                in_attn = in_attn.transpose(1, 2)
                out_attn, _ = self.attentions[i](in_attn, in_attn, in_attn)
                out_attn = out_attn.transpose(1, 2).reshape(B, C, H, W)
                out = out + out_attn

        out = self.down_sample_conv(out)
        return out


class MidBlock(nn.Module):
    """Residual block with self-attention in the middle (no time embedding)."""

    def __init__(self, in_channels, out_channels, num_layers=2,
                 num_heads=4, norm_channels=32):
        super().__init__()
        self.num_layers = num_layers

        self.resnet_conv_first = nn.ModuleList([
            nn.Sequential(
                nn.GroupNorm(norm_channels, in_channels if i == 0 else out_channels),
                nn.SiLU(),
                nn.Conv2d(in_channels if i == 0 else out_channels, out_channels,
                          kernel_size=3, stride=1, padding=1),
            )
            for i in range(num_layers + 1)
        ])

        self.resnet_conv_second = nn.ModuleList([
            nn.Sequential(
                nn.GroupNorm(norm_channels, out_channels),
                nn.SiLU(),
                nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
            )
            for _ in range(num_layers + 1)
        ])

        self.attention_norms = nn.ModuleList([
            nn.GroupNorm(norm_channels, out_channels)
            for _ in range(num_layers)
        ])
        self.attentions = nn.ModuleList([
            nn.MultiheadAttention(out_channels, num_heads, batch_first=True)
            for _ in range(num_layers)
        ])

        self.residual_input_conv = nn.ModuleList([
            nn.Conv2d(in_channels if i == 0 else out_channels, out_channels, kernel_size=1)
            for i in range(num_layers + 1)
        ])

    def forward(self, x):
        out = x

        # First ResNet block
        resnet_input = out
        out = self.resnet_conv_first[0](out)
        out = self.resnet_conv_second[0](out)
        out = out + self.residual_input_conv[0](resnet_input)

        for i in range(self.num_layers):
            # Self-attention
            B, C, H, W = out.shape
            in_attn = out.reshape(B, C, H * W)
            in_attn = self.attention_norms[i](in_attn)
            in_attn = in_attn.transpose(1, 2)
            out_attn, _ = self.attentions[i](in_attn, in_attn, in_attn)
            out_attn = out_attn.transpose(1, 2).reshape(B, C, H, W)
            out = out + out_attn

            # ResNet block
            resnet_input = out
            out = self.resnet_conv_first[i + 1](out)
            out = self.resnet_conv_second[i + 1](out)
            out = out + self.residual_input_conv[i + 1](resnet_input)

        return out


class UpBlock(nn.Module):
    """Residual conv block with optional self-attention, then upsample."""

    def __init__(self, in_channels, out_channels, num_layers=2,
                 num_heads=4, use_attn=False, norm_channels=32, up_sample=True):
        super().__init__()
        self.num_layers = num_layers
        self.use_attn = use_attn

        self.resnet_conv_first = nn.ModuleList([
            nn.Sequential(
                nn.GroupNorm(norm_channels, in_channels if i == 0 else out_channels),
                nn.SiLU(),
                nn.Conv2d(in_channels if i == 0 else out_channels, out_channels,
                          kernel_size=3, stride=1, padding=1),
            )
            for i in range(num_layers)
        ])

        self.resnet_conv_second = nn.ModuleList([
            nn.Sequential(
                nn.GroupNorm(norm_channels, out_channels),
                nn.SiLU(),
                nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
            )
            for _ in range(num_layers)
        ])

        if self.use_attn:
            self.attention_norms = nn.ModuleList([
                nn.GroupNorm(norm_channels, out_channels)
                for _ in range(num_layers)
            ])
            self.attentions = nn.ModuleList([
                nn.MultiheadAttention(out_channels, num_heads, batch_first=True)
                for _ in range(num_layers)
            ])

        self.residual_input_conv = nn.ModuleList([
            nn.Conv2d(in_channels if i == 0 else out_channels, out_channels, kernel_size=1)
            for i in range(num_layers)
        ])

        self.up_sample_conv = (
            nn.ConvTranspose2d(in_channels, in_channels, kernel_size=4, stride=2, padding=1)
            if up_sample else nn.Identity()
        )

    def forward(self, x):
        x = self.up_sample_conv(x)
        out = x
        for i in range(self.num_layers):
            resnet_input = out
            out = self.resnet_conv_first[i](out)
            out = self.resnet_conv_second[i](out)
            out = out + self.residual_input_conv[i](resnet_input)

            if self.use_attn:
                B, C, H, W = out.shape
                in_attn = out.reshape(B, C, H * W)
                in_attn = self.attention_norms[i](in_attn)
                in_attn = in_attn.transpose(1, 2)
                out_attn, _ = self.attentions[i](in_attn, in_attn, in_attn)
                out_attn = out_attn.transpose(1, 2).reshape(B, C, H, W)
                out = out + out_attn

        return out


class VQVAE(nn.Module):
    """Vector-quantized variational autoencoder.

    The encoder reduces the image to a small feature map, every vector of the map is
    replaced by its nearest codebook entry, and the decoder reconstructs the image.
    """

    def __init__(self, im_channels, model_config):
        super().__init__()
        self.down_channels = model_config['down_channels']
        self.mid_channels = model_config['mid_channels']
        self.down_sample = model_config['down_sample']
        self.num_down_layers = model_config['num_down_layers']
        self.num_mid_layers = model_config['num_mid_layers']
        self.num_up_layers = model_config['num_up_layers']
        self.attns = model_config['attn_down']
        self.z_channels = model_config['z_channels']
        self.codebook_size = model_config['codebook_size']
        self.norm_channels = model_config['norm_channels']
        self.num_heads = model_config['num_heads']

        # Sanity checks
        assert self.mid_channels[0] == self.down_channels[-1]
        assert self.mid_channels[-1] == self.down_channels[-1]
        assert len(self.down_sample) == len(self.down_channels) - 1
        assert len(self.attns) == len(self.down_channels) - 1

        self.up_sample = list(reversed(self.down_sample))

        # Encoder
        self.encoder_conv_in = nn.Conv2d(
            im_channels, self.down_channels[0], kernel_size=3, padding=1)

        self.encoder_layers = nn.ModuleList([
            DownBlock(
                self.down_channels[i], self.down_channels[i + 1],
                num_layers=self.num_down_layers,
                num_heads=self.num_heads,
                use_attn=self.attns[i],
                norm_channels=self.norm_channels,
                down_sample=self.down_sample[i],
            )
            for i in range(len(self.down_channels) - 1)
        ])

        self.encoder_mids = nn.ModuleList([
            MidBlock(
                self.mid_channels[i], self.mid_channels[i + 1],
                num_layers=self.num_mid_layers,
                num_heads=self.num_heads,
                norm_channels=self.norm_channels,
            )
            for i in range(len(self.mid_channels) - 1)
        ])

        self.encoder_norm_out = nn.GroupNorm(self.norm_channels, self.down_channels[-1])
        self.encoder_conv_out = nn.Conv2d(
            self.down_channels[-1], self.z_channels, kernel_size=3, padding=1)

        self.pre_quant_conv = nn.Conv2d(self.z_channels, self.z_channels, kernel_size=1)

        self.embedding = nn.Embedding(self.codebook_size, self.z_channels)

        # Decoder
        # Post-quantization 1x1 conv (projects quantized latents before decoding)
        self.post_quant_conv = nn.Conv2d(self.z_channels, self.z_channels, kernel_size=1)
        self.decoder_conv_in = nn.Conv2d(
            self.z_channels, self.mid_channels[-1], kernel_size=3, padding=1)

        self.decoder_mids = nn.ModuleList([
            MidBlock(
                self.mid_channels[i], self.mid_channels[i - 1],
                num_layers=self.num_mid_layers,
                num_heads=self.num_heads,
                norm_channels=self.norm_channels,
            )
            for i in reversed(range(1, len(self.mid_channels)))
        ])

        self.decoder_layers = nn.ModuleList([
            UpBlock(
                self.down_channels[i], self.down_channels[i - 1],
                num_layers=self.num_up_layers,
                num_heads=self.num_heads,
                use_attn=self.attns[i - 1],
                norm_channels=self.norm_channels,
                up_sample=self.down_sample[i - 1],
            )
            for i in reversed(range(1, len(self.down_channels)))
        ])

        self.decoder_norm_out = nn.GroupNorm(self.norm_channels, self.down_channels[0])
        self.decoder_conv_out = nn.Conv2d(
            self.down_channels[0], im_channels, kernel_size=3, padding=1)

    def quantize(self, x):
        """Replace each latent vector by its nearest codebook entry.

        Gradients reach the encoder through the straight-through estimator.

        :return: quantized latents (B, z_channels, H, W) and a dictionary with
                 `codebook_loss` and `commitment_loss`
        """
        B, C, H, W = x.shape

        # (B, C, H, W) -> (B, H*W, C) for distance computation
        x = x.permute(0, 2, 3, 1).reshape(B, -1, C)

        dist = torch.cdist(x, self.embedding.weight[None, :].repeat(B, 1, 1))
        min_encoding_indices = torch.argmin(dist, dim=-1)  # (B, H*W)

        quant_out = torch.index_select(
            self.embedding.weight, 0, min_encoding_indices.view(-1)
        )  # (B*H*W, C)

        x = x.reshape(-1, C)  # (B*H*W, C)

        # Codebook loss: pull codebook vectors toward encoder outputs
        codebook_loss = torch.mean((quant_out - x.detach()) ** 2)
        # Commitment loss: pull encoder outputs toward codebook vectors
        commitment_loss = torch.mean((quant_out.detach() - x) ** 2)

        quantize_losses = {
            'codebook_loss': codebook_loss,
            'commitment_loss': commitment_loss,
        }

        # Straight-through estimator: identity in the backward pass.
        quant_out = x + (quant_out - x).detach()

        # Reshape back to (B, C, H, W)
        quant_out = quant_out.reshape(B, H, W, C).permute(0, 3, 1, 2)
        return quant_out, quantize_losses

    def encode(self, x):
        """Encode images to quantized latents; returns (latents, losses)."""
        out = self.encoder_conv_in(x)
        for down in self.encoder_layers:
            out = down(out)
        for mid in self.encoder_mids:
            out = mid(out)
        out = self.encoder_norm_out(out)
        out = nn.SiLU()(out)
        out = self.encoder_conv_out(out)
        out = self.pre_quant_conv(out)
        out, quant_losses = self.quantize(out)
        return out, quant_losses

    def decode(self, z):
        """Decode quantized latents to images."""
        out = self.post_quant_conv(z)
        out = self.decoder_conv_in(out)
        for mid in self.decoder_mids:
            out = mid(out)
        for up in self.decoder_layers:
            out = up(out)
        out = self.decoder_norm_out(out)
        out = nn.SiLU()(out)
        out = self.decoder_conv_out(out)
        return out

    def forward(self, x):
        """Encode, quantize and decode."""
        z, quant_losses = self.encode(x)
        out = self.decode(z)
        return out, z, quant_losses
