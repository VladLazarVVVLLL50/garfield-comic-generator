"""Attention U-Net used as the noise predictor of the DDPM and latent diffusion models."""

import torch
import torch.nn as nn


def get_time_embedding(time_steps, temb_dim):
    """Sinusoidal timestep embedding.

    :param time_steps: timesteps, shape (B,)
    :param temb_dim: embedding size
    :return: embeddings, shape (B, temb_dim)
    """

    assert temb_dim % 2 == 0, "time embedding dimension must be divisible by 2"

    half_dim = temb_dim // 2
    factor = 10000 ** (
        torch.arange(start=0, end=half_dim, dtype=torch.float32, device=time_steps.device)
        / (half_dim - 1)
    )

    t_emb = time_steps[:, None].repeat(1, half_dim) / factor
    t_emb = torch.cat([torch.sin(t_emb), torch.cos(t_emb)], dim=-1)
    return t_emb


class DownBlock(nn.Module):
    """
    Down convolutional block with attention.
    1. ResNet block + time embedding (+ dropout, residual scaling)
    2. Attention block
    3. Optional downsample
    """

    def __init__(self, in_channels, out_channels, t_emb_dim, down_sample=True,
                 num_heads=4, num_layers=1, dropout=0.0, use_attn=True, num_groups=8):
        super().__init__()
        self.num_layers = num_layers
        self.down_sample = down_sample
        self.use_attn = use_attn

        self.resnet_conv_first = nn.ModuleList(
            [
                nn.Sequential(
                    nn.GroupNorm(num_groups, in_channels if i == 0 else out_channels),
                    nn.SiLU(),
                    nn.Conv2d(in_channels if i == 0 else out_channels, out_channels,
                              kernel_size=3, stride=1, padding=1)
                )
                for i in range(num_layers)
            ]
        )

        self.t_emb_layer = nn.ModuleList([
            nn.Sequential(
                nn.SiLU(),
                nn.Linear(t_emb_dim, out_channels)
            )
            for _ in range(num_layers)
        ])

        self.dropout = nn.ModuleList([nn.Dropout(dropout) for _ in range(num_layers)]) if dropout > 0 else None

        self.resnet_conv_second = nn.ModuleList(
            [
                nn.Sequential(
                    nn.GroupNorm(num_groups, out_channels),
                    nn.SiLU(),
                    nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
                )
                for _ in range(num_layers)
            ]
        )

        if self.use_attn:
            self.attention_norms = nn.ModuleList([
                nn.GroupNorm(num_groups, out_channels)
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
            if self.down_sample else nn.Identity()
        )

    def forward(self, x, t_emb):
        out = x
        for i in range(self.num_layers):

            # ResNet block
            resnet_input = out
            out = self.resnet_conv_first[i](out)
            out = out + self.t_emb_layer[i](t_emb)[:, :, None, None]
            if self.dropout is not None:
                out = self.dropout[i](out)
            out = self.resnet_conv_second[i](out)
            out = out + self.residual_input_conv[i](resnet_input)

            # Attention block
            if self.use_attn:
                batch_size, channels, h, w = out.shape
                in_attn = out.reshape(batch_size, channels, h * w)
                in_attn = self.attention_norms[i](in_attn)
                in_attn = in_attn.transpose(1, 2)
                out_attn, _ = self.attentions[i](in_attn, in_attn, in_attn)
                out_attn = out_attn.transpose(1, 2).reshape(batch_size, channels, h, w)
                out = out + out_attn

        out = self.down_sample_conv(out)
        return out


class MidBlock(nn.Module):
    """
    Mid convolutional block with attention.
    1. ResNet block + time embedding
    2. Attention block
    3. ResNet block + time embedding
    """
    def __init__(self, in_channels, out_channels, t_emb_dim, num_heads=4,
                 num_layers=1, dropout=0.0, num_groups=8):
        super().__init__()
        self.num_layers = num_layers

        self.resnet_conv_first = nn.ModuleList(
            [
                nn.Sequential(
                    nn.GroupNorm(num_groups, in_channels if i == 0 else out_channels),
                    nn.SiLU(),
                    nn.Conv2d(in_channels if i == 0 else out_channels, out_channels,
                              kernel_size=3, stride=1, padding=1)
                )
                for i in range(num_layers + 1)
            ]
        )
        self.t_emb_layer = nn.ModuleList([
            nn.Sequential(
                nn.SiLU(),
                nn.Linear(t_emb_dim, out_channels)
            )
            for _ in range(num_layers + 1)
        ])

        self.dropout = nn.ModuleList([nn.Dropout(dropout) for _ in range(num_layers + 1)]) if dropout > 0 else None

        self.resnet_conv_second = nn.ModuleList(
            [
                nn.Sequential(
                    nn.GroupNorm(num_groups, out_channels),
                    nn.SiLU(),
                    nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
                )
                for _ in range(num_layers + 1)
            ]
        )

        self.attention_norms = nn.ModuleList([
            nn.GroupNorm(num_groups, out_channels)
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

    def forward(self, x, t_emb):
        out = x

        # First ResNet block (before attention)
        resnet_input = out
        out = self.resnet_conv_first[0](out)
        out = out + self.t_emb_layer[0](t_emb)[:, :, None, None]
        if self.dropout is not None:
            out = self.dropout[0](out)
        out = self.resnet_conv_second[0](out)
        out = out + self.residual_input_conv[0](resnet_input)

        for i in range(self.num_layers):
            # Attention block
            batch_size, channels, h, w = out.shape
            in_attn = out.reshape(batch_size, channels, h * w)
            in_attn = self.attention_norms[i](in_attn)
            in_attn = in_attn.transpose(1, 2)
            out_attn, _ = self.attentions[i](in_attn, in_attn, in_attn)
            out_attn = out_attn.transpose(1, 2).reshape(batch_size, channels, h, w)
            out = out + out_attn

            # ResNet block
            resnet_input = out
            out = self.resnet_conv_first[i + 1](out)
            out = out + self.t_emb_layer[i + 1](t_emb)[:, :, None, None]
            if self.dropout is not None:
                out = self.dropout[i + 1](out)
            out = self.resnet_conv_second[i + 1](out)
            out = out + self.residual_input_conv[i + 1](resnet_input)

        return out


class UpBlock(nn.Module):
    """
    Up convolutional block with attention.
    1. Upsampling
    2. Concatenate skip
    3. ResNet block + time embedding
    4. Attention block
    """

    def __init__(self, in_channels, out_channels, t_emb_dim, up_sample=True,
                 num_heads=4, num_layers=1, dropout=0.0, use_attn=True, num_groups=8):
        super().__init__()
        self.num_layers = num_layers
        self.up_sample = up_sample
        self.use_attn = use_attn

        self.resnet_conv_first = nn.ModuleList(
            [
                nn.Sequential(
                    nn.GroupNorm(num_groups, in_channels if i == 0 else out_channels),
                    nn.SiLU(),
                    nn.Conv2d(in_channels if i == 0 else out_channels, out_channels, kernel_size=3, stride=1, padding=1)
                )
                for i in range(num_layers)
            ]
        )

        self.t_emb_layer = nn.ModuleList([
            nn.Sequential(
                nn.SiLU(),
                nn.Linear(t_emb_dim, out_channels)
            )
            for _ in range(num_layers)
        ])

        self.dropout = nn.ModuleList([nn.Dropout(dropout) for _ in range(num_layers)]) if dropout > 0 else None

        self.resnet_conv_second = nn.ModuleList(
            [
                nn.Sequential(
                    nn.GroupNorm(num_groups, out_channels),
                    nn.SiLU(),
                    nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
                )
                for _ in range(num_layers)
            ]
        )

        if self.use_attn:
            self.attention_norms = nn.ModuleList([
                nn.GroupNorm(num_groups, out_channels)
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

        self.up_sample_conv = nn.ConvTranspose2d(in_channels // 2, in_channels // 2, kernel_size=4, stride=2, padding=1) if self.up_sample else nn.Identity()

    def forward(self, x, out_down, t_emb):
        x = self.up_sample_conv(x)
        x = torch.cat([x, out_down], dim=1)

        out = x
        for i in range(self.num_layers):
            # ResNet block
            resnet_input = out
            out = self.resnet_conv_first[i](out)
            out = out + self.t_emb_layer[i](t_emb)[:, :, None, None]
            if self.dropout is not None:
                out = self.dropout[i](out)
            out = self.resnet_conv_second[i](out)
            out = out + self.residual_input_conv[i](resnet_input)

            # Attention block
            if self.use_attn:
                batch_size, channels, h, w = out.shape
                in_attn = out.reshape(batch_size, channels, h * w)
                in_attn = self.attention_norms[i](in_attn)
                in_attn = in_attn.transpose(1, 2)
                out_attn, _ = self.attentions[i](in_attn, in_attn, in_attn)
                out_attn = out_attn.transpose(1, 2).reshape(batch_size, channels, h, w)
                out = out + out_attn

        return out


class UNet(nn.Module):
    """Attention U-Net used for DDPM."""

    def __init__(self, model_config):
        super().__init__()
        in_channels = model_config["im_channels"]
        self.down_channels = model_config["down_channels"]
        self.mid_channels = model_config["mid_channels"]
        self.t_emb_dim = model_config["t_emb_dim"]
        self.down_sample = model_config["down_sample"]
        self.num_down_layers = model_config["num_down_layers"]
        self.num_mid_layers = model_config["num_mid_layers"]
        self.num_up_layers = model_config["num_up_layers"]
        self.dropout = model_config.get("dropout", 0.0)
        self.final_channels = model_config.get("final_channels", self.down_channels[0])
        self.num_groups = model_config.get("num_groups", 8)
        self.num_heads = model_config.get("num_heads", 4)

        assert self.mid_channels[0] == self.down_channels[-1]
        assert self.mid_channels[-1] == self.down_channels[-2]
        assert len(self.down_sample) == len(self.down_channels) - 1

        self.t_proj = nn.Sequential(
            nn.Linear(self.t_emb_dim, self.t_emb_dim),
            nn.SiLU(),
            nn.Linear(self.t_emb_dim, self.t_emb_dim)
        )

        self.conv_in = nn.Conv2d(in_channels, self.down_channels[0], kernel_size=3, padding=1)

        attn_stages = model_config.get("attn_stages")
        if attn_stages is None:
            attn_stages = [False] * (len(self.down_channels) - 2) + [True]

        self.downs = nn.ModuleList([])
        for i in range(len(self.down_channels) - 1):
            self.downs.append(DownBlock(
                self.down_channels[i],
                self.down_channels[i + 1],
                self.t_emb_dim,
                down_sample=self.down_sample[i],
                num_layers=self.num_down_layers,
                num_heads=self.num_heads,
                dropout=self.dropout,
                use_attn=attn_stages[i],
                num_groups=self.num_groups
            ))

        self.mids = nn.ModuleList([])
        for i in range(len(self.mid_channels) - 1):
            self.mids.append(MidBlock(
                self.mid_channels[i],
                self.mid_channels[i + 1],
                self.t_emb_dim,
                num_layers=self.num_mid_layers,
                num_heads=self.num_heads,
                dropout=self.dropout,
                num_groups=self.num_groups
            ))

        self.ups = nn.ModuleList([])
        for i in reversed(range(len(self.down_channels) - 1)):
            self.ups.append(UpBlock(
                self.down_channels[i] * 2,
                self.down_channels[i - 1] if i != 0 else self.final_channels,
                self.t_emb_dim,
                up_sample=self.down_sample[i],
                num_layers=self.num_up_layers,
                num_heads=self.num_heads,
                dropout=self.dropout,
                use_attn=attn_stages[i],
                num_groups=self.num_groups
            ))

        self.norm_out = nn.GroupNorm(self.num_groups, self.final_channels)
        self.act_out = nn.SiLU()
        self.conv_out = nn.Conv2d(self.final_channels, in_channels, kernel_size=3, padding=1)

    def forward(self, x, t):
        out = self.conv_in(x)

        t_emb = get_time_embedding(t.to(x.device).long(), self.t_emb_dim)
        t_emb = self.t_proj(t_emb)

        down_outs = []

        for down in self.downs:
            down_outs.append(out)
            out = down(out, t_emb)

        for mid in self.mids:
            out = mid(out, t_emb)

        for up in self.ups:
            down_out = down_outs.pop()
            out = up(out, down_out, t_emb)

        out = self.norm_out(out)
        out = self.act_out(out)
        out = self.conv_out(out)
        return out
