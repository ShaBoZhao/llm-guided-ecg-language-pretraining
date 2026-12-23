import os
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .wavlm import DIM, TransformerEncoder

CHECKPOINT = Path(os.environ["WAVLM_CHECKPOINT"]).expanduser()
PATCH = 20


class MultiScaleStem(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 1, kernel_size=11, padding=5)
        self.conv2 = nn.Conv1d(1, 1, kernel_size=11, padding=5)
        self.proj_lead = nn.Linear(PATCH, 64)
        self.token_ln = nn.LayerNorm(DIM)
        self.ms_short = nn.Conv1d(DIM, DIM, kernel_size=3, padding=1, groups=DIM)
        self.ms_mid = nn.Conv1d(DIM, DIM, kernel_size=5, padding=4, dilation=2, groups=DIM)
        self.ms_long = nn.Conv1d(DIM, DIM, kernel_size=9, padding=16, dilation=4, groups=DIM)
        self.ms_fuse = nn.Conv1d(DIM * 3, DIM, kernel_size=1)
        self.ms_ln = nn.LayerNorm(DIM)
        self.bypass = nn.Conv1d(DIM, DIM, kernel_size=1)
        self.out_ln = nn.LayerNorm(DIM)

    def forward(self, x):
        batch, leads, length = x.shape
        x = x.reshape(batch * leads, 1, length)
        with torch.backends.cudnn.flags(enabled=False):
            x = F.gelu(self.conv1(x))
            x = F.gelu(self.conv2(x))

        patches = x.unfold(2, PATCH, PATCH).squeeze(1)
        tokens = self.proj_lead(patches).reshape(batch, leads, -1, 64)
        tokens = tokens.permute(0, 2, 1, 3).contiguous().view(batch, -1, DIM)
        features = self.token_ln(tokens).transpose(1, 2).contiguous()
        with torch.backends.cudnn.flags(enabled=False):
            scales = [F.gelu(conv(features)) for conv in (self.ms_short, self.ms_mid, self.ms_long)]
            fused = F.gelu(self.ms_fuse(torch.cat(scales, dim=1)))
            bypass = self.bypass(features)
        fused = self.ms_ln(fused.transpose(1, 2).contiguous())
        return self.out_ln(fused + bypass.transpose(1, 2).contiguous())


class ECGEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = MultiScaleStem()
        self.scale_mlp = nn.Sequential(nn.Linear(12, 4 * DIM), nn.GELU(), nn.Linear(4 * DIM, 2 * DIM))
        self.transformer = TransformerEncoder()

    def forward(self, ecg, mask):
        valid = mask[:, None, :].float()
        count = valid.sum(-1).clamp_min(1.0)
        mean = (ecg * valid).sum(-1) / count
        centered = ecg - mean[..., None]
        var = (centered ** 2 * valid).sum(-1) / count
        std = torch.sqrt(var + 1e-5)
        tokens = self.stem(centered / (std[..., None] + 1e-5) * valid)
        gamma, beta = self.scale_mlp(torch.log(std + 1e-5)).chunk(2, dim=-1)
        tokens = tokens * (1.0 + gamma[:, None, :]) + beta[:, None, :]

        padding = F.max_pool1d(1.0 - valid, PATCH, stride=PATCH).squeeze(1).bool()
        tokens = self.transformer(tokens, padding)
        weights = (~padding).to(tokens.dtype)
        return (tokens * weights.unsqueeze(-1)).sum(1) / weights.sum(1, keepdim=True).clamp_min(1.0)


def load_encoder():
    encoder = ECGEncoder()
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)["ecg_encoder_state"]
    encoder.load_state_dict({k.removeprefix("backbone."): v for k, v in state.items()}, strict=True)
    return encoder.requires_grad_(False).eval()
