import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm

DIM = 768
HEADS = 12


def _init_bert_params(module):
    if isinstance(module, (nn.Linear, nn.Conv1d, nn.Embedding)):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if getattr(module, "bias", None) is not None:
            nn.init.zeros_(module.bias)


class SelfAttention(nn.Module):
    def __init__(self, first):
        super().__init__()
        if first:
            self.relative_attention_bias = nn.Embedding(64, HEADS)
        self.q_proj = nn.Linear(DIM, DIM)
        self.k_proj = nn.Linear(DIM, DIM)
        self.v_proj = nn.Linear(DIM, DIM)
        self.out_proj = nn.Linear(DIM, DIM)

    def _position_bias(self, length, device):
        pos = torch.arange(length, device=device)
        delta = pos[:, None] - pos[None, :]
        distance = delta.abs()
        large = 16 + (torch.log(distance.float() / 16 + 1e-6) / math.log(512 / 16) * 16).long()
        buckets = (delta < 0).long() * 32 + torch.where(distance < 16, distance, large.clamp_max(31))
        return self.relative_attention_bias(buckets).permute(2, 0, 1).contiguous()

    def forward(self, x, padding, position_bias):
        length, batch, _ = x.shape

        def project(layer):
            return layer(x).view(length, batch, HEADS, DIM // HEADS).permute(1, 2, 0, 3)

        q, k, v = project(self.q_proj), project(self.k_proj), project(self.v_proj)
        if position_bias is None:
            position_bias = self._position_bias(length, x.device)
        bias = position_bias.to(q.dtype).unsqueeze(0).expand(batch, -1, -1, -1)
        bias = bias.masked_fill(padding[:, None, None, :], torch.finfo(q.dtype).min)
        output = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        output = output.permute(0, 2, 1, 3).contiguous().view(batch, length, DIM)
        return self.out_proj(output).transpose(0, 1), position_bias


class EncoderLayer(nn.Module):
    def __init__(self, first):
        super().__init__()
        self.self_attn = SelfAttention(first)
        self.self_attn_layer_norm = nn.LayerNorm(DIM)
        self.fc1 = nn.Linear(DIM, 3072)
        self.fc2 = nn.Linear(3072, DIM)
        self.final_layer_norm = nn.LayerNorm(DIM)

    def forward(self, x, padding, position_bias):
        attention, position_bias = self.self_attn(self.self_attn_layer_norm(x), padding, position_bias)
        x = x + attention
        return x + self.fc2(F.gelu(self.fc1(self.final_layer_norm(x)))), position_bias


class TransformerEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.pos_conv = nn.Conv1d(DIM, DIM, kernel_size=64, padding=32, groups=16)
        self.layers = nn.ModuleList(EncoderLayer(first=i == 0) for i in range(8))
        self.layer_norm = nn.LayerNorm(DIM)
        self.apply(_init_bert_params)
        nn.init.normal_(self.pos_conv.weight, std=math.sqrt(4 / (64 * DIM)))
        nn.init.zeros_(self.pos_conv.bias)
        self.pos_conv = nn.Sequential(weight_norm(self.pos_conv, dim=2))

    def forward(self, x, padding):
        x = x.masked_fill(padding.unsqueeze(-1), 0)
        pos = F.gelu(self.pos_conv(x.transpose(1, 2))[..., :-1])
        x = (x + pos.transpose(1, 2)).transpose(0, 1)
        position_bias = None
        for layer in self.layers:
            x, position_bias = layer(x, padding, position_bias)
        return self.layer_norm(x.transpose(0, 1))
