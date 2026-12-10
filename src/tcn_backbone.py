"""
tcn_backbone.py -- short-context causal TCN forecaster.

Input channels at every 5-minute step i of the window (all causal):

    G_i          scaled glucose (the same fixed affine as every model)
    dG_i         G_i - G_{i-1}                    (0 at i = 0), times d1_scale
    d2G_i        dG_i - dG_{i-1}                  (0 at i <= 1), times d2_scale
    phi(s_i)     2 R_in Fourier features of clock time, as in the transformer

d1_scale and d2_scale put the three channels on comparable scales; the
training script sets them to SD(G) / SD(dG) and SD(G) / SD(d2G) measured on
the training bank, and they are stored in the checkpoint.

Network: 1x1 input projection, then `levels` residual blocks, block b holding
two causal convolutions of kernel k and dilation 2^b (left padding only, so
the output at step i depends on steps <= i), GELU, dropout and a residual
add, then LayerNorm over channels. Receptive field 1 + 2 (k - 1)(2^levels - 1)
steps; the default k = 3, levels = 3 gives 29 steps, about 2.4 h of the 6 h
window, which is what makes it "short-context".

Read-out matches the direct head of the transformer: at every token end
t_n = (n + 1) p - 1 (the same origins the other models are supervised on),

    yhat_{t_n + tau} = G_{t_n} + D h_{t_n},   D zero-initialised,

so the untrained model is persistence, forward returns (B, N, H) and [:, -1]
is the forecast from the end of the window. Because the convolutions are
causal, supervising every token is leak-free, as for the causal transformer.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

SAMPLE_MIN = 5
DAY_MIN = 1440


def _fourier(minutes, R):
    w = 2.0 * math.pi / DAY_MIN
    f = []
    for r in range(1, R + 1):
        f += [torch.sin(r * w * minutes), torch.cos(r * w * minutes)]
    return torch.stack(f, dim=1)                       # (B, 2R, L)


class CausalConv(nn.Module):
    def __init__(self, c_in, c_out, k, dil):
        super().__init__()
        self.pad = (k - 1) * dil
        self.conv = nn.Conv1d(c_in, c_out, k, dilation=dil)

    def forward(self, x):
        return self.conv(F.pad(x, (self.pad, 0)))


class Block(nn.Module):
    def __init__(self, c, k, dil, dropout):
        super().__init__()
        self.c1 = CausalConv(c, c, k, dil)
        self.c2 = CausalConv(c, c, k, dil)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.drop(F.gelu(self.c1(x)))
        h = self.drop(F.gelu(self.c2(h)))
        return x + h


class TCNForecaster(nn.Module):
    def __init__(self, L=72, H=12, patch_len=4, channels=64, levels=3, kernel=3,
                 dropout=0.1, R_in=2, d1_scale=1.0, d2_scale=1.0):
        super().__init__()
        assert L % patch_len == 0
        self.L, self.H, self.p, self.N = L, H, patch_len, L // patch_len
        self.R_in = R_in
        self.K, self.J = H, 1                          # direct read-out
        self.causal = True       # every token is leak-free: supervise all of them
        self.register_buffer("dscale", torch.tensor([1.0, d1_scale, d2_scale]))
        c_in = 3 + 2 * R_in
        self.inp = nn.Conv1d(c_in, channels, 1)
        self.blocks = nn.ModuleList(Block(channels, kernel, 2 ** b, dropout)
                                    for b in range(levels))
        self.norm = nn.LayerNorm(channels)
        self.D = nn.Linear(channels, H, bias=False)
        self.receptive_field = 1 + 2 * (kernel - 1) * (2 ** levels - 1)
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.zeros_(self.D.weight)
        self.register_buffer("t_end", (torch.arange(self.N) + 1) * patch_len - 1,
                             persistent=False)
        self.register_buffer("steps", torch.arange(L), persistent=False)

    def channels(self, y_in, tod_start):
        g = y_in
        d1 = F.pad(g[:, 1:] - g[:, :-1], (1, 0))
        d2 = F.pad(d1[:, 1:] - d1[:, :-1], (1, 0))
        d2 = d2 * (self.steps >= 2).to(d2.dtype)       # needs two differences
        x = torch.stack([g, d1, d2], dim=1) * self.dscale[None, :, None]
        if self.R_in > 0:
            mins = (tod_start[:, None] + self.steps[None, :].to(g.dtype)
                    * SAMPLE_MIN) % DAY_MIN
            x = torch.cat([x, _fourier(mins, self.R_in).to(x.dtype)], dim=1)
        return x                                       # (B, C_in, L)

    def forward(self, y_in, tod_start):
        x = self.inp(self.channels(y_in, tod_start))
        for b in self.blocks:
            x = b(x)
        h = x[:, :, self.t_end].transpose(1, 2)        # (B, N, C)
        h = self.norm(h)
        anchor = y_in[:, self.t_end]                   # G at each origin
        return anchor[..., None] + self.D(h)
