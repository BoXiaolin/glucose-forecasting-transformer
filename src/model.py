#!/usr/bin/env python3
"""
Decoder-only Transformer for multi-horizon CGM forecasting.

The glucose series is cut into patches of --patch-len samples; each patch is a
token. A causally masked Transformer encodes the tokens, and a linear read-out
maps the representation h_t of the token ending at y_t to the next H values,

    yhat_{t+tau} = y_t + (D h_t)_tau,      tau = 1..H.

Variants used in this repository (train.py):
  direct          H outputs per token, as above
  autoregressive  H = patch length: every token predicts the next patch; longer
                  horizons are obtained by rolling the forecast out
                  (eval_on_stride1.py --ar-horizon)
  quantile        the same read-out trained with the pinball loss (train.py
                  --loss pinball --quantile q, or train_quantile_forecaster.py)

Attention options (--attn)
--------------------------
  causal  decoder-only.  Token n only sees patches 1..n, so every token from
          --min-context-tokens on is supervised on its own next H values
          (multi-origin loss).
  bidir   encoder.  Every token sees the whole window, which contains the
          targets of every token except the last, so ONLY the last token is
          supervised.
  Both variants are evaluated from the last token only.

This module holds the model and the helpers shared by the training and
evaluation scripts; train.py is the training entry point.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: F401

# Shared pieces from stage 1: the scaling, the dataset, the split rules and the
# checkpoint/interrupt plumbing.  Importing them (rather than copying) keeps one
# transform and one partition across every script.
try:
    import pretrain_stage1_mae as s1
except ImportError:
    import pretrain_stage1 as s1

SAMPLE_MIN = s1.SAMPLE_MIN          # 5
DAY_MIN = s1.DAY_MIN                # 1440
SCALE_SPAN = s1.SCALE_SPAN          # 362.0

# Pooled forecaster: fits on every training subject.
FIT_KEYS = ("P", "S")


# ===========================================================================
# 1.  time-of-day features
# ===========================================================================

def fourier_features(minutes: torch.Tensor, R: int,
                     constant: bool) -> torch.Tensor:
    """
    (..., ) minute-of-day -> (..., 2R [+1]):  [1,] sin(r w s), cos(r w s), r=1..R.
    constant=True prepends a constant column.
    """
    w = 2.0 * math.pi / DAY_MIN
    feats = [torch.ones_like(minutes)] if constant else []
    for r in range(1, R + 1):
        feats += [torch.sin(r * w * minutes), torch.cos(r * w * minutes)]
    return torch.stack(feats, dim=-1)

# ===========================================================================
# 2.  model
# ===========================================================================

class SelfAttention(nn.Module):
    def __init__(self, d: int, n_heads: int, dropout: float, causal: bool):
        super().__init__()
        assert d % n_heads == 0
        self.n_heads, self.causal, self.p_drop = n_heads, causal, dropout
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)

    def forward(self, x):
        B, N, d = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.n_heads, d // self.n_heads) \
                             .permute(2, 0, 3, 1, 4)           # each (B, h, N, dh)
        a = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.p_drop if self.training else 0.0,
            is_causal=self.causal)
        return self.out(a.transpose(1, 2).reshape(B, N, d))


class Block(nn.Module):
    """Pre-LN transformer block."""

    def __init__(self, d, n_heads, d_ff, dropout, causal):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.attn = SelfAttention(d, n_heads, dropout, causal)
        self.drop = nn.Dropout(dropout)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, d_ff), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(d_ff, d), nn.Dropout(dropout))

    def forward(self, x):
        x = x + self.drop(self.attn(self.n1(x)))
        return x + self.ff(self.n2(x))



class DecoderForecaster(nn.Module):
    def __init__(self, L=72, H=12, patch_len=4, d=64, n_layers=3, n_heads=4,
                 dropout=0.1, R_in=2, causal=True):
        super().__init__()
        assert L % patch_len == 0, "L must be divisible by patch_len"
        self.L, self.H, self.p = L, H, patch_len
        self.N = L // patch_len
        self.R_in = R_in
        self.causal = causal

        # --- embedding ------------------------------------------------------
        self.value_embed = nn.Linear(patch_len, d)                 # W_in, b_in
        self.pos = nn.Parameter(torch.zeros(self.N, d))            # E^pos
        nn.init.normal_(self.pos, std=0.02)
        self.tod_embed = (nn.Linear(2 * R_in, d, bias=False)       # W_tod
                          if R_in > 0 else None)

        # --- backbone -------------------------------------------------------
        self.blocks = nn.ModuleList([Block(d, n_heads, 4 * d, dropout, causal)
                                     for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d)

        # --- read-out: h_t -> H steps, yhat = y_t + D h_t --------------------
        self.D = nn.Linear(d, H, bias=False)

        self.apply(self._init)
        # Zero-init the read-out: the untrained model predicts persistence
        # (yhat = y_t for every tau), a sensible and stable starting point.
        nn.init.zeros_(self.D.weight)

        # token n (0-based) ends at index t_n = (n+1)p - 1 within the window
        self.register_buffer("t_end", (torch.arange(self.N) + 1) * patch_len - 1,
                             persistent=False)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def clock(self, tod_start: torch.Tensor) -> torch.Tensor:
        """(B,) minute-of-day of window start -> (B, N) clock time s_{t_n}."""
        return (tod_start[:, None] + self.t_end[None, :].to(tod_start.dtype)
                * SAMPLE_MIN) % DAY_MIN

    def encode(self, y_in: torch.Tensor, tod_start: torch.Tensor, extra=None):
        """(B, L) -> patches (B, N, p) and normalised token states (B, N, d)."""
        Bsz = y_in.shape[0]
        patches = y_in.reshape(Bsz, self.N, self.p)                  # y_(n)
        x = self.value_embed(patches) + self.pos
        if self.tod_embed is not None:
            s = self.clock(tod_start)                                # (B, N)
            x = x + self.tod_embed(fourier_features(s, self.R_in, False))
        if extra is not None:
            x = x + extra
        for blk in self.blocks:
            x = blk(x)
        return patches, self.norm(x)

    def forward(self, y_in: torch.Tensor, tod_start: torch.Tensor):
        """
        y_in      (B, L)  scaled glucose, input window only
        tod_start (B,)    minute-of-day of y_in[:, 0]
        returns   (B, N, H) forecasts from every token; [:, -1] is the
                  forecast from the end of the window.
        """
        patches, h = self.encode(y_in, tod_start)
        return patches[..., -1][..., None] + self.D(h)


# ===========================================================================
# 3.  targets, loss, evaluation
# ===========================================================================

def target_index(model: DecoderForecaster) -> torch.Tensor:
    """(N, H) indices into the full window: t_n + tau, tau = 1..H."""
    tau = torch.arange(1, model.H + 1, device=model.t_end.device)
    return model.t_end[:, None] + tau[None, :]


def supervised_tokens(model: DecoderForecaster, min_ctx: int) -> torch.Tensor:
    """Tokens that enter the loss (0-based)."""
    if model.causal:
        return torch.arange(min_ctx - 1, model.N, device=model.t_end.device)
    return torch.tensor([model.N - 1], device=model.t_end.device)




def horizon_weights(ds, L: int, H: int) -> np.ndarray:
    """
    w_tau = 1 / Var(y_{t+tau} - y_t) over the training windows (origin at the
    end of the input), normalised to mean 1 so the loss stays on the scale of
    an unweighted MSE.
    """
    X = ds.X[:, :, 0]
    inc = X[:, L:L + H] - X[:, L - 1:L]
    w = 1.0 / inc.var(axis=0)
    return (w / w.mean()).astype(np.float32)


@torch.no_grad()
def evaluate(model, loader, args, device) -> dict:
    """Forecast from the LAST token only (the deployment setting)."""
    model.eval()
    L, H = args.input_len, args.horizon
    se = torch.zeros(H, dtype=torch.float64, device=device)
    ae = torch.zeros(H, dtype=torch.float64, device=device)
    se_pers = torch.zeros(H, dtype=torch.float64, device=device)
    n = 0
    for x, tod, _obs in loader:
        x = x[:, :, 0].to(device)
        tod = tod.to(device)
        with torch.autocast(device_type=device.type, dtype=args._amp_dtype,
                            enabled=args._amp):
            yhat = model(x[:, :L], tod)[:, -1]
        yhat = yhat.float()
        y = x[:, L:L + H]
        err = yhat - y
        se += (err ** 2).sum(0).double()
        ae += err.abs().sum(0).double()
        se_pers += ((x[:, L - 1:L] - y) ** 2).sum(0).double()
        n += x.shape[0]
    mse = (se / max(n, 1)).cpu().numpy()
    mae = (ae / max(n, 1)).cpu().numpy()
    mse_p = (se_pers / max(n, 1)).cpu().numpy()
    to_mg = lambda v: float(np.sqrt(v) * SCALE_SPAN)
    out = {
        "rmse_mgdl_by_tau": [to_mg(v) for v in mse],
        "mae_mgdl_by_tau": [float(v * SCALE_SPAN) for v in mae],
        "rmse_mgdl": to_mg(mse.mean()),
        "persistence_rmse_mgdl": to_mg(mse_p.mean()),
        "persistence_rmse_mgdl_by_tau": [to_mg(v) for v in mse_p],
        "n": n,
    }
    for minutes in (30, 60):
        tau = minutes // SAMPLE_MIN
        if tau <= H:
            out[f"rmse_{minutes}"] = out["rmse_mgdl_by_tau"][tau - 1]
            out[f"mae_{minutes}"] = out["mae_mgdl_by_tau"][tau - 1]
    return out


def fmt(m: dict) -> str:
    s = f"RMSE {m['rmse_mgdl']:.2f}"
    for minutes in (30, 60):
        if f"rmse_{minutes}" in m:
            s += f" | @{minutes} {m[f'rmse_{minutes}']:.2f}"
    return s


# ===========================================================================
# 4.  split
# ===========================================================================

def load_split(args):
    """
    Returns (fit_ids, forbidden_ids, sel_ids, rep_ids_or_None, fingerprint).
    Reads the stage-1 manifest verbatim; never writes or re-splits.
    """
    z_tr = np.unique(np.load(args.train_npz)["pid"])
    z_va = np.unique(np.load(args.val_npz)["pid"])
    path = args.split_file or (args.train_npz.parent / "split_PS.json")
    if not path.exists():
        print(f"[split] {path} not found: fitting on every subject in the "
              f"train npz and selecting AND reporting on the val npz")
        return z_tr, z_va, z_va, None, None

    man = json.loads(path.read_text())
    fp = s1.split_fingerprint(man)
    fit = np.sort(np.concatenate([np.asarray(man[k], dtype=np.int64)
                                  for k in FIT_KEYS]))
    every = set()
    for k in ("P", "S", "V", "V_sel", "V_rep"):
        if k in man:
            every |= {int(x) for x in man[k]}
    forbidden = np.sort(np.asarray(sorted(every - set(fit.tolist())),
                                   dtype=np.int64))
    if set(fit.tolist()) != set(z_tr.tolist()):
        raise RuntimeError(f"{path}: P u S does not match the train npz "
                           f"subjects")
    val_key, rep_key = s1.val_and_report_keys(man)
    sel = np.asarray(man[val_key], dtype=np.int64)
    rep = np.asarray(man[rep_key], dtype=np.int64) if rep_key else None
    print(f"[split] reloaded {path}, fingerprint {fp}")
    print(f"[split] fit on P u S ({len(fit)} subjects), select on {val_key} "
          f"({len(sel)})" + (f", report on {rep_key} ({len(rep)})"
                             if rep is not None else ""))
    return fit, forbidden, sel, rep, fp


