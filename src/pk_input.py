"""
Insulin and carbohydrate covariates for the decoder-only forecaster (early
fusion): every token's embedding gets W_X X_{t_n}, with X read at the LAST
observed sample of the token (t_n), so under the causal mask token n sees X
only up to t_n. The read-out is unchanged.

X_t is 6-dimensional:

    [ m_ins * (IOB, RaI),  m_carb * (COB, RaC),  m_ins,  m_carb ]

IOB / RaI and COB / RaC are insulin and carbohydrate on board and their rates
of appearance from a two-compartment pharmacokinetic model, precomputed on a
grid per patient.

    m_ins   inside the patient's grid, past the PK warm-up, and a pump record at
            or BEFORE t within --pump-cov-hours (a flag that depended on later
            records would leak, since it is a model input)
    m_carb  m_ins and the patient has bolus-wizard carb records at all
            (has_carb); without it COB/RaC are identically 0, which means "not
            recorded", not "did not eat".

The four values are standardised on the training patients over the time points
where their flag is 1, then multiplied by the flag, so an unavailable value is
0 = the training mean.
"""

from __future__ import annotations

import numpy as np
import torch


from model import DecoderForecaster

PK_NAMES = ["IOB", "RaI", "COB", "RaC"]
N_X = 6


class Grids:
    """Thin wrapper over the slim pk_grids npz (lazy per-patient access)."""

    def __init__(self, path):
        self.z = np.load(path, allow_pickle=False)
        names = [str(x) for x in self.z["feat_names"]]
        if names[:4] != PK_NAMES:
            raise SystemExit(f"{path}: features {names}, expected {PK_NAMES}")
        self.dt = int(self.z["dt"])
        self.warm = int(self.z["warmup_min"])
        self.path = str(path)

    def has(self, pid):
        return f"{int(pid)}_feat" in self.z.files


def covariates_at(G: Grids, pid: int, minutes: np.ndarray,
                  pump_cov_hours: float) -> np.ndarray:
    """
    Raw covariates at absolute minutes `minutes` (any shape) of one patient.
    Returns float32 (..., 6): IOB, RaI, COB, RaC (0 where unavailable), m_ins,
    m_carb.
    """
    shp = minutes.shape
    t = minutes.reshape(-1).astype(np.int64)
    out = np.zeros((t.size, N_X), dtype=np.float32)
    pid = int(pid)
    if not G.has(pid):
        return out.reshape(*shp, N_X)
    z = G.z
    g0 = int(z[f"{pid}_g0"])
    F = z[f"{pid}_feat"]
    pump = z[f"{pid}_pump_any"].astype(np.int64)
    has_carb = bool(z[f"{pid}_has_carb"]) if f"{pid}_has_carb" in z.files else False

    k = (t - g0) // G.dt
    inside = (k >= 0) & (k < len(F))
    warm = t >= g0 + G.warm
    if pump.size:
        j = np.searchsorted(pump, t, side="right") - 1      # last record <= t
        near = (j >= 0) & ((t - pump[np.clip(j, 0, None)]) <= pump_cov_hours * 60)
    else:
        near = np.zeros(t.size, bool)
    m_ins = inside & warm & near
    m_carb = m_ins & has_carb

    kk = k[m_ins]
    vals = F[kk].astype(np.float32)                         # (n_ok, 4)
    out[m_ins, 0:2] = vals[:, 0:2]
    mc = m_carb[m_ins]
    out[np.flatnonzero(m_ins)[mc], 2:4] = vals[mc, 2:4]
    out[:, 4] = m_ins
    out[:, 5] = m_carb
    return out.reshape(*shp, N_X)


def fit_standardiser(X: np.ndarray):
    """mean / sd of the 4 values over time points where their flag is 1."""
    X = X.reshape(-1, N_X)
    mu, sd = np.zeros(4), np.ones(4)
    for c, flag in ((0, 4), (1, 4), (2, 5), (3, 5)):
        ok = X[:, flag] > 0.5
        if ok.sum() > 1:
            mu[c] = X[ok, c].mean()
            sd[c] = X[ok, c].std() or 1.0
    return mu.astype(np.float32), sd.astype(np.float32)


def apply_standardiser(X: np.ndarray, mu, sd) -> np.ndarray:
    X = X.astype(np.float32, copy=True)
    for c, flag in ((0, 4), (1, 4), (2, 5), (3, 5)):
        X[..., c] = (X[..., c] - mu[c]) / sd[c] * X[..., flag]
    return X


def coverage_report(X: np.ndarray) -> str:
    X = X.reshape(-1, N_X)
    return (f"insulin flag {X[:, 4].mean():.1%} | carb flag {X[:, 5].mean():.1%}")

PK_MODES = ("input",)


class DecoderForecasterPK(DecoderForecaster):
    """DecoderForecaster with the PK covariates added to every token embedding."""

    def __init__(self, n_x: int = N_X, mode: str = "input", **kw):
        super().__init__(**kw)
        if mode not in PK_MODES:
            raise ValueError(f"pk mode {mode!r} not in {PK_MODES}")
        self.n_x, self.mode = n_x, mode
        d = self.value_embed.out_features
        self.WX = torch.nn.Linear(n_x, d, bias=False)                 # W_X
        torch.nn.init.xavier_uniform_(self.WX.weight)
        # the zero-initialised read-out keeps the untrained model at persistence

    def forward(self, y_in, tod_start, xcov):
        """xcov (B, N, n_x): standardised covariates at each token's origin."""
        patches, h = self.encode(y_in, tod_start, extra=self.WX(xcov.to(self.pos.dtype)))
        return patches[..., -1][..., None] + self.D(h)
