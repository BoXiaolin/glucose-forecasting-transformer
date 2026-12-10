#!/usr/bin/env python3
"""
Training of the decoder-only forecaster (model.py) and of the LSTM and TCN
baselines, pooled over the training patients.

Training data
-------------
The step-36 windows of the T patients are stitched back into contiguous
5-minute runs with build_stride1_test.reconstruct -- the same routine that
built stride1_v2.npz and dense_v2_s6.npz, so training, selection and test share
one preprocessing.  Inside each run every start position whose window
[start, start + L + H_ORIGIN) fits is a training example: every admissible
time point is a forecast origin of the last token, not one in 36.
H_ORIGIN (--origin-hmax, default 24) is the same for every horizon, so the
H = 6, 12, 18, 24 models are trained on exactly the same origins and differ
only in the horizon.

An epoch is a fresh random draw of --epoch-frac of all examples.

Loss
----
Horizon-weighted squared error, w_tau = 1 / Var(y_{t+tau} - y_t), over the
supervised tokens (causal: every token from --min-context-tokens on; bidir:
the last).  Targets that were interpolated rather than observed are dropped
from the loss (--mask-interp-targets 1); interpolated values stay in the input.

Quantile variant (--loss pinball --quantile q)
----------------------------------------------
The squared error is replaced by rho_q(y - yhat) = max(q r, (q - 1) r), with
the same w_tau, the same interpolated-target mask and everything else
unchanged; selection then uses the per-patient pinball loss at q (RMSE would
pull every q toward the median). arch records "loss" and "quantile". The
default --loss mse is the original training, line for line.

Selection
---------
On the V_sel patients of --sel-npz (default dense_v2_s6.npz: stride 6, whole
span observed), forecasting from the last token, scored as in the tables:
per-patient RMSE at each lead in --select-leads, averaged over patients, then
over leads.  The default is the model's own horizon H.  The reported numbers
come afterwards from eval_on_stride1.py on the V_rep test windows.

Usage
-----
    python train.py --horizon 12 --out-dir runs/final/h12_s0
    python train.py --horizon 4 --out-dir runs/ar/h4_s0          # autoregressive
    python train.py --horizon 12 --loss pinball --quantile 0.9 --out-dir runs/q90
    python train.py --horizon 24 --select-leads 6 12 18 24 \
        --out-dir runs/final/joint24_s0
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import pretrain_stage1_mae as s1
except ImportError:
    import pretrain_stage1 as s1
from build_stride1_test import reconstruct                         # noqa: E402
from model import (                                                # noqa: E402
    DecoderForecaster, target_index, supervised_tokens, SCALE_SPAN)
import pk_input as pk                                              # noqa: E402
from lstm_baseline import LSTMForecaster                           # noqa: E402
from tcn_backbone import TCNForecaster                             # noqa: E402

SAMPLE_MIN = 5
DAY_MIN = 1440


# ===========================================================================
# 1.  training bank: stitched runs + every admissible start
# ===========================================================================

def build_bank(X, obs, sm, tod, pid, keep, span, grids=None, pump_cov_hours=6.0):
    """
    X (n, W[, 1]) raw mg/dL, obs (n, W), sm (n,) absolute start minute,
    tod (n,) minute-of-day of each window start, pid (n,).

    Returns flat buffers over all runs of the kept patients
        vals  float32 scaled glucose
        obs   bool    observed (False = interpolated)
        clock float32 minute-of-day of each sample
        pid   int64   patient of each sample
    and `starts`, the flat index of every window start whose span fits in its
    run.  Windows never cross a run boundary.
    """
    X = X.reshape(X.shape[0], -1)
    W = X.shape[1]
    vals, ob, clk, pp, starts, xc = [], [], [], [], [], []
    off = 0
    stats = {"patients": 0, "runs": 0, "runs_used": 0, "points": 0}
    for p in np.unique(pid):
        if p not in keep:
            continue
        m = pid == p
        # clock offset between the absolute minute and minute-of-day; must be a
        # single value per patient, or tod and start_min disagree
        d = np.mod(tod[m].astype(np.float64) - sm[m].astype(np.float64), DAY_MIN)
        dd = np.mod(d - d[0] + DAY_MIN / 2, DAY_MIN) - DAY_MIN / 2
        if np.abs(dd).max() > 1e-3:
            raise SystemExit(f"patient {p}: tod - start_min is not constant "
                             f"mod 1440 (spread {np.abs(dd).max():.3f} min)")
        offset = d[0]
        runs = reconstruct(X[m], obs[m], sm[m], W)
        stats["patients"] += 1
        for ts, vs, os_ in runs:
            stats["runs"] += 1
            n = len(ts)
            vals.append(s1.to_scaled(vs.astype(np.float32)))
            ob.append(os_.astype(bool))
            clk.append(np.mod(ts.astype(np.float64) + offset, DAY_MIN)
                       .astype(np.float32))
            pp.append(np.full(n, p, dtype=np.int64))
            if grids is not None:
                xc.append(pk.covariates_at(grids, p, ts.astype(np.int64),
                                           pump_cov_hours))
            if n >= span:
                starts.append(off + np.arange(n - span + 1, dtype=np.int64))
                stats["runs_used"] += 1
            off += n
            stats["points"] += n
    bank = {"vals": np.concatenate(vals), "obs": np.concatenate(ob),
            "clock": np.concatenate(clk), "pid": np.concatenate(pp),
            "starts": np.concatenate(starts)}
    if grids is not None:
        bank["xcov"] = np.concatenate(xc)          # raw, standardised by caller
    stats["examples"] = len(bank["starts"])
    return bank, stats


def batches(bank, span, batch_size, frac, rng, origins=None):
    """One epoch: a fresh random `frac` of all starts, in random order.
    With covariates, also yields them at each token's origin (B, N, n_x)."""
    st = bank["starts"]
    n = max(1, int(round(frac * len(st))))
    pick = st[rng.permutation(len(st))[:n]]
    ar = np.arange(span)
    for i in range(0, n - batch_size + 1, batch_size):        # drop_last
        s = pick[i:i + batch_size]
        g = s[:, None] + ar[None, :]
        xc = (bank["xcov"][s[:, None] + origins[None, :]]
              if "xcov" in bank else None)
        yield bank["vals"][g], bank["obs"][g], bank["clock"][s], xc


def horizon_weights_bank(bank, L, H, rng, n_max=500_000):
    """w_tau from increments at the last-token origin of a random subset of
    starts, observed points only, normalised to mean 1."""
    st = bank["starts"]
    s = st[rng.permutation(len(st))[:n_max]] + (L - 1)
    w = np.empty(H, dtype=np.float64)
    for tau in range(1, H + 1):
        ok = bank["obs"][s] & bank["obs"][s + tau]
        inc = bank["vals"][s + tau][ok] - bank["vals"][s][ok]
        w[tau - 1] = 1.0 / inc.var()
    return (w / w.mean()).astype(np.float32)


# ===========================================================================
# 2.  selection set and per-patient scoring
# ===========================================================================

def load_selection(path, keep, L, H, grids=None, origins=None, mu=None, sd=None,
                   pump_cov_hours=6.0):
    z = np.load(path)
    m = np.isin(z["pid"], keep)
    X = z["X"][m].reshape(int(m.sum()), -1)
    if X.shape[1] < L + H:
        raise SystemExit(f"{path}: windows of {X.shape[1]} points, need L+H = "
                         f"{L + H}")
    out = {"x": s1.to_scaled(X[:, :L + H].astype(np.float32)),
           "tod": z["tod"][m].astype(np.float32),
           "pid": z["pid"][m].astype(np.int64)}
    if grids is not None:
        if "start_min" not in z.files:
            raise SystemExit(f"{path} has no start_min; cannot join covariates")
        sm = z["start_min"][m].astype(np.int64)
        mins = sm[:, None] + origins[None, :].astype(np.int64) * 5
        xc = np.zeros((len(sm), len(origins), pk.N_X), np.float32)
        for p in np.unique(out["pid"]):
            k = out["pid"] == p
            xc[k] = pk.covariates_at(grids, p, mins[k], pump_cov_hours)
        out["xcov"] = pk.apply_standardiser(xc, mu, sd)
    return out


@torch.no_grad()
def score_pp(model, sel, L, leads, device, amp, amp_dtype, bs=8192, q=None):
    """Per-patient RMSE at each lead, averaged over patients (table metric).
    With q set (--loss pinball) the selection score is instead the per-patient
    mean pinball loss at q, averaged over patients and leads; RMSE and the
    coverage P(y < yhat) are still reported."""
    model.eval()
    preds = []
    for i in range(0, len(sel["x"]), bs):
        xb = torch.from_numpy(sel["x"][i:i + bs, :L]).to(device)
        tb = torch.from_numpy(sel["tod"][i:i + bs]).to(device)
        extra = (torch.from_numpy(sel["xcov"][i:i + bs]).to(device),) \
            if "xcov" in sel else ()
        with torch.autocast(device_type=device.type, dtype=amp_dtype,
                            enabled=amp):
            preds.append(model(xb, tb, *extra)[:, -1].float().cpu().numpy())
    pr = np.concatenate(preds)
    out = {}
    for lead in leads:
        j = lead - 1
        e = (pr[:, j] - sel["x"][:, L - 1 + lead]) * SCALE_SPAN
        ep = (sel["x"][:, L - 1] - sel["x"][:, L - 1 + lead]) * SCALE_SPAN
        rm, rp, pb, cv = [], [], [], []
        for p in np.unique(sel["pid"]):
            k = sel["pid"] == p
            rm.append(np.sqrt((e[k] ** 2).mean()))
            rp.append(np.sqrt((ep[k] ** 2).mean()))
            if q is not None:
                r = -e[k]                                  # y - yhat, mg/dL
                pb.append(np.maximum(q * r, (q - 1.0) * r).mean())
                cv.append((r < 0).mean())                  # P(y < yhat)
        out[lead] = {"pp_rmse": float(np.mean(rm)),
                     "persistence_pp_rmse": float(np.mean(rp))}
        if q is not None:
            out[lead]["pp_pinball"] = float(np.mean(pb))
            out[lead]["pp_coverage"] = float(np.mean(cv))
    key = "pp_rmse" if q is None else "pp_pinball"
    out["score"] = float(np.mean([out[l][key] for l in leads]))
    return out


def fmt(m, leads):
    return " | ".join(
        f"@{l * SAMPLE_MIN} {m[l]['pp_rmse']:.3f}"
        + (f" pinball {m[l]['pp_pinball']:.3f} cov {m[l]['pp_coverage']:.3f}"
           if "pp_pinball" in m[l] else "")
        for l in leads)


# ===========================================================================
# 3.  main
# ===========================================================================

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-npz", type=Path,
                   default=Path("replacebg_w96/replacebg_v2_train_w96.npz"))
    p.add_argument("--sel-npz", type=Path,
                   default=Path("replacebg_w96/dense_v2_s6.npz"))
    p.add_argument("--split-file", type=Path,
                   default=Path("replacebg_w96/split_v2.json"))
    p.add_argument("--out-dir", type=Path, required=True)

    p.add_argument("--input-len", type=int, default=72)
    p.add_argument("--horizon", type=int, required=True, help="H, in 5-min steps")
    p.add_argument("--origin-hmax", type=int, default=24,
                   help="every window must have this many future points, for "
                        "every H, so all horizons train on the same origins")
    p.add_argument("--select-leads", type=int, nargs="+", default=None,
                   help="leads scored for selection; default = [H]")
    p.add_argument("--epoch-frac", type=float, default=0.25)
    p.add_argument("--mask-interp-targets", type=int, default=1)
    p.add_argument("--loss-weight", choices=["inv_var", "none"], default="none",
                   help="none (default): plain MSE, every forecast step weighted 1; "
                        "inv_var: w_tau = 1/Var(y_{t+tau} - y_t), normalised to mean 1 "
                        "(the weighting of the runs archived before this change)")

    p.add_argument("--tcn-channels", type=int, default=64)
    p.add_argument("--tcn-levels", type=int, default=3,
                   help="residual blocks, dilation 2^b; receptive field "
                        "1 + 2(k-1)(2^levels - 1) steps (29 = 2.4 h at k = 3)")
    p.add_argument("--tcn-kernel", type=int, default=3)
    p.add_argument("--arch", choices=["transformer", "lstm", "tcn"], default="transformer",
                   help="transformer = the decoder-only forecaster; lstm, tcn = baselines")
    p.add_argument("--lstm-hidden", type=int, default=112)
    p.add_argument("--lstm-layers", type=int, default=2)
    p.add_argument("--attn", choices=["causal", "bidir"], default="causal")
    p.add_argument("--patch-len", type=int, default=4)
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--n-layers", type=int, default=3)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--R-in", type=int, default=2)
    p.add_argument("--min-context-tokens", type=int, default=3)

    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup-epochs", type=int, default=2)
    p.add_argument("--min-lr-frac", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--patience", type=int, default=10,
                   help="early stopping on the selection score; set above "
                        "--epochs to train the full budget")
    p.add_argument("--pk-grids", type=Path, default=None,
                   help="slim pk_grids npz; adds the PK covariates to the token "
                        "embeddings.  Omit for the CGM-only model")
    p.add_argument("--pk-mode", choices=["input"], default="input",
                   help="the covariates enter the token embedding")
    p.add_argument("--pump-cov-hours", type=float, default=24.0,
                   help="a pump record must exist within this many hours at or "
                        "before the origin for the insulin covariates to count")
    p.add_argument("--loss", choices=["mse", "pinball"], default="mse",
                   help="mse: the weighted squared error (default, unchanged). "
                        "pinball: rho_q(y - yhat) at --quantile, same weights and "
                        "mask; selection then uses the pinball loss at q")
    p.add_argument("--quantile", type=float, default=None,
                   help="q in (0, 1) for --loss pinball")
    p.add_argument("--save-last", type=int, default=1,
                   help="also write ckpt_last.pt, the model after the final "
                        "epoch -- the one to report under a fixed budget")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--amp", choices=["auto", "bf16", "fp16", "off"], default="auto")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    L, H = args.input_len, args.horizon
    if H > args.origin_hmax:
        raise SystemExit("--horizon cannot exceed --origin-hmax")
    span = L + args.origin_hmax
    leads = args.select_leads or [H]
    if args.loss == "pinball":
        if args.quantile is None or not 0.0 < args.quantile < 1.0:
            raise SystemExit("--loss pinball needs --quantile in (0, 1)")
        Q = float(args.quantile)
    else:
        if args.quantile is not None:
            raise SystemExit("--quantile only applies to --loss pinball")
        Q = None
    if max(leads) > H:
        raise SystemExit("--select-leads cannot exceed --horizon")

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.amp == "off" or device.type != "cuda":
        amp, amp_dtype = False, torch.float32
    elif args.amp == "bf16" or (args.amp == "auto" and torch.cuda.is_bf16_supported()):
        amp, amp_dtype = True, torch.bfloat16
    else:
        amp, amp_dtype = True, torch.float16
    print(f"[env] torch {torch.__version__} | {device} | amp={amp} {amp_dtype}")

    # ---- split -------------------------------------------------------------
    man = json.loads(args.split_file.read_text())
    fp = s1.split_fingerprint(man)
    fit = {int(x) for k in ("P", "S") for x in man[k]}
    sel_key, _rep_key = s1.val_and_report_keys(man)
    sel_ids = np.asarray(man[sel_key], dtype=np.int64)
    assert not (fit & set(sel_ids.tolist())), "selection patients overlap P u S"
    print(f"[split] {fp} | fit on P u S ({len(fit)}) | select on {sel_key} "
          f"({len(sel_ids)})")

    # ---- training bank -------------------------------------------------------
    t0 = time.time()
    z = np.load(args.train_npz)
    if not set(np.unique(z["pid"]).tolist()) <= fit:
        extra = set(np.unique(z["pid"]).tolist()) - fit
        raise SystemExit(f"{args.train_npz} holds {len(extra)} patients outside "
                         f"P u S")
    grids = pk.Grids(args.pk_grids) if args.pk_grids is not None else None
    bank, st = build_bank(z["X"], z["observed_mask"], z["start_min"].astype(np.int64),
                          z["tod"], z["pid"].astype(np.int64), fit, span,
                          grids=grids, pump_cov_hours=args.pump_cov_hours)
    del z
    origins = ((np.arange(L // args.patch_len) + 1) * args.patch_len - 1).astype(np.int64)
    pk_meta = None
    if grids is not None:
        no_grid = sorted(set(np.unique(bank["pid"]).tolist())
                         - {p for p in fit if grids.has(p)})
        mu, sd = pk.fit_standardiser(bank["xcov"])
        print(f"[pk] {Path(grids.path).name} | {pk.coverage_report(bank['xcov'])} "
              f"over training samples | no grid: {no_grid} | pump-cov "
              f"{args.pump_cov_hours} h")
        print(f"[pk] standardiser mu {np.round(mu, 3).tolist()} sd "
              f"{np.round(sd, 3).tolist()} for {pk.PK_NAMES}")
        bank["xcov"] = pk.apply_standardiser(bank["xcov"], mu, sd)
        pk_meta = {"grids": Path(grids.path).name, "names": pk.PK_NAMES,
                   "n_x": pk.N_X, "mu": mu.tolist(), "sd": sd.tolist(),
                   "pump_cov_hours": args.pump_cov_hours}
    if args.dry_run:
        bank["starts"] = bank["starts"][rng.permutation(len(bank["starts"]))[:20000]]
    print(f"[bank] {st['patients']} patients, {st['runs']} runs "
          f"({st['runs_used']} >= {span} pts), {st['points']:,} points, "
          f"{len(bank['starts']):,} examples, observed {bank['obs'].mean():.2%} "
          f"| {time.time() - t0:.0f}s")

    sel = load_selection(args.sel_npz, sel_ids, L, max(leads), grids=grids,
                         origins=origins,
                         mu=None if pk_meta is None else np.array(pk_meta["mu"], np.float32),
                         sd=None if pk_meta is None else np.array(pk_meta["sd"], np.float32),
                         pump_cov_hours=args.pump_cov_hours)
    if "xcov" in sel:
        print(f"[pk] selection set: {pk.coverage_report(sel['xcov'][:, -1])} at the "
              f"last-token origin")
    print(f"[sel] {args.sel_npz.name}: {len(sel['x']):,} windows, "
          f"{len(np.unique(sel['pid']))} patients, leads {leads}")

    # ---- model -----------------------------------------------------------------
    if args.arch == "tcn":
        if grids is not None:
            raise SystemExit("the TCN is CGM-only; drop --pk-grids")
        # put dG and d2G on the scale of G, measured on observed training data
        # (runs are concatenated in the bank, so the few differences across a
        # run boundary are trimmed out with the 0.1% tails)
        def tsd(a):
            lo_, hi_ = np.quantile(a, [0.001, 0.999])
            return float(a[(a >= lo_) & (a <= hi_)].std())
        v, o = bank["vals"], bank["obs"]
        d1 = np.diff(v); o1 = o[1:] & o[:-1]
        d2 = np.diff(d1); o2 = o1[1:] & o1[:-1]
        g_sd = tsd(v[o])
        tcn_scale = (g_sd / tsd(d1[o1]), g_sd / tsd(d2[o2]))
        model = TCNForecaster(L=L, H=H, patch_len=args.patch_len,
                              channels=args.tcn_channels, levels=args.tcn_levels,
                              kernel=args.tcn_kernel, dropout=args.dropout,
                              R_in=args.R_in, d1_scale=tcn_scale[0],
                              d2_scale=tcn_scale[1]).to(device)
        print(f"[tcn] channels G, dG x {tcn_scale[0]:.1f}, d2G x {tcn_scale[1]:.1f}"
              f" + {2 * args.R_in} clock | receptive field {model.receptive_field} "
              f"steps ({model.receptive_field * 5 / 60:.1f} h) of L = {L}")
    elif args.arch == "lstm":
        if grids is not None:
            raise SystemExit("the LSTM baseline is CGM-only; drop --pk-grids")
        model = LSTMForecaster(L=L, H=H, patch_len=args.patch_len,
                               hidden=args.lstm_hidden, n_layers=args.lstm_layers,
                               dropout=args.dropout, R_in=args.R_in).to(device)
    else:
        extra_kw = {} if grids is None else {"mode": args.pk_mode}
        Model = DecoderForecaster if grids is None else pk.DecoderForecasterPK
        model = Model(**extra_kw, L=L, H=H, patch_len=args.patch_len, d=args.d_model,
                      n_layers=args.n_layers, n_heads=args.n_heads,
                      dropout=args.dropout, R_in=args.R_in,
                      causal=(args.attn == "causal")).to(device)
    assert np.array_equal(model.t_end.cpu().numpy(), origins)
    tgt_idx = target_index(model)
    sup = supervised_tokens(model, args.min_context_tokens)
    assert int(tgt_idx.max()) < span
    if args.loss_weight == "none":
        w_tau = torch.ones(H, device=device)
    else:
        w_tau = torch.tensor(horizon_weights_bank(bank, L, H, rng), device=device)
    n_par = sum(q.numel() for q in model.parameters())
    print(f"[model] {args.arch} | " + (
          f"LSTM hidden {args.lstm_hidden} x {args.lstm_layers} | H={H} | "
          if args.arch == "lstm" else
          f"TCN {args.tcn_channels} ch x {args.tcn_levels} levels, k={args.tcn_kernel} | "
          f"H={H} | "
          if args.arch == "tcn" else
          f"{args.attn} | pk {None if grids is None else args.pk_mode} | H={H} | "
          f"d={args.d_model} x {args.n_layers} | ") +
          f"{n_par:,} params | "
          f"supervised tokens {(sup + 1).tolist()}")
    print(f"[loss] {args.loss}" + (f" q={Q}" if Q is not None else "") + " | "
          f"{args.loss_weight} | w_tau {np.round(w_tau.cpu().numpy(), 2).tolist()} | "
          f"mask interpolated targets: {bool(args.mask_interp_targets)}")

    decay, no_decay = [], []
    for n_, q in model.named_parameters():
        (decay if q.ndim >= 2 and n_ != "pos" else no_decay).append(q)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95))
    scaler = s1.make_grad_scaler(device.type,
                                 enabled=amp and amp_dtype is torch.float16)
    steps = max(1, int(round(args.epoch_frac * len(bank["starts"]))) // args.batch_size)
    warm = args.warmup_epochs * steps
    total = max(args.epochs * steps - warm, 1)

    def lr_at(k):
        if k < warm:
            return args.lr * (k + 1) / max(warm, 1)
        pr = min((k - warm) / total, 1.0)
        return args.lr * (args.min_lr_frac + (1 - args.min_lr_frac)
                          * 0.5 * (1 + math.cos(math.pi * pr)))

    static = {
        "arch": {"L": L, "H": H, "patch_len": args.patch_len, "d": args.d_model,
                 "n_layers": args.n_layers, "n_heads": args.n_heads,
                 "R_in": args.R_in,
                 "attn": args.attn, "n_x": 0 if pk_meta is None else pk.N_X,
                 "pk_mode": None if pk_meta is None else args.pk_mode,
                 "model": args.arch, "lstm_hidden": args.lstm_hidden,
                 "lstm_layers": args.lstm_layers,
                 "loss": args.loss, "quantile": Q,
                 "tcn_channels": args.tcn_channels, "tcn_levels": args.tcn_levels,
                 "tcn_kernel": args.tcn_kernel,
                 "tcn_scale": (list(tcn_scale) if args.arch == "tcn" else None)},
        "pk": pk_meta,
        "scaler": {"kind": "fixed_affine", "lo": s1.SENTINEL_LO, "span": SCALE_SPAN},
        "w_tau": w_tau.cpu().tolist(), "split_fingerprint": fp, "bank": st,
        "args": {k: (str(v) if isinstance(v, Path) else v)
                 for k, v in vars(args).items()},
    }

    m0 = score_pp(model, sel, L, leads, device, amp, amp_dtype, q=Q)
    print(f"[base] sel persistence " + " | ".join(
        f"@{l * 5} {m0[l]['persistence_pp_rmse']:.3f}" for l in leads)
        + f"; untrained model {fmt(m0, leads)} -- must match")

    # ---- loop ------------------------------------------------------------------
    stop = s1.Interrupted()
    hist, best, best_ep, g = [], float("inf"), -1, 0
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        run, seen = 0.0, 0
        for xv, ov, tod, xc in batches(bank, span, args.batch_size, args.epoch_frac,
                                       rng, origins):
            for gr in opt.param_groups:
                gr["lr"] = lr_at(g)
            x = torch.from_numpy(xv).to(device, non_blocking=True)
            tod = torch.from_numpy(tod).to(device, non_blocking=True)
            y = x[:, tgt_idx][:, sup]                                # (B, |N|, H)
            with torch.autocast(device_type=device.type, dtype=amp_dtype,
                                enabled=amp):
                yhat = (model(x[:, :L], tod) if xc is None else
                        model(x[:, :L], tod, torch.from_numpy(xc).to(device)))
            if Q is None:
                err2 = (yhat.float()[:, sup] - y) ** 2 * w_tau
            else:                                   # name kept: per-element loss
                r = y - yhat.float()[:, sup]
                err2 = torch.maximum(Q * r, (Q - 1.0) * r) * w_tau
            if args.mask_interp_targets:
                om = torch.from_numpy(ov).to(device)[:, tgt_idx][:, sup].float()
                loss = (err2 * om).sum() / om.sum().clamp_min(1.0)
            else:
                loss = err2.mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(opt)
            scaler.update()
            run += loss.item() * len(xv)
            seen += len(xv)
            g += 1
            if stop.requested:
                break
        if stop.requested:
            s1.atomic_save({**static, "epoch": ep, "model": model.state_dict(),
                            "interrupted": stop.signame},
                           args.out_dir / "ckpt_interrupt.pt")
            print(f"[save] interrupted by {stop.signame}")
            break

        ms = score_pp(model, sel, L, leads, device, amp, amp_dtype, q=Q)
        hist.append({"epoch": ep, "lr": lr_at(g - 1), "train_loss": run / max(seen, 1),
                     "sel": {str(k): v for k, v in ms.items()}})
        print(f"[ep {ep:3d}] train {run / max(seen, 1):.5f} | sel {fmt(ms, leads)}"
              f" | score {ms['score']:.3f} | lr {lr_at(g - 1):.1e} | "
              f"{time.time() - t0:.0f}s", flush=True)
        if ms["score"] < best - 1e-6:
            best, best_ep = ms["score"], ep
            s1.atomic_save({**static, "epoch": ep, "sel": ms,
                            "model": model.state_dict()},
                           args.out_dir / "ckpt_best.pt")
        elif ep - best_ep >= args.patience:
            print(f"[stop] no selection improvement for {args.patience} epochs")
            break
        (args.out_dir / "history.json").write_text(json.dumps(hist, indent=2) + "\n")
        if args.dry_run and ep >= 1:
            print("[dry-run] plumbing OK")
            break

    (args.out_dir / "history.json").write_text(json.dumps(hist, indent=2) + "\n")
    if args.save_last and hist and not stop.requested:
        s1.atomic_save({**static, "epoch": hist[-1]["epoch"], "sel": ms,
                        "model": model.state_dict()},
                       args.out_dir / "ckpt_last.pt")
        print(f"[save] ckpt_last.pt = epoch {hist[-1]['epoch']} | selection score "
              f"{ms['score']:.3f}")
    if best_ep >= 0:
        print(f"\n[done] best epoch {best_ep} | selection score {best:.3f} "
              f"(per-patient {'RMSE' if Q is None else f'pinball q={Q}'} at "
              f"leads {leads}) -> {args.out_dir / 'ckpt_best.pt'}")
        print("       report with eval_on_stride1.py on the V_rep test windows")


if __name__ == "__main__":
    main()
