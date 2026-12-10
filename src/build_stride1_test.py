#!/usr/bin/env python3
"""
Build a fixed stride-1 test set on the 12 held-out patients, once, and save it.

Why
---
Every result so far was scored on step=36 windows, so at 120 min only one
forecast every 3 hours was evaluated and most 5-minute samples were never
scored at all. With stride 1 each admissible time point is the evaluated
target exactly once per horizon, which is both the standard convention in the
CGM literature and a much larger effective sample.

The split boundary is NOT recomputed
------------------------------------
The chronological train/test boundary is taken from the existing strided split
so that every earlier number remains comparable. Concretely, for each patient:

    strided rows -> splits(n, 0.70, 0.15, embargo=3, merge_val=True)
    train covers  [start of record, start_min[tr[-1]] + 96*5 )
    test  covers  [start_min[te[0]], start_min[te[-1]] + 96*5 )

A stride-1 window is admitted only if its whole 96-point span lies inside that
test interval, i.e. its start is in [start_min[te[0]], start_min[te[-1]]]. That
guarantees no sample is shared with training: te[0] - tr[-1] = embargo + 1 = 4
strided steps = 720 min, against a 480-min window, so a 240-min gap remains.

The series is recovered, not re-read
------------------------------------
The 5-minute series is not stored in the npz, but it is recoverable exactly:
96-point windows at step 36 overlap by 60 points and tile each segment, and
`start_min` anchors them in absolute time. Overlapping samples are asserted to
agree, which also checks that `start_min` means what we assume.

Admission rules, matched to the existing experiments
----------------------------------------------------
1. The 96 points must be consecutive 5-minute samples -- no segment break.
2. The 120-minute target span must contain no interpolated point
   (`observed_mask`), applied at the LONGEST horizon so all four horizons are
   scored on identical rows. This is the same rule as
   --obs-filter-horizon 24 elsewhere.
3. The input span may contain interpolated points, again matching the existing
   loaders, which filter only the target.

Storage
-------
Windows are not materialised on disk -- that would duplicate every sample 96
times. The file holds the reconstructed series plus the admissible origin
indices, and `load_stride1_test()` builds the arrays on load. Use that helper
rather than re-deriving the windowing, so there is one definition.

Usage
-----
    python build_stride1_test.py \
        --val-npz replacebg_w96/replacebg_val_w96.npz \
        --split-file replacebg_w96/split_PS.json \
        --out replacebg_w96/stride1_test.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pretrain_stage1_mae import (                       # noqa: E402
    to_scaled, split_fingerprint, val_and_report_keys,
)
from split_utils import splits                      # noqa: E402

SAMPLE_MIN = 5
DAY_MIN = 1440


# ===========================================================================
# series reconstruction
# ===========================================================================

def reconstruct(X, obs, sm, L):
    """
    Stitch step-36 windows of one patient into contiguous 5-minute runs.

    Returns a list of (minutes, values, observed) arrays, each strictly
    consecutive at 5-minute spacing.
    """
    t_all = (sm[:, None] + SAMPLE_MIN * np.arange(L)[None, :]).ravel()
    v_all = X.ravel()
    o_all = obs.ravel()
    order = np.argsort(t_all, kind="stable")
    t_s, v_s, o_s = t_all[order], v_all[order], o_all[order]

    first = np.r_[True, np.diff(t_s) != 0]
    ts, vs = t_s[first], v_s[first]
    gid = np.cumsum(first) - 1
    clash = int((np.abs(v_s - vs[gid]) > 1e-6).sum())
    if clash:
        raise SystemExit(f"{clash} overlapping samples disagree -- start_min is "
                         f"not an absolute minute index")
    os_ = np.minimum.reduceat(o_s.astype(np.int8),
                              np.flatnonzero(first)).astype(bool)

    cut = np.flatnonzero(np.diff(ts) != SAMPLE_MIN) + 1
    return list(zip(np.split(ts, cut), np.split(vs, cut), np.split(os_, cut)))


# ===========================================================================
# loader -- the single definition of how windows are formed
# ===========================================================================

def load_stride1_test(path, leads=(6, 12, 18, 24), input_len=72, horizon=24):
    """
    Materialise the saved stride-1 test set.

    Returns a dict with
        x          (N, input_len, 1)  scaled input, float32
        y          (N, horizon)       scaled target, float32
        last       (N,)               scaled last input sample
        tod        (N,)               minute-of-day of the window START,
                                      which is what the encoder's TodEncoding
                                      was trained on
        origin_tod (N,)               minute-of-day of the FORECAST ORIGIN,
                                      = tod + input_len*5 mod 1440, which is
                                      what is known at deployment
        pid        (N,)
        start_min  (N,)               absolute minute of the window start
        target_min (N, horizon)       absolute minute of each target point
    """
    z = np.load(path, allow_pickle=False)
    if int(z["input_len"]) != input_len:
        raise SystemExit(f"file was built for input_len={int(z['input_len'])}, "
                         f"asked for {input_len}")
    h_file = int(z["horizon"])
    if horizon > h_file:
        raise SystemExit(f"file was built for horizon={h_file}, asked for "
                         f"{horizon}; rebuild with a longer horizon")
    # A shorter horizon is fine and is the normal case for the horizon-specific
    # base models: the file stores h_file target points and the caller takes the
    # first `horizon` of them. The observedness filter was applied over the FULL
    # h_file span when the file was built, which is exactly what we want -- every
    # horizon is then scored on identical rows. Requiring equality here made the
    # H = 6/12/18 runs die on startup.
    span = input_len + h_file
    xs, ys, la, td, ot, pd_, sm, tm = [], [], [], [], [], [], [], []
    n_runs = int(z["n_runs"])
    for r in range(n_runs):
        ts = z[f"run{r}_min"]
        vs = z[f"run{r}_val"]
        k0 = z[f"run{r}_origin"]          # admissible forecast origins (index)
        pid = int(z[f"run{r}_pid"])
        if len(k0) == 0:
            continue
        idx = np.arange(span)[None, :] + (k0 - input_len)[:, None]
        w = to_scaled(vs[idx]).astype(np.float32)      # (n, span)
        xs.append(w[:, :input_len, None])
        ys.append(w[:, input_len:input_len + horizon])
        la.append(w[:, input_len - 1])
        td.append((ts[k0 - input_len] % DAY_MIN).astype(np.float32))
        ot.append((ts[k0] % DAY_MIN).astype(np.float32))
        pd_.append(np.full(len(k0), pid, dtype=np.int32))
        sm.append(ts[k0 - input_len])
        tm.append(ts[idx[:, input_len:input_len + horizon]])
    out = {"x": np.concatenate(xs), "y": np.concatenate(ys),
           "last": np.concatenate(la), "tod": np.concatenate(td),
           "origin_tod": np.concatenate(ot), "pid": np.concatenate(pd_),
           "start_min": np.concatenate(sm), "target_min": np.concatenate(tm)}
    # the origin convention must hold exactly
    assert np.allclose((out["tod"] + input_len * SAMPLE_MIN) % DAY_MIN,
                       out["origin_tod"]), "origin_tod inconsistent with tod"
    return out


# ===========================================================================
# main
# ===========================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-npz", type=Path, required=True)
    ap.add_argument("--split-file", type=Path, required=True)
    ap.add_argument("--use-val-set", action="store_true",
                   help="build the file over V_sel instead of V_rep, so that "
                        "hyper-parameter selection and reporting use the same "
                        "stride-1 test convention")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--input-len", type=int, default=72)
    ap.add_argument("--horizon", type=int, default=24,
                    help="longest horizon; the target-observedness filter is "
                         "applied over this whole span so every horizon is "
                         "scored on identical rows")
    ap.add_argument("--fit-frac", type=float, default=0.70)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--embargo", type=int, default=3)
    ap.add_argument("--step", type=int, default=36,
                    help="stride of the source windows, used only to locate "
                         "the split boundary")
    ap.add_argument("--min-train", type=int, default=150)
    ap.add_argument("--confirm-split-policy", action="store_true",
                    help="confirm the standalone chronological split policy in README; "
                         "historical split equivalence has not been verified")
    args = ap.parse_args()
    if not args.confirm_split_policy:
        ap.error("Read the standalone split policy in README and verify your split "
                 "boundaries before using --confirm-split-policy. For historical "
                 "results, reuse the existing stride-1 file.")

    man = json.loads(args.split_file.read_text())
    fp = split_fingerprint(man)
    sel_key, rep_key = val_and_report_keys(man)
    if args.use_val_set:
        # Hyper-parameters have to be chosen on V_sel, and comparing a choice
        # made on a strided test block against numbers reported on a stride-1
        # one leaves a gap that is hard to defend. Building the same object for
        # V_sel lets every selection and every report share one test
        # convention.
        if sel_key is None:
            raise SystemExit("--use-val-set needs V_sel in the split file")
        rep_key = sel_key
    if rep_key is None:
        raise SystemExit("needs V_rep; run make_report_split.py first")
    V = np.asarray(man[rep_key], dtype=np.int64)
    fitted = {int(x) for x in man["P"]} | {int(x) for x in man["S"]}
    assert not (set(V.tolist()) & fitted), "V_rep overlaps a fitted set"
    print(f"[split] fingerprint {fp} | {rep_key}: {len(V)} patients")

    z = np.load(args.val_npz)
    inp, H = args.input_len, args.horizon
    span = inp + H
    L = z["X"].shape[1]
    if span > L:
        raise SystemExit(f"input_len + horizon = {span} exceeds window {L}")

    store = {"fingerprint": np.array(fp), "report_key": np.array(rep_key),
             "input_len": np.array(inp), "horizon": np.array(H),
             "source_npz": np.array(str(args.val_npz)),
             "fit_frac": np.array(args.fit_frac),
             "val_frac": np.array(args.val_frac),
             "embargo": np.array(args.embargo),
             "step": np.array(args.step)}
    r = 0
    tot_strided = tot_stride1 = 0
    rows_report = []

    for pt in np.unique(V):
        sel = z["pid"] == pt
        if not sel.any():
            print(f"  [skip] patient {pt}: absent from {args.val_npz.name}")
            continue
        X = z["X"][sel].astype(np.float64)[:, :, 0]
        obs = (z["observed_mask"][sel].astype(bool) if "observed_mask" in z.files
               else np.ones(X.shape, dtype=bool))
        sm = z["start_min"][sel].astype(np.int64)

        # the split is located on the SAME rows the experiments used: windows
        # surviving the target-observedness filter, in time order
        keep = obs[:, inp:inp + H].all(axis=1)
        smk = sm[keep]
        tr, va, te = splits(len(smk), args.fit_frac, args.val_frac,
                            args.embargo, merge_val=True)
        if len(tr) < args.min_train or len(te) < 30:
            print(f"  [skip] patient {pt}: {len(tr)} train / {len(te)} test "
                  f"strided windows")
            continue
        t_lo, t_hi = int(smk[te[0]]), int(smk[te[-1]])
        train_end = int(smk[tr[-1]]) + (span - 1) * SAMPLE_MIN
        assert t_lo > train_end, (
            f"patient {pt}: test starts at {t_lo} but training data runs to "
            f"{train_end}; the embargo did not separate them")

        runs = reconstruct(X, obs, sm, L)
        n1 = 0
        for ts, vs, ob in runs:
            n = len(ts)
            if n < span:
                continue
            # forecast origin k: input is [k-inp, k), target is [k, k+H)
            k = np.arange(inp, n - H + 1)
            if len(k) == 0:
                continue
            in_span = (ts[k - inp] >= t_lo) & (ts[k - inp] <= t_hi)
            # target span fully observed, over the LONGEST horizon
            csum = np.concatenate([[0], np.cumsum(~ob)])
            tgt_ok = (csum[k + H] - csum[k]) == 0
            ok = k[in_span & tgt_ok]
            if len(ok) == 0:
                continue
            store[f"run{r}_min"] = ts
            store[f"run{r}_val"] = vs.astype(np.float32)
            store[f"run{r}_origin"] = ok.astype(np.int64)
            store[f"run{r}_pid"] = np.array(int(pt))
            r += 1
            n1 += len(ok)
        tot_strided += len(te)
        tot_stride1 += n1
        rows_report.append((int(pt), len(tr), len(te), n1,
                            (t_hi - t_lo) / 1440.0))
        print(f"  patient {int(pt):>4}: {len(tr):5d} train / {len(te):4d} test "
              f"strided -> {n1:6d} stride-1 test windows "
              f"({n1/max(len(te),1):5.1f}x), test span "
              f"{(t_hi-t_lo)/1440:5.1f} days")

    store["n_runs"] = np.array(r)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **store)
    size = args.out.stat().st_size / 1e6
    print(f"\n[write] {args.out}  ({size:.1f} MB, {r} contiguous runs)")
    print(f"        {tot_strided:,} strided test windows -> "
          f"{tot_stride1:,} stride-1 windows "
          f"({tot_stride1/max(tot_strided,1):.1f}x)")

    # ---- verification -------------------------------------------------
    d = load_stride1_test(args.out, input_len=inp, horizon=H)
    print(f"\n[check] materialised {len(d['x']):,} windows, "
          f"{len(np.unique(d['pid']))} patients")
    assert len(d["x"]) == tot_stride1
    ok = True
    for L_ in (6, 12, 18, 24):
        if L_ > H:
            continue
        # each admissible time point must be the scored target exactly once
        # per patient per horizon
        dup = 0
        for pt in np.unique(d["pid"]):
            m = d["pid"] == pt
            tgt = d["target_min"][m][:, L_ - 1]
            u, c = np.unique(tgt, return_counts=True)
            dup += int((c > 1).sum())
        print(f"        lead {L_:2d} ({L_*5:3d} min): "
              f"{'no duplicated target points' if dup == 0 else f'{dup} DUPLICATED'}")
        ok &= dup == 0
    gaps = np.unique(np.diff(np.sort(d["start_min"][d["pid"] == d["pid"][0]])))
    print(f"        origin spacing for the first patient: "
          f"{gaps[:4].tolist()}{' ...' if len(gaps) > 4 else ''} min "
          f"(5 = stride 1, larger values are segment breaks)")
    print(f"        scaled range: x [{d['x'].min():.3f}, {d['x'].max():.3f}], "
          f"y [{d['y'].min():.3f}, {d['y'].max():.3f}]")
    print(f"\n{'all checks passed' if ok else 'CHECKS FAILED'}")

    (args.out.with_suffix(".json")).write_text(json.dumps({
        "fingerprint": fp, "report_key": rep_key,
        "input_len": inp, "horizon": H, "step": args.step,
        "fit_frac": args.fit_frac, "val_frac": args.val_frac,
        "embargo": args.embargo,
        "n_stride1": int(tot_stride1), "n_strided": int(tot_strided),
        "patients": [{"pid": p, "n_train_strided": a, "n_test_strided": b,
                      "n_test_stride1": c, "test_span_days": round(s, 2)}
                     for p, a, b, c, s in rows_report],
        "note": "Stride-1 test windows confined to the span already covered by "
                "the strided test windows, so the train/test boundary is "
                "unchanged and every earlier number stays comparable. Targets "
                "filtered for interpolated points over the full 120-min span, "
                "so all horizons share identical rows.",
    }, indent=2) + "\n")
    print(f"[write] {args.out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
