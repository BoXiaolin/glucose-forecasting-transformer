#!/usr/bin/env python3
"""
Population models on the FULL records of all V_rep patients.

A population model never sees the V_rep patients, so every window of every
V_rep patient is fair test data.  This script scores on all of them:

  * the V_rep windows of the eval npz are stitched back into contiguous runs
    with the same build_bank / reconstruct used for training;
  * every stride-1 window of L + 24 points (6 h input, 2 h target) whose span
    is entirely observed (no interpolated point) is a test window -- the same
    observedness rule as stride1_v2.npz;
  * covariate checkpoints get X at each token origin from the grid, with the
    pump-coverage rule and the standardiser stored in the checkpoint.

Both aggregations are reported: per-patient RMSE averaged over patients (the
tables' metric) and RMSE pooled over all windows (Herrero et al. 2024).

Usage
-----
    python eval_full_record.py \
        --ckpts runs/direct/h{6,12,18,24}_s{0,1,2} \
        --ckpt-name ckpt_last.pt \
        --pk-grids replacebg_w96/pk_grids_v4_all_slim.npz \
        --out results/full_record_eval.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import pretrain_stage1_mae as s1
except ImportError:
    import pretrain_stage1 as s1
from train import build_bank                                       # noqa: E402
from model import SCALE_SPAN                                       # noqa: E402
from eval_on_stride1 import build_model                            # noqa: E402
import pk_input as pk                                              # noqa: E402

LEADS = (6, 12, 18, 24)
FAMILIES = ("AR transformer (CGM only)", "Transformer (CGM only)",
            "Transformer, PK in input", "LSTM (CGM only)", "TCN (CGM only)")


def family(arch):
    """The model family of a checkpoint, for grouping the results."""
    if arch.get("ar_base_H"):
        return "AR transformer (CGM only)"
    if arch.get("model") == "lstm":
        return "LSTM (CGM only)"
    if arch.get("model") == "tcn":
        return "TCN (CGM only)"
    return "Transformer" + (", PK in input" if arch.get("n_x", 0) else " (CGM only)")


def fully_observed_starts(bank, span):
    """Starts whose whole span [s, s+span) is observed (none interpolated)."""
    bad = np.r_[0, np.cumsum(~bank["obs"])]
    s = bank["starts"]
    return s[(bad[s + span] - bad[s]) == 0]


def artifact_flags(bank, jump_mgdl=30.0, flat_steps=12):
    """
    Per-sample flags of obvious measurement artefacts (mg/dL scale):
      jump   |y_i - y_{i-1}| >= jump_mgdl between consecutive samples of a run
             (calibration steps; physiologically implausible in 5 min)
      flat   y_i ends a run of >= flat_steps identical values (a stuck sensor:
             one hour unchanged to the reading)
      cens   y_i at the sensor limits, <= 39 ("LOW") or >= 401 ("HIGH")
    """
    g = bank["vals"].astype(np.float64) * SCALE_SPAN + s1.SENTINEL_LO
    n = len(g)
    same = np.r_[False, (bank["pid"][1:] == bank["pid"][:-1])
                 & np.isclose(np.mod(np.diff(bank["clock"]), 1440.0), 5.0)]
    d = np.r_[0.0, np.diff(g)]
    jump = same & (np.abs(d) >= jump_mgdl)
    eq = same & (np.abs(d) < 0.5)
    idx = np.arange(n)
    last_reset = np.maximum.accumulate(np.where(~eq, idx, 0))
    flat = (idx - last_reset) >= flat_steps - 1
    cens = (g <= 39.5) | (g >= 400.5)
    return {"jump": jump, "flat": flat, "cens": cens}


def any_in(flag, lo, hi):
    """For each window, does flag hold anywhere in samples [lo, hi)?"""
    c = np.r_[0, np.cumsum(flag)]
    return (c[hi] - c[lo]) > 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-npz", type=Path,
                    default=Path("replacebg_w96/replacebg_v2_eval_w96.npz"))
    ap.add_argument("--split-file", type=Path,
                    default=Path("replacebg_w96/split_v2.json"))
    ap.add_argument("--ckpts", type=Path, nargs="+", required=True)
    ap.add_argument("--ckpt-name", default="ckpt_last.pt")
    ap.add_argument("--ar-horizon", type=int, default=None,
                    help="roll short-horizon checkpoints out autoregressively to this H")
    ap.add_argument("--pk-grids", type=Path, default=None)
    ap.add_argument("--input-len", type=int, default=72)
    ap.add_argument("--out", type=Path, default=Path("results/full_record_eval.json"))
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--exclude-artifacts", action="store_true",
                    help="drop windows with a measurement artefact in the scored span "
                         "(see artifact_flags) -- a sensitivity analysis")
    ap.add_argument("--artifact-span", choices=["target", "window"], default="target",
                    help="where an artefact disqualifies a window: the 24 target "
                         "steps only, or input and target")
    ap.add_argument("--jump-mgdl", type=float, default=30.0)
    a = ap.parse_args()
    L, Hmax = a.input_len, max(LEADS)
    span = L + Hmax
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- patients ----------------------------------------------------------
    man = json.loads(a.split_file.read_text())
    assert s1.split_fingerprint(man) == "0adb56038c97"
    rep = {int(x) for x in man["V_rep"]}
    print(f"[split] V_rep: {len(rep)} patients")

    # ---- models ------------------------------------------------------------
    models = {str(d): build_model(d, device, a.ckpt_name, a.ar_horizon) for d in a.ckpts}
    need_pk = any(arch.get("n_x", 0) > 0 for _, arch in models.values())
    hours = {arch["_pk"]["pump_cov_hours"] for _, arch in models.values()
             if arch.get("n_x", 0) > 0}
    if need_pk and a.pk_grids is None:
        raise SystemExit("covariate checkpoints need --pk-grids")
    if len(hours) > 1:
        raise SystemExit(f"checkpoints disagree on pump_cov_hours: {hours}")
    grids = pk.Grids(a.pk_grids) if need_pk else None
    print(f"[ckpt] {a.ckpt_name} from {len(models)} runs "
          f"({sum(arch.get('n_x', 0) > 0 for _, arch in models.values())} with PK)")

    # ---- test windows ------------------------------------------------------
    z = np.load(a.eval_npz)
    bank, st = build_bank(z["X"], z["observed_mask"], z["start_min"].astype(np.int64),
                          z["tod"], z["pid"].astype(np.int64), rep, span,
                          grids=grids, pump_cov_hours=(hours.pop() if hours else 24.0))
    del z
    starts = fully_observed_starts(bank, span)
    if a.exclude_artifacts:
        fl = artifact_flags(bank, a.jump_mgdl)
        o = starts + (L - 1)
        # 'target': the step into the first target and every step up to the last one
        lo = o + 1 if a.artifact_span == "target" else starts
        hi = o + Hmax + 1
        hit = {k: any_in(v, lo, hi) for k, v in fl.items()}
        bad = hit["jump"] | hit["flat"] | hit["cens"]
        print(f"[artefacts] span '{a.artifact_span}' | windows with a jump >= "
              f"{a.jump_mgdl:g} mg/dL {hit['jump'].mean():.2%}, 1-h flat run "
              f"{hit['flat'].mean():.2%}, sensor limit {hit['cens'].mean():.2%} "
              f"| any {bad.mean():.2%} of {len(starts):,} -> dropped")
        starts = starts[~bad]
    pid = bank["pid"][starts]
    pats = np.unique(pid)
    print(f"[test] {len(pats)} patients, {st['runs']} runs, {len(bank['starts']):,} "
          f"stride-1 windows of {span} pts, {len(starts):,} fully observed "
          f"({len(starts) / len(bank['starts']):.1%})")
    ar = np.arange(span)
    origin = starts + (L - 1)

    # ---- persistence --------------------------------------------------------
    err = defaultdict(dict)                      # err[lead][name] -> per-sample error
    for lead in LEADS:
        err[lead]["persistence"] = (bank["vals"][origin] - bank["vals"][origin + lead]) \
            * SCALE_SPAN

    # ---- models -----------------------------------------------------------------
    for name, (m, arch) in models.items():
        H = arch["H"]
        org = m.t_end.cpu().numpy().astype(np.int64)
        if arch.get("n_x", 0) > 0:
            meta = arch["_pk"]
            mu = np.array(meta["mu"], np.float32); sd = np.array(meta["sd"], np.float32)
        preds = []
        with torch.no_grad():
            for i in range(0, len(starts), a.batch):
                s = starts[i:i + a.batch]
                xb = torch.from_numpy(bank["vals"][s[:, None] + ar[None, :L]]).to(device)
                tb = torch.from_numpy(bank["clock"][s]).to(device)
                extra = ()
                if arch.get("n_x", 0) > 0:
                    xc = pk.apply_standardiser(bank["xcov"][s[:, None] + org[None, :]], mu, sd)
                    extra = (torch.from_numpy(xc).to(device),)
                preds.append(m(xb, tb, *extra)[:, -1].float().cpu().numpy())
        pr = np.concatenate(preds)
        for lead in LEADS:
            if lead <= H:
                err[lead][name] = (pr[:, lead - 1] - bank["vals"][origin + lead]) * SCALE_SPAN
        print(f"  scored {name}", flush=True)

    # ---- summarise -----------------------------------------------------------
    order = np.argsort(pid, kind="stable")
    bounds = np.r_[0, np.flatnonzero(np.diff(pid[order])) + 1]
    cnt = np.diff(np.r_[bounds, len(order)])

    def summ(e):
        e = e[order].astype(np.float64)
        rm = np.sqrt(np.add.reduceat(e ** 2, bounds) / cnt)
        ma = np.add.reduceat(np.abs(e), bounds) / cnt
        return {"pp_rmse": float(rm.mean()), "pooled_rmse": float(np.sqrt((e ** 2).mean())),
                "pp_mae": float(ma.mean()), "n_patients": int(len(cnt)),
                "n_windows": int(len(e))}
    results = {str(L_): {k: summ(v) for k, v in d.items()} for L_, d in err.items()}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(results, indent=2) + "\n")

    # ---- table: each horizon-specific model at its own lead ------------------
    diag = {6: "h6", 12: "h12", 18: "h18", 24: "h24"}
    groups = defaultdict(lambda: defaultdict(list))
    for name in models:
        tag = re.search(r"/(h\d+)_s\d$", name)
        fam = family(models[name][1])
        if tag:
            for lead, t in diag.items():
                if t == tag.group(1):
                    groups[fam][lead].append(results[str(lead)][name])
    lines = [f"full V_rep records: {len(pats)} patients, {len(starts):,} windows"
             + (f" (artefacts excluded, span '{a.artifact_span}')" if a.exclude_artifacts else ""),
             f"{'':20s}" + "".join(f"{l * 5:>26d}" for l in LEADS),
             f"{'':20s}" + "".join(f"{'pp':>13s}{'pooled':>13s}" for _ in LEADS)]
    lines.append(f"{'persistence':20s}" + "".join(
        f"{results[str(l)]['persistence']['pp_rmse']:13.3f}"
        f"{results[str(l)]['persistence']['pooled_rmse']:13.3f}" for l in LEADS))
    for fam in FAMILIES:
        if fam not in groups:
            continue
        cells = ""
        for l in LEADS:
            r = groups[fam][l]
            pp = np.array([x["pp_rmse"] for x in r]); po = np.array([x["pooled_rmse"] for x in r])
            cells += (f"{pp.mean():8.3f}±{pp.std(ddof=1):.2f}" if len(r) > 1 else f"{pp.mean():13.3f}")
            cells += (f"{po.mean():8.3f}±{po.std(ddof=1):.2f}" if len(r) > 1 else f"{po.mean():13.3f}")
        lines.append(f"{fam:20s}" + cells)
    txt = "\n".join(lines)
    print("\n" + txt)
    a.out.with_suffix(".txt").write_text(txt + "\n")
    print(f"\nsaved {a.out} and {a.out.with_suffix('.txt')}")


if __name__ == "__main__":
    main()
