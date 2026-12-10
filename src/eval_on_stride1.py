#!/usr/bin/env python3
"""
Score forecaster checkpoints on a fixed set of test windows.

Where the windows come from
---------------------------
A window list (--dump-dir / --dump-name) holds, per test patient, every
stride-1 test window: the target (_y), y_t (_last) and the absolute minute of
the last input sample (_tfeat). The matching inputs are pulled out of the
stride-1 file (--stride1) by (pid, start_min), with start_min = tfeat -
(L-1)*5, so every model is scored on exactly the same windows. Every match is
checked: the target and y_t read from the stride-1 file must equal the list's
to float precision, otherwise the script stops.

Aggregation
-----------
Per-patient RMSE / MAE averaged over patients ("pp"), and pooled over all
windows; both are printed.

Usage
-----
    python eval_on_stride1.py \
        --stride1 replacebg_w96/stride1_v2.npz \
        --ckpts runs/direct/h12_s0 \
                runs/direct/h12_s1 runs/direct/h12_s2 \
        --out results/stride1_eval.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_stride1_test import load_stride1_test            # noqa: E402
from model import DecoderForecaster, SCALE_SPAN                 # noqa: E402
import pk_input as pk                                           # noqa: E402

SAMPLE_MIN = 5


def load_dump(path: Path, L: int):
    z = np.load(path)
    out = {}
    for p in z["pids"]:
        p = int(p)
        base = z[f"{p}_base"] if f"{p}_base" in z.files else np.zeros_like(z[f"{p}_y"])
        out[p] = {"base": base, "y": z[f"{p}_y"], "last": z[f"{p}_last"],
                  "start": z[f"{p}_tfeat"].astype(np.int64) - (L - 1) * SAMPLE_MIN}
    return out


def build_model(ckdir: Path, device, ckpt_name="ckpt_best.pt", ar_horizon=None):
    ck = torch.load(ckdir / ckpt_name, map_location=device, weights_only=False)
    a = dict(ck["arch"])
    a["_pk"] = ck.get("pk")
    is_pk = a.get("n_x", 0) > 0
    if a.get("model") == "tcn":
        from tcn_backbone import TCNForecaster
        sc = a.get("tcn_scale") or (1.0, 1.0)
        m = TCNForecaster(L=a["L"], H=a["H"], patch_len=a["patch_len"],
                          channels=a["tcn_channels"], levels=a["tcn_levels"],
                          kernel=a["tcn_kernel"], dropout=0.0, R_in=a["R_in"],
                          d1_scale=sc[0], d2_scale=sc[1]).to(device)
    elif a.get("model") == "lstm":
        from lstm_baseline import LSTMForecaster
        m = LSTMForecaster(L=a["L"], H=a["H"], patch_len=a["patch_len"],
                           hidden=a["lstm_hidden"], n_layers=a["lstm_layers"],
                           dropout=0.0, R_in=a["R_in"]).to(device)
    else:
        Model = pk.DecoderForecasterPK if is_pk else DecoderForecaster
        kw = {"mode": "input"} if is_pk else {}
        m = Model(**kw, L=a["L"], H=a["H"], patch_len=a["patch_len"], d=a["d"],
                  n_layers=a["n_layers"], n_heads=a["n_heads"], dropout=0.0,
                  R_in=a["R_in"], causal=(a["attn"] == "causal")).to(device)
    m.load_state_dict(ck["model"])
    m.eval()
    if ar_horizon and ar_horizon > a["H"]:
        from ar_rollout import ARRollout
        m = ARRollout(m, ar_horizon).to(device).eval()
        a = dict(a, ar_base_H=a["H"], H=ar_horizon)
    return m, a


@torch.no_grad()
def predict(model, x, tod, device, xcov=None, bs=8192):
    out = []
    for i in range(0, len(x), bs):
        xb = torch.from_numpy(x[i:i + bs]).to(device)
        tb = torch.from_numpy(tod[i:i + bs]).to(device)
        extra = () if xcov is None else (torch.from_numpy(xcov[i:i + bs]).to(device),)
        out.append(model(xb, tb, *extra)[:, -1].float().cpu().numpy())
    return np.concatenate(out)


def summarise(per_patient_err: dict) -> dict:
    """per_patient_err: pid -> error vector in mg/dL."""
    rmse = [np.sqrt((e ** 2).mean()) for e in per_patient_err.values()]
    mae = [np.abs(e).mean() for e in per_patient_err.values()]
    allv = np.concatenate(list(per_patient_err.values()))
    return {"pp_rmse": float(np.mean(rmse)), "pp_mae": float(np.mean(mae)),
            "pooled_rmse": float(np.sqrt((allv ** 2).mean())),
            "pooled_mae": float(np.abs(allv).mean()),
            "n_patients": len(rmse), "n_windows": int(len(allv))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride1", type=Path, default=Path("replacebg_w96/stride1_v2.npz"))
    ap.add_argument("--dump-dir", type=Path, default=Path("runs"),
                    help="holds dump_h{lead}/<dump-name>")
    ap.add_argument("--dump-name", default="test_windows.npz")
    ap.add_argument("--leads", type=int, nargs="+", default=[6, 12])
    ap.add_argument("--ckpts", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=Path("results/stride1_eval.json"))
    ap.add_argument("--pk-grids", type=Path, default=None,
                    help="slim pk_grids npz; required for checkpoints trained with "
                         "covariates")
    ap.add_argument("--ar-horizon", type=int, default=None,
                    help="roll short-horizon checkpoints out autoregressively to this H")
    ap.add_argument("--ckpt-name", default="ckpt_best.pt",
                    help="ckpt_best.pt (early-stopped) or ckpt_last.pt (fixed budget)")
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {str(d): build_model(d, device, a.ckpt_name, a.ar_horizon) for d in a.ckpts}
    print(f"[ckpt] {a.ckpt_name} from {len(models)} runs")
    grids = None
    if any(arch.get("n_x", 0) > 0 for _, arch in models.values()):
        if a.pk_grids is None:
            raise SystemExit("covariate checkpoints need --pk-grids")
        grids = pk.Grids(a.pk_grids)
        for name, (_, arch) in models.items():
            if arch.get("n_x", 0) > 0 and arch["_pk"]["grids"] != a.pk_grids.name:
                print(f"[warn] {name} was trained on {arch['_pk']['grids']}, "
                      f"scoring with {a.pk_grids.name}")
    L = {arch["L"] for _, arch in models.values()}
    assert len(L) == 1, "all checkpoints must share the input length"
    L = L.pop()
    Hmax = max(arch["H"] for _, arch in models.values())

    s1 = load_stride1_test(a.stride1, input_len=L, horizon=24)
    s1 = {k: (v.numpy() if hasattr(v, "numpy") else np.asarray(v)) for k, v in s1.items()}
    key_all = s1["pid"].astype(np.int64) * 10**9 + s1["start_min"].astype(np.int64)
    pos = {int(k): i for i, k in enumerate(key_all)}
    print(f"[stride1] {len(key_all):,} windows, {len(np.unique(s1['pid']))} patients")

    results = {}
    for lead in a.leads:
        dp = a.dump_dir / f"dump_h{lead}" / a.dump_name
        if not dp.exists():
            print(f"[skip] lead {lead}: {dp} not found")
            continue
        if lead > Hmax:
            print(f"[skip] lead {lead}: beyond the checkpoints' horizon {Hmax}")
            continue
        dump = load_dump(dp, L)
        j = lead - 1

        # ---- assemble the exact windows, patient by patient --------------
        idx = {}
        for p, d in dump.items():
            keys = p * 10**9 + d["start"]
            miss = [k for k in keys if int(k) not in pos]
            if miss:
                raise SystemExit(f"lead {lead}, patient {p}: {len(miss)} dump windows "
                                 f"not in {a.stride1}")
            ii = np.array([pos[int(k)] for k in keys])
            if not (np.allclose(s1["y"][ii, :d["y"].shape[1]], d["y"], atol=1e-6)
                    and np.allclose(s1["last"][ii], d["last"], atol=1e-6)):
                raise SystemExit(f"lead {lead}, patient {p}: target or y_t differs "
                                 f"between the dump and {a.stride1}")
            idx[p] = ii

        err = {"persistence": {}, "frozen_backbone": {}}
        for p, d in dump.items():
            yv = d["y"][:, j]
            err["persistence"][p] = (d["last"] - yv) * SCALE_SPAN
            err["frozen_backbone"][p] = (d["base"][:, j] + d["last"] - yv) * SCALE_SPAN

        allidx = np.concatenate(list(idx.values()))
        x = s1["x"][allidx, :, 0].astype(np.float32)
        tod = s1["tod"][allidx].astype(np.float32)
        for name, (m, arch) in models.items():
            if lead > arch["H"]:
                continue
            xcov = None
            if arch.get("n_x", 0) > 0:
                meta = arch["_pk"]
                org = m.t_end.cpu().numpy().astype(np.int64)
                mins = s1["start_min"][allidx].astype(np.int64)[:, None] + org[None, :] * 5
                pids = s1["pid"][allidx]
                raw = np.zeros((len(allidx), len(org), pk.N_X), np.float32)
                for p in np.unique(pids):
                    k = pids == p
                    raw[k] = pk.covariates_at(grids, p, mins[k], meta["pump_cov_hours"])
                xcov = pk.apply_standardiser(raw, np.array(meta["mu"], np.float32),
                                             np.array(meta["sd"], np.float32))
                if lead == a.leads[0]:
                    print(f"[pk] {name}: test windows, {pk.coverage_report(raw[:, -1])} "
                          f"at the last-token origin")
            pr = predict(m, x, tod, device, xcov)[:, j]
            off, e = 0, {}
            for p, ii in idx.items():
                n = len(ii)
                e[p] = (pr[off:off + n] - s1["y"][ii, j]) * SCALE_SPAN
                off += n
            err[name] = e

        results[lead] = {k: summarise(v) for k, v in err.items()}
        r = results[lead]
        print(f"\n=== {lead * SAMPLE_MIN} min | {r['persistence']['n_patients']} patients, "
              f"{r['persistence']['n_windows']:,} windows")
        print(f"  {'':52s} {'pp RMSE':>8s} {'pooled':>8s} {'pp MAE':>8s}")
        for k, v in r.items():
            tag = k if len(k) <= 52 else "..." + k[-49:]
            print(f"  {tag:52s} {v['pp_rmse']:8.3f} {v['pooled_rmse']:8.3f} {v['pp_mae']:8.3f}")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nsaved {a.out}")


if __name__ == "__main__":
    main()
