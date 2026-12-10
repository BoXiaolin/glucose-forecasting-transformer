# Decoder-only Transformer for multi-horizon CGM forecasting

A GPT-style, causally masked Transformer over 20-minute patches of continuous
glucose monitoring (CGM) data, trained on every admissible forecast origin
(every token is supervised on its own next H values), with three read-outs:

| Head | Training | Forecast |
|---|---|---|
| Direct (linear) | `train.py --horizon 12` | `yhat_{t+tau} = y_t + (D h_t)_tau`, one output per lead |
| Autoregressive | `train.py --horizon 4` | next-patch prediction at every token, rolled out to longer horizons at evaluation (`eval_on_stride1.py --ar-horizon 24`) |
| Quantile | `train.py --loss pinball --quantile q` | conditional quantile q |

LSTM and TCN baselines share the training loop (`--arch lstm`, `--arch tcn`).
Insulin and carbohydrate on board from a two-compartment pharmacokinetic model
can be added to the token embeddings (`--pk-grids ... --pk-mode input`,
`src/pk_input.py`).

**No data are included** (REPLACE-BG, Jaeb Center for Health Research, under
its data-use terms). Prepare the windowed files under `data/` (ignored by git).

## Files

| File | |
|---|---|
| `src/model.py` | the Transformer, read-out, targets, evaluation helpers |
| `src/train.py` | pooled training on every origin, checkpoint selection on held-out patients |
| `src/pk_input.py` | PK covariate grids, standardisation, early fusion |
| `src/build_stride1_test.py` | stride-1 test windows |
| `src/eval_on_stride1.py`, `src/eval_full_record.py` | evaluation (per-patient and pooled RMSE / MAE) |
| `src/tcn_backbone.py` | TCN baseline |
| `jobs/train_head.sh` | train and evaluate one head (`HEAD=direct|ar|quantile`) |

Shared data, scaling, split and checkpoint utilities come from the pretraining
project (`pretrain_stage1_mae.py`, `adapt_kronecker.py`); the LSTM baseline and
the AR roll-out from `lstm_baseline.py`, `ar_rollout.py`. Copy them into `src/`.
