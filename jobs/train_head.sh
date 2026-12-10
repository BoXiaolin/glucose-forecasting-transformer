#!/bin/bash
#SBATCH --job-name=dec_tf
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --signal=B:USR1@180
#SBATCH --chdir=/path/to/cgm-decoder-transformer   # set to your clone
#SBATCH --output=logs/%x_%j.out
# One decoder-only Transformer run with a chosen head, then its evaluation.
#   HEAD=direct          sbatch jobs/train_head.sh   # linear read-out, H = 12 outputs per token
#   HEAD=ar              sbatch jobs/train_head.sh   # next-patch (H = patch length = 4), rolled out to 24
#   HEAD=quantile Q=0.9  sbatch jobs/train_head.sh   # pinball loss at quantile Q
# Optional: PK=1 adds insulin / carbohydrate on board to the token embeddings.
set -euo pipefail
set +u; source ~/.bashrc; conda activate ${CONDA_ENV:-glucose}; set -u
HEAD=${HEAD:-direct}; H=${H:-12}; SEED=${SEED:-0}; PK=${PK:-0}; Q=${Q:-}
ARGS=""
case $HEAD in
  direct)   ;;
  ar)       H=4 ;;
  quantile) ARGS="--loss pinball --quantile ${Q:?set Q in (0,1)}" ;;
  *) echo "HEAD: direct | ar | quantile"; exit 1 ;;
esac
(( PK == 1 )) && ARGS="$ARGS --pk-grids data/pk_grids.npz --pk-mode input --pump-cov-hours 24"
OUT=runs/${HEAD}${Q:+_q${Q}}_h${H}_s${SEED}; mkdir -p $OUT logs
python -u src/train.py \
  --train-npz data/train_w96.npz --sel-npz data/dense_s6.npz --split-file data/split.json \
  --out-dir $OUT --horizon $H --select-leads $H --origin-hmax 24 \
  --epoch-frac 0.25 --mask-interp-targets 1 $ARGS --loss-weight none \
  --attn causal --patch-len 4 --d-model 64 --n-layers 3 --n-heads 4 --dropout 0.1 \
  --R-in 2 --min-context-tokens 3 \
  --epochs 30 --batch-size 1024 --lr 1e-3 --weight-decay 0.05 --warmup-epochs 2 \
  --patience 1000 --save-last 1 --seed $SEED --amp auto
EV=""; [[ $HEAD == ar ]] && EV="--ar-horizon 24"
PKE=""; (( PK == 1 )) && PKE="--pk-grids data/pk_grids.npz"
python -u src/eval_on_stride1.py --stride1 data/stride1.npz --dump-dir data/test_windows \
  --ckpts $OUT $EV $PKE --leads 6 12 --out $OUT/eval_stride1.json
