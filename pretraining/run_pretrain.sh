#!/bin/bash
# Launch LeJEPA pretraining on FOMO300K.
#
# This is the configuration behind our shipped Methods-track encoder. It is written for a
# single node with 4 GPUs; adjust NUM_DEVICES / NUM_WORKERS / accumulation to keep the global
# batch at 128 volumes if you have a different machine.
#
#   global batch = batch_size x accumulate_grad_batches x num_devices
#                = 4         x 8                       x 4            = 128
#
# Each of those 128 volumes is seen as 4 augmented views, so one optimizer step costs 512
# encoder forwards. On 4x H100 (96 GB) this fits in roughly 90 GB per device at 160^3.
#
# Usage:
#   ./run_pretrain.sh                              # the shipped v3 recipe
#   CONFIG=projects/lejepa/pretrain/lejepa_resenc_b ./run_pretrain.sh    # plain baseline
#
# Under a scheduler, wrap it — for example with SLURM:
#   #SBATCH --gres=gpu:4 --cpus-per-task=120 --time=3-00:00:00
#
# Prerequisites: see pretraining/README.md (install asparagus, drop in the LeJEPA module,
# set the ASPARAGUS_* environment variables, materialize FOMO300K).
set -euo pipefail

CONFIG="${CONFIG:-projects/lejepa/pretrain/lejepa_resenc_b_v3}"
TASK="${TASK:-PT902_FOMO300K_HF}"
NUM_DEVICES="${NUM_DEVICES:-4}"
NUM_WORKERS="${NUM_WORKERS:-120}"        # keep <= allocated CPUs; the framework default (40)
                                         # will OOM a host with fewer cores than that
BATCH_SIZE="${BATCH_SIZE:-4}"
ACCUM="${ACCUM:-8}"

# Compute nodes on our cluster have no outbound network, so run logging offline and sync
# afterwards from a login node. Drop these two lines if your nodes are online.
export WANDB_MODE="${WANDB_MODE:-offline}"
export TORCHINDUCTOR_FORCE_DISABLE_CACHES=1

echo "config=${CONFIG} task=${TASK} devices=${NUM_DEVICES} batch=${BATCH_SIZE} accum=${ACCUM}"
echo "global batch = $(( BATCH_SIZE * ACCUM * NUM_DEVICES )) volumes/step"

HYDRA_FULL_ERROR=1 asp_pretrain \
    --config-name "${CONFIG}" \
    task="${TASK}" \
    hardware.num_devices="${NUM_DEVICES}" \
    hardware.num_workers="${NUM_WORKERS}" \
    training.batch_size="${BATCH_SIZE}" \
    training.accumulate_grad_batches="${ACCUM}" \
    "$@"

# Note on checkpointing: the framework's pretraining checkpoint callback writes to a fixed
# filename and OVERWRITES it in place, so a run keeps only its latest checkpoint. If you want
# a duration curve (downstream quality as a function of pretraining length) you must snapshot
# the checkpoint out of the run directory periodically while the job is running.
