#!/usr/bin/env bash
# lock_checkpoint.sh — Record the winning checkpoint's sha256 for the 7/8 gate.
#
# USAGE:
#   WINNER_RUN_ID=517521 bash cluster/lock_checkpoint.sh
#
#   For R0 run_id=517521 (which may lack last.ckpt — predates save_last=True fix):
#   WINNER_RUN_ID=517521 CKPT_PATH=/path/to/epoch=89.ckpt bash cluster/lock_checkpoint.sh
#
# REQUIRED ENV VAR:
#   WINNER_RUN_ID   pretrain run_id of the winning checkpoint (always required)
#
# OPTIONAL ENV VAR:
#   CKPT_PATH       explicit absolute path to the .ckpt file to lock
#                   (bypasses detect_id + last.ckpt resolution — required for R0
#                    run_id=517521 epoch checkpoint since save_last=True was added
#                    after R0 ran; see MEMORY.md "asparagus pretrain no save_last")
#
# OUTPUT FILE: cluster/locked_checkpoint.txt
#   run_id=<WINNER_RUN_ID>
#   path=<resolved absolute checkpoint path>
#   sha256=<hex digest>
#   locked=<ISO-8601 UTC timestamp>
#   ckpt_filename=<basename of locked file, e.g. epoch=89.ckpt or last.ckpt>
#
# SECURITY (T-02-03-01):
#   - lock_checkpoint.sh is the ONLY write path to locked_checkpoint.txt
#   - Re-run idempotence: if existing hash == recomputed hash → exit 0 (already locked)
#                         if existing hash != recomputed hash → exit 1 (tampering guard)
#   - Phase-4 build-assert re-checks sha256 on every container build
#   - CKPT_PATH (T-02-03-05): set by the trusted user on the login node;
#     script validates the path exists as a file before proceeding

set -euo pipefail

# ─── Required: WINNER_RUN_ID ──────────────────────────────────────────────────
if [ -z "${WINNER_RUN_ID:-}" ]; then
    echo "ERROR: WINNER_RUN_ID is not set."
    echo "Usage: WINNER_RUN_ID=<run_id> [CKPT_PATH=/abs/path/to.ckpt] bash cluster/lock_checkpoint.sh"
    exit 1
fi

# ─── Defaults ─────────────────────────────────────────────────────────────────
FOMO_ROOT="${FOMO_ROOT:-/scratch/<cluster-user>/cliu238/fomo26}"
LOCK_FILE="${FOMO_ROOT}/cluster/locked_checkpoint.txt"

# Source .env for ASPARAGUS_MODELS (and WANDB_API_KEY — never echoed)
if [ -f "${FOMO_ROOT}/.env" ]; then
    set -a
    # shellcheck source=/dev/null
    source "${FOMO_ROOT}/.env"
    set +a
fi

ASPARAGUS_MODELS="${ASPARAGUS_MODELS:-${FOMO_ROOT}/models}"

echo "================================================="
echo " FOMO26 Checkpoint Lock — 7/8 gate"
echo "================================================="
echo " WINNER_RUN_ID : ${WINNER_RUN_ID}"
echo " ASPARAGUS_MODELS: ${ASPARAGUS_MODELS}"
echo ""

# ─── Checkpoint resolution ────────────────────────────────────────────────────
if [ -n "${CKPT_PATH:-}" ]; then
    # ── Explicit path provided (required for R0 run_id=517521 epoch checkpoint) ──
    echo "Using explicit CKPT_PATH (bypasses detect_id; required for R0 run_id=517521 epoch checkpoint)"
    echo "  CKPT_PATH: ${CKPT_PATH}"

    if [ ! -f "${CKPT_PATH}" ]; then
        echo "ERROR: CKPT_PATH does not exist or is not a file: ${CKPT_PATH}"
        echo "Check the path. For R0: find \$ASPARAGUS_MODELS -name '*.ckpt' -path '*run_id=${WINNER_RUN_ID}*'"
        exit 1
    fi
    RESOLVED_CKPT="${CKPT_PATH}"
else
    # ── Auto-resolve via detect_id + last.ckpt ────────────────────────────────
    echo "Auto-resolving via detect_id + last.ckpt (WINNER_RUN_ID=${WINNER_RUN_ID})"
    echo "(Set CKPT_PATH to bypass if last.ckpt is absent — e.g. R0 run_id=517521)"

    RESOLVED_CKPT=$(find "${ASPARAGUS_MODELS}" -type f -name "last.ckpt" -path "*run_id=${WINNER_RUN_ID}*" 2>/dev/null | head -1 || true)

    if [ -z "${RESOLVED_CKPT}" ]; then
        echo ""
        echo "ERROR: no last.ckpt found for run_id=${WINNER_RUN_ID} under ${ASPARAGUS_MODELS}"
        echo ""
        echo "Resolution options:"
        echo "  1. If this is R0 (run_id=517521 which predates save_last=True):"
        echo "     WINNER_RUN_ID=${WINNER_RUN_ID} CKPT_PATH=<epoch=NN.ckpt path> bash cluster/lock_checkpoint.sh"
        echo "     Find the epoch checkpoint:"
        echo "     find ${ASPARAGUS_MODELS} -name '*.ckpt' -path '*run_id=${WINNER_RUN_ID}*'"
        echo ""
        echo "  2. If this is a Phase-2 run (save_last=True applied):"
        echo "     Verify the run completed and ModelCheckpoint saved last.ckpt:"
        echo "     find ${ASPARAGUS_MODELS} -name '*.ckpt' -path '*run_id=${WINNER_RUN_ID}*'"
        exit 1
    fi
fi

# Resolve to absolute path (in case a relative path was passed)
RESOLVED_CKPT="$(cd "$(dirname "${RESOLVED_CKPT}")" && pwd)/$(basename "${RESOLVED_CKPT}")"
CKPT_FILENAME="$(basename "${RESOLVED_CKPT}")"

echo ""
echo "Resolved checkpoint: ${RESOLVED_CKPT}"
echo "Filename: ${CKPT_FILENAME}"
echo ""

# ─── Compute sha256 ───────────────────────────────────────────────────────────
echo "Computing sha256..."
if command -v sha256sum &>/dev/null; then
    HASH=$(sha256sum "${RESOLVED_CKPT}" | awk '{print $1}')
elif command -v shasum &>/dev/null; then
    HASH=$(shasum -a 256 "${RESOLVED_CKPT}" | awk '{print $1}')
else
    echo "ERROR: neither sha256sum nor shasum found — install coreutils"
    exit 1
fi

echo "sha256=${HASH}"
echo ""

# ─── Idempotence check ────────────────────────────────────────────────────────
if [ -f "${LOCK_FILE}" ]; then
    EXISTING_HASH=$(grep '^sha256=' "${LOCK_FILE}" | cut -d= -f2)
    if [ "${EXISTING_HASH}" = "${HASH}" ]; then
        echo "Already locked: ${HASH}"
        echo "Lock file: ${LOCK_FILE}"
        echo "(Checkpoint unchanged — no update needed)"
        exit 0
    else
        echo "ERROR: locked_checkpoint.txt already exists with a DIFFERENT hash."
        echo "  Existing hash: ${EXISTING_HASH}"
        echo "  New hash:      ${HASH}"
        echo ""
        echo "This is a tampering guard (T-02-03-01)."
        echo "If you intend to re-lock a different checkpoint (e.g. upgrading from R0 epoch"
        echo "ckpt to a Phase-2 last.ckpt), manually delete ${LOCK_FILE} first,"
        echo "then re-run this script."
        exit 1
    fi
fi

# ─── Write locked_checkpoint.txt ─────────────────────────────────────────────
LOCK_TIMESTAMP=$(date -u +"%Y-%m-%dT%H:%M:%SZ")

mkdir -p "$(dirname "${LOCK_FILE}")"
cat > "${LOCK_FILE}" << EOF
run_id=${WINNER_RUN_ID}
path=${RESOLVED_CKPT}
sha256=${HASH}
locked=${LOCK_TIMESTAMP}
ckpt_filename=${CKPT_FILENAME}
EOF

echo "Checkpoint locked successfully."
echo ""
echo "Lock file: ${LOCK_FILE}"
echo "Contents:"
cat "${LOCK_FILE}"
echo ""
echo "================================================="
echo " NEXT STEPS"
echo "================================================="
echo " 1. Commit the lock file to git:"
echo "    git add ${LOCK_FILE}"
echo "    git commit -m 'chore(02-06): lock checkpoint run_id=${WINNER_RUN_ID} sha256=${HASH:0:12}...'"
echo ""
echo " 2. Phase-4 build-assert will re-check sha256= on every container build."
echo "    grep 'sha256=' cluster/locked_checkpoint.txt"
echo ""
echo " 3. All 7 Apptainer containers must embed model.ckpt with this exact hash (DQ rule R4)."
