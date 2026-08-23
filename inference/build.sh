#!/usr/bin/env bash
# Build one FOMO26 task container.
#
# Two stages: a shared base image (torch + the framework, Apptainer.def), then a thin
# per-task image that copies in the task wrapper and its weights. The base is built once and
# reused, which is what keeps the six task images consistent with each other.
#
# Build on an x86_64 machine. Cross-building for amd64 from arm64 (e.g. Apple silicon) fails.
#
# Usage:
#   ./build.sh base                                   # once
#   ./build.sh task3 /path/to/task3_finetuned.ckpt    # single-checkpoint tasks (2, 3)
#   ./build.sh task1 /path/to/seed0.ckpt ... seed5.ckpt
#   ./build.sh task4 /path/to/fold_a.ckpt fold_b.ckpt fold_c.ckpt
#   ./build.sh task5 /path/to/pretrained.ckpt         # frozen encoder + t5_probe_head.json
#   ./build.sh task67 /path/to/pretrained.ckpt        # frozen encoder + t67_centring_mean.json
#
# ASPARAGUS_DIR must point at the framework source: it is staged into the build context and
# pip-installed inside the image.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_SIF="${BASE_SIF:-${HERE}/fomo26_base.sif}"
ASPARAGUS_DIR="${ASPARAGUS_DIR:-}"
WHAT="${1:?usage: build.sh {base|task1|task2|task3|task4|task5|task67} [checkpoints...]}"
shift || true

if [ "${WHAT}" = "base" ]; then
    [ -n "${ASPARAGUS_DIR}" ] || { echo "ERROR: set ASPARAGUS_DIR to the framework source" >&2; exit 1; }
    BUILD_CTX="$(mktemp -d)"
    trap 'rm -rf "${BUILD_CTX}"' EXIT
    cp "${HERE}/Apptainer.def" "${BUILD_CTX}/"
    cp -r "${ASPARAGUS_DIR}" "${BUILD_CTX}/asparagus"   # the %files stanza expects ./asparagus
    ( cd "${BUILD_CTX}" && apptainer build --fakeroot --arch amd64 "${BASE_SIF}" Apptainer.def )
    echo "built ${BASE_SIF}"
    exit 0
fi

[ -f "${BASE_SIF}" ] || { echo "ERROR: ${BASE_SIF} not found — run './build.sh base' first" >&2; exit 1; }
[ "$#" -ge 1 ] || { echo "ERROR: give at least one checkpoint" >&2; exit 1; }

case "${WHAT}" in
  task1)  WRAPPER=task1_infarct_predict.py;        NCKPT=6 ;;
  task2)  WRAPPER=task2_meningioma_predict.py;     NCKPT=1 ;;
  task3)  WRAPPER=task3_brainage_predict.py;       NCKPT=1 ;;
  task4)  WRAPPER=task4_trigeminal_predict.py;     NCKPT=3 ;;
  task5)  WRAPPER=task5_polymicrogyria_predict.py; NCKPT=1 ;;
  task67) WRAPPER=task67_embedding_predict.py;     NCKPT=1 ;;
  *) echo "ERROR: unknown target '${WHAT}'" >&2; exit 1 ;;
esac

if [ "$#" -ne "${NCKPT}" ]; then
    echo "ERROR: ${WHAT} expects ${NCKPT} checkpoint(s), got $#" >&2
    exit 1
fi

BUILD_CTX="$(mktemp -d)"
trap 'rm -rf "${BUILD_CTX}"' EXIT
cp "${HERE}/${WRAPPER}"      "${BUILD_CTX}/predict.py"
cp "${HERE}/predict_base.py" "${BUILD_CTX}/predict_base.py"

FILES_STANZA="    predict.py /app/predict.py
    predict_base.py /app/predict_base.py"

# Task 1 ensembles 6 finetuning seeds; task 4 ensembles 3 cross-validation folds. The
# wrappers expect these exact filenames.
if [ "${WHAT}" = "task1" ]; then
    i=0; for c in "$@"; do cp "$c" "${BUILD_CTX}/model_seed${i}.ckpt"
        FILES_STANZA="${FILES_STANZA}
    model_seed${i}.ckpt /app/model_seed${i}.ckpt"; i=$((i+1)); done
elif [ "${WHAT}" = "task4" ]; then
    i=0; for c in "$@"; do cp "$c" "${BUILD_CTX}/model_fold${i}.ckpt"
        FILES_STANZA="${FILES_STANZA}
    model_fold${i}.ckpt /app/model_fold${i}.ckpt"; i=$((i+1)); done
else
    cp "$1" "${BUILD_CTX}/model.ckpt"
    FILES_STANZA="${FILES_STANZA}
    model.ckpt /app/model.ckpt"
fi

# Tasks 5 and 6/7 train no network weights: what they ship besides the frozen encoder is a
# small JSON — the fitted logistic probe, and the embedding centring vector.
if [ "${WHAT}" = "task5" ]; then
    cp "${HERE}/t5_probe_head.json" "${BUILD_CTX}/"
    cp "${HERE}/t5_probe_feed.py"   "${BUILD_CTX}/"
    FILES_STANZA="${FILES_STANZA}
    t5_probe_head.json /app/t5_probe_head.json
    t5_probe_feed.py /app/t5_probe_feed.py"
elif [ "${WHAT}" = "task67" ]; then
    cp "${HERE}/t67_centring_mean.json" "${BUILD_CTX}/"
    FILES_STANZA="${FILES_STANZA}
    t67_centring_mean.json /app/t67_centring_mean.json"
fi

cat > "${BUILD_CTX}/task.def" <<DEF
Bootstrap: localimage
From: ${BASE_SIF}

%files
${FILES_STANZA}

%runscript
    exec python /app/predict.py "\$@"
DEF

( cd "${BUILD_CTX}" && apptainer build --fakeroot --arch amd64 "${HERE}/${WHAT}.sif" task.def )
echo "built ${HERE}/${WHAT}.sif"
