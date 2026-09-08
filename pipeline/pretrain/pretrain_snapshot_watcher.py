#!/usr/bin/env python3
"""
Generic, reusable snapshot-milestone watcher for ANY future asparagus pretrain run.

Problem this fixes (the standing convention; see memory
asparagus-pretrain-no-save-last and sc5_manifest.json
CONVENTION_for_future_pretrains): asparagus's pretrain ModelCheckpoint uses
filename="last", enable_version_counter=False -> every periodic save
OVERWRITES IN PLACE. There is no built-in way to recover an EARLIER point on
the training trajectory once a later checkpoint has landed (this is exactly
how epochs 5-90 of the original v3 (run_id=89708) trajectory were
permanently lost -- see sc5_manifest.json
pretrain_duration_hypothesis.earlier_than_v3_IMPOSSIBLE). This script polls a
running pretrain's last.ckpt and copies it out to a stable, non-overwritten
filename the moment global_step crosses each requested threshold, so future
duration-curve analyses have real intermediate data instead of a single
end-of-run point.

Not specific to any one experiment (an earlier task is the first
caller) -- any future pretrain wrapper can adopt this verbatim by adding a
background training invocation + a foreground watcher invocation (see
cluster/slurm/pretrain_lejepa_v3_earlysnap.slurm for the reference
integration).

Discovery + read pattern is intentionally identical to
cluster/v3full_curve/read_global_step.py: glob for
run_id={run_id}/checkpoints/last.ckpt under --models-dir, pick the newest by
mtime, torch.load(..., map_location="cpu", weights_only=False) to read
global_step. Same defensive discipline documented at the top of
cluster/slurm/sentinel_100pct.slurm ("the sentinel must ALWAYS either fire or
re-arm, never die silently on a transient error"): here, the watcher must
ALWAYS either capture a snapshot, log-and-continue, or cleanly time out. A
single bad read (partial write, transient I/O error, torch.load hiccup) must
never crash the polling loop, because the underlying multi-day training run
does not stop just because this side-watcher died.

CLI:
  --run-id            asparagus run_id to watch (required)
  --models-dir         default: $ASPARAGUS_MODELS or
                       /scratch/<cluster-user>/cliu238/fomo26/models
  --snapshot-steps     comma-separated ascending ints, e.g. "7029,11715,16401"
                       (required)
  --snapshot-dir       output dir for snapshot copies + idempotency markers
                       (required; created if missing)
  --poll-interval      seconds between polls (default 300)
  --max-wait-hours     self-abandon after this many hours even if not all
                       thresholds were captured (default 70.0 -- just under
                       the 71h/2-23:00:00 walltime cap so the watcher gives
                       up before SLURM would kill the job anyway)
  --stop-after-last    if set, cancel --stop-job-id once every threshold is
                       captured
  --stop-job-id        job id to cancel (required if --stop-after-last)
  --name-prefix        snapshot filename prefix (default "step") ->
                       "{prefix}{global_step}.ckpt"
  --scratch-path       filesystem to watch for a disk-full condition
                       (default "/scratch")
  --scratch-warn-threshold
                       log a WARNING once per poll when the scratch pool is at
                       or above this percent used (default 98.0). The pool was
                       at 96% on 2026-07-30 and a cluster-wide 100%-full event
                       killed job 1690554 mid-pretrain at 68h on 2026-07-03, so
                       98.0 leaves a real margin without being noisy at today's
                       water level. Purely observational: it never aborts the
                       watcher or the training run.

Exit codes:
  0  all thresholds captured (whether or not the requested cancellation
     itself succeeded -- a failed cancellation only prints a WARNING, since
     SLURM's own walltime is the fallback)
  1  --max-wait-hours elapsed before every threshold was captured (non-fatal
     to the training run itself, which keeps going under SLURM's own
     walltime)
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone


def log(msg):
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"[{ts}] {msg}", flush=True)


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--run-id", required=True)
    p.add_argument(
        "--models-dir",
        default=os.environ.get(
            "ASPARAGUS_MODELS", "/scratch/<cluster-user>/cliu238/fomo26/models"
        ),
    )
    p.add_argument(
        "--snapshot-steps",
        required=True,
        help="comma-separated ascending ints, e.g. 7029,11715,16401",
    )
    p.add_argument("--snapshot-dir", required=True)
    p.add_argument("--poll-interval", type=int, default=300)
    p.add_argument("--max-wait-hours", type=float, default=70.0)
    p.add_argument("--stop-after-last", action="store_true")
    p.add_argument("--stop-job-id", default="")
    p.add_argument("--name-prefix", default="step")
    p.add_argument("--scratch-path", default="/scratch")
    p.add_argument("--scratch-warn-threshold", type=float, default=98.0)
    args = p.parse_args()
    if args.stop_after_last and not args.stop_job_id:
        p.error("--stop-after-last requires --stop-job-id to be set")
    return args


def find_ckpt(models_dir, run_id):
    """Never raises. Returns the newest matching last.ckpt path, or None."""
    try:
        pat = os.path.join(
            models_dir, "**", f"run_id={run_id}", "checkpoints", "last.ckpt"
        )
        hits = glob.glob(pat, recursive=True)
        if not hits:
            return None
        return max(hits, key=os.path.getmtime)
    except Exception as exc:  # noqa: BLE001 - never crash the poll loop
        log(f"WARNING: find_ckpt failed: {exc}")
        return None


def read_global_step(ckpt_path):
    """Never raises. Returns int global_step, or None."""
    try:
        import torch  # heavy; only needed inside the venv on a compute node

        d = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        gs = d.get("global_step") if isinstance(d, dict) else None
        return int(gs) if gs is not None else None
    except Exception as exc:  # noqa: BLE001
        log(f"WARNING: read_global_step({ckpt_path}) failed: {exc}")
        return None


def check_scratch_usage(path, warn_threshold_pct):
    """Never raises. Observational only — logs a WARNING when the scratch pool is
    at or above warn_threshold_pct percent used, and returns the computed
    pct_used (or None if the usage could not be read at all).

    Rationale: /weka/scratch sat at 96% used on 2026-07-30, the same water level
    at which a cluster-wide 100%-full event killed job 1690554 mid-pretrain at
    68h on 2026-07-03 (OSError Errno 28). A multi-day pretrain gives no other
    early signal, and this watcher is already polling on a timer, so the check is
    free. It must NEVER abort the watcher or the training run -- same contract as
    find_ckpt() and read_global_step() above: the underlying multi-day training
    does not stop just because a side-check failed."""
    try:
        usage = shutil.disk_usage(path)
    except Exception as exc:  # noqa: BLE001 - never crash the poll loop
        log(f"WARNING: check_scratch_usage({path}) failed: {exc}")
        return None
    pct_used = 100.0 * usage.used / usage.total if usage.total else 0.0
    if pct_used >= warn_threshold_pct:
        log(
            f"WARNING: scratch pool /weka/scratch (checked via {path}) is "
            f"{pct_used:.1f}% used, at or above the {warn_threshold_pct:.1f}% "
            f"threshold. A cluster-wide 100%-full event killed job 1690554 "
            f"mid-pretrain at 68h on 2026-07-03 (OSError Errno 28, No space "
            f"left on device). Snapshots already captured are independent files "
            f"and survive; a kill costs the remaining segment, not the "
            f"trajectory. Free space now or expect the training run to die."
        )
    return pct_used


def marker_path(snapshot_dir, threshold):
    return os.path.join(snapshot_dir, f".done_{threshold}")


def is_done(snapshot_dir, threshold):
    return os.path.exists(marker_path(snapshot_dir, threshold))


def capture_snapshot(ckpt_path, snapshot_dir, name_prefix, threshold, global_step):
    """Copy ckpt_path -> {snapshot_dir}/{name_prefix}{global_step}.ckpt (named by
    the ACTUAL achieved global_step, not the target threshold -- matching the
    existing project convention seen in v3full_step36972.ckpt), then write the
    .done_{threshold} marker ONLY after the copy succeeds (so an interrupted
    copy is retried on the next poll rather than silently marked done). Never
    raises; returns True on success, False on failure."""
    dest = os.path.join(snapshot_dir, f"{name_prefix}{global_step}.ckpt")
    try:
        shutil.copy2(ckpt_path, dest)
    except Exception as exc:  # noqa: BLE001
        log(
            f"WARNING: copy failed for threshold={threshold} "
            f"({ckpt_path} -> {dest}): {exc}"
        )
        return False
    try:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with open(marker_path(snapshot_dir, threshold), "w") as f:
            f.write(f"target_threshold={threshold}\n")
            f.write(f"actual_global_step={global_step}\n")
            f.write(f"source={ckpt_path}\n")
            f.write(f"dest={dest}\n")
            f.write(f"captured_utc={ts}\n")
    except Exception as exc:  # noqa: BLE001
        log(f"WARNING: marker write failed for threshold={threshold}: {exc}")
        return False
    log(f"CAPTURED threshold={threshold} actual_global_step={global_step} -> {dest}")
    return True


def main():
    args = parse_args()
    try:
        thresholds = sorted(
            int(x) for x in args.snapshot_steps.split(",") if x.strip()
        )
    except ValueError as exc:
        print(
            f"ERROR: could not parse --snapshot-steps '{args.snapshot_steps}': {exc}",
            file=sys.stderr,
        )
        sys.exit(2)
    if not thresholds:
        print("ERROR: --snapshot-steps parsed to an empty list.", file=sys.stderr)
        sys.exit(2)

    os.makedirs(args.snapshot_dir, exist_ok=True)

    log(f"Watching run_id={args.run_id} under models_dir={args.models_dir}")
    log(f"Thresholds (ascending): {thresholds}")
    log(
        f"poll_interval={args.poll_interval}s max_wait_hours={args.max_wait_hours} "
        f"stop_after_last={args.stop_after_last} "
        f"stop_job_id={args.stop_job_id or '(none)'}"
    )

    start = time.monotonic()
    deadline = start + args.max_wait_hours * 3600.0

    while True:
        # Refresh which thresholds are still pending (idempotency markers on disk).
        pending = [t for t in thresholds if not is_done(args.snapshot_dir, t)]
        if not pending:
            log("All thresholds captured.")
            break

        # Observational disk guard, BEFORE the checkpoint read so the warning is
        # visible even on polls where no new checkpoint has landed. Never affects
        # control flow.
        check_scratch_usage(args.scratch_path, args.scratch_warn_threshold)

        if time.monotonic() >= deadline:
            log(
                f"WARNING: max-wait-hours ({args.max_wait_hours}) elapsed with "
                f"thresholds still missing: {pending}. Training continues "
                f"independently under SLURM's own walltime; this watcher is "
                f"giving up."
            )
            sys.exit(1)

        ckpt = find_ckpt(args.models_dir, args.run_id)
        if ckpt is None:
            log(
                f"No checkpoint found yet for run_id={args.run_id}; will retry "
                f"in {args.poll_interval}s."
            )
        else:
            gs = read_global_step(ckpt)
            if gs is None:
                log(
                    f"Could not read global_step from {ckpt}; will retry in "
                    f"{args.poll_interval}s."
                )
            else:
                log(f"current_global_step={gs} ckpt={ckpt}")
                for t in pending:
                    if gs >= t:
                        capture_snapshot(
                            ckpt, args.snapshot_dir, args.name_prefix, t, gs
                        )
                    else:
                        # thresholds are ascending; once one isn't met, none
                        # further are either.
                        break

        time.sleep(max(1, args.poll_interval))

    if args.stop_after_last:
        log(f"Attempting to stop training job {args.stop_job_id}.")
        try:
            result = subprocess.run(
                ["scancel", args.stop_job_id], capture_output=True, text=True
            )
            if result.returncode != 0:
                log(
                    f"WARNING: cancelling job {args.stop_job_id} returned nonzero "
                    f"({result.returncode}): stdout={result.stdout!r} "
                    f"stderr={result.stderr!r}. A manual cancellation of job "
                    f"{args.stop_job_id} from the login node is needed; SLURM's "
                    f"own walltime is the fallback."
                )
            else:
                log(f"Job {args.stop_job_id} cancelled successfully.")
        except FileNotFoundError:
            log(
                "WARNING: the job-cancellation binary was not found on PATH. "
                f"A manual cancellation of job {args.stop_job_id} from the "
                f"login node is needed; SLURM's own walltime is the fallback."
            )
        except Exception as exc:  # noqa: BLE001
            log(
                f"WARNING: job-cancellation invocation raised {exc!r}. A manual "
                f"cancellation of job {args.stop_job_id} from the login node is "
                f"needed; SLURM's own walltime is the fallback."
            )

    sys.exit(0)


if __name__ == "__main__":
    main()
