#!/usr/bin/env python3
"""
FOMO26 TEST-STAGE submission driver -- SIX uploads (not seven) to the six Methods-track
"Stage TEST - FINAL SUBMISSION ONLY" queues. This is the stage that counts.

⚠️ EVERY TEST QUEUE IS TOTAL=1 (verified live on all twelve TEST rounds on 2026-08-12 and again
2026-08-15T15:19:55Z; organizers verbatim, docs/organizer_email_final_submission_20260812.md:
"you can only submit one container to each queue"). THERE IS NO ATTEMPT 2. INVALID-refund
semantics at the TEST stage are UNKNOWN, so every upload is treated as UNRECOVERABLE: a wrong
queue, a wrong artifact or a wrong team is a permanently forfeited task.

⚠️ IT IS SIX UPLOADS, NOT SEVEN. Tasks 6 and 7 share queue 9620044 ("FOMO26 Task 6 and Task 7
(Method Track) Linear Probing and Bias and Fairness"). task6_centred.sif covers both; task7.sif is
never uploaded and is deliberately not even pinned in this file.

DEFAULT IS DRY-RUN. Nothing is uploaded without --execute, and --execute REQUIRES BOTH
--only <one key> AND --expect-eval-id <that key's pinned id>: one irreversible action per command.
There is NO resubmit flag of any kind in this file (argparse rejects one: TOTAL=1 means there is
no attempt 2 to retry), NO --sif-dir (every artifact's directory AND sha256 are pinned in
TEST_ARTIFACTS), and NO clock override on the execute path (--now-utc is a dry-run/selftest hook
and is refused together with --execute).

THIS FILE NEVER TARGETS A VALIDATION QUEUE. Its FIRST statement refuses every VAL id
9619542-9619554 (13 ids; 9619554 is the T6/7 Open VAL queue, 9619551 is unused) and every
Open-track TEST id (9620034/37/39/41/43/45) found in ANY argv token or ANY TEST_QUEUES row --
always on, before argparse. It is the mirror image of cluster/submit_to_synapse.py (the VAL
driver, VAL-only by design since 2026-08-15, sha256 ffdb21af...5403), which this file does NOT
modify and must never modify: each driver carries a one-directional, always-on refusal of the
other's id space. Cross-track rule (organizer email 2026-08-12): one foundation model competes on
ONE TEST track; our whole lineup is one stem (v3 run_id=89708), so the six Open TEST ids are a
refuse-set, never an option.

Binding cutoff: DEADLINE_TEST_UTC = 2026-08-31T06:59:00Z (= 2026-08-31 02:59 EDT), the
machine-enforced roundEnd of five of the six queues (9620036 T2 is an outlier ending
2026-09-01T11:59:00Z; recorded, never relied upon).

Usage (login node; the token reaches the process ONLY via the environment -- never on argv):
    cd /scratch/<cluster-user>/cliu238/fomo26 && source submit_env/bin/activate && set -a && . .env && set +a

    # dry run of all six rows (default) -- resolves live names, checks quota/window/eligibility,
    # hashes every artifact, uploads NOTHING; the UNRESOLVED T4 row refuses (it is deliberately LAST)
    python3 cluster/submit_test_stage.py --parent syn76570206

    # dry run of one row
    python3 cluster/submit_test_stage.py --parent syn76570206 --only t3_test --expect-eval-id 9620038 \\
        --expect-name-substrings "Stage TEST" "Task 3" "(Method Track)"

    # ONE queue, for real (the ONLY form --execute accepts)
    python3 cluster/submit_test_stage.py --parent syn76570206 --only t2_test --expect-eval-id 9620036 \\
        --expect-name-substrings "Stage TEST" "Task 2" "(Method Track)" --execute

    # local self-checks (Mac or cluster; no network, no synapseclient, stdlib only)
    python3 cluster/submit_test_stage.py --selftest

Preconditions (source of every TEST fact below: the 2026-08-15 DELTA probes, an internal record DELTA
sections D-G, read live 2026-08-15T15:19:55Z from the login node under synapseclient 4.13.0):
  - all six Method TEST queues HTTP 200, names verbatim as pinned in TEST_QUEUE_NAME_PIN, exactly
    ONE round each, limits [{TOTAL,1}], roundStart 2026-08-09T22:00:00Z, roundEnd
    2026-08-31T06:59:00Z (9620036: 2026-09-01T11:59:00Z); FariaTeam 3591694 isEligible/isRegistered
    True, isQuotaFilled False; our own submission count 0 on all six
  - SYNAPSE_AUTH_TOKEN in the cluster's .env; identity cliu238 / 3587805;
    getTeam("3591694") -> {'id': '3591694', 'name': 'FariaTeam'}; /team/3591694/member/3587805 -> 200
  - --parent must be a Synapse project WE own (default syn76570206, "FOMO26 Methods Track -
    FariaTeam (JHU)"); syn72120565 is the organizers' project and is refused
  - the artifact bytes on disk hash to the TEST_ARTIFACTS pins (transcribed from the VAL driver's
    EXPECTED_SHA256, the historical source of truth; --selftest asserts equality by ast, never import)
  - the T4 row is UNRESOLVED (sif_name None) until the owner closes it (runbook step 2b, rule R2)
"""
import argparse
import ast
import hashlib
import json
import os
import sys
from datetime import datetime, timezone

# ---------------------------------------------------------------------------------------------
# TABLES -- plain literals only (no call expression in any assigned value). An earlier plan's freeze
# gate and an earlier plan's rehearsal parse them with ast.literal_eval, which raises on frozenset/
# set()/range()/f-strings. Selftest g16 enforces this.
# ---------------------------------------------------------------------------------------------

# The two literals every resolved TEST name MUST contain, and the two it MUST NOT contain.
# "Method Track" is a substring of BOTH the VAL name ("[Stage: VAL] ... (Method Track)") and the
# TEST name ("Stage TEST - FINAL SUBMISSION ONLY - ... (Method Track)"), so a track check alone
# cannot tell the stages apart -- the stage literal and the per-id pin do that.
TEST_STAGE_LITERAL = "Stage TEST - FINAL SUBMISSION ONLY"
METHOD_TRACK_LITERAL = "(Method Track)"
OPEN_TRACK_LITERAL = "(Open Track)"
VAL_STAGE_TAG = "[Stage: VAL]"

# task key -> (eval id, sif filename or None, human label). Eval ids are STRINGS (repo convention,
# same as the VAL driver). ROW ORDER IS DELIBERATE: the five DECIDED rows weight-descending, then
# t4_test LAST -- an unresolved artifact sys.exits and the loop aborts at the first refusal, so a
# bare all-six dry run rehearses the five decided rows first (an earlier plan asserts exactly that
# shape). Under the execute flag the order is irrelevant (--only is mandatory: one queue per
# command) and the runbook prescribes the weight-descending sequence. When the owner closes the T4
# row, ONLY its sif_name element changes -- the row does not move.
TEST_QUEUES = [
    # T2 (25%): task2_armB.sif -- the arm-B 1.0mm-iso full-split retrain of the seg head. Hidden VAL
    # read: submission 9774982 (entity syn76700298, SCORED 2026-08-08) DSC 0.194 / NSD 0.182 -- NSD
    # field-best, +44% over attempt 1's 0.126, no internal-vs-hidden inflation. Deciding doc:
    # docs/t2_armB_ship_decision_20260807.md. Presumptive T2 TEST artifact.
    ("t2_test", "9620036", "task2_armB.sif",
     "Task 2 Meningioma Segmentation (Method TEST, ~25% weight; task2_armB.sif = arm-B 1.0mm-iso "
     "full-split retrain; hidden VAL DSC 0.194 / NSD 0.182 field-best NSD, submission 9774982; "
     "docs/t2_armB_ship_decision_20260807.md)"),
    # T6+7 (20%): task6_centred.sif -- the centring-transform build of the shared T6/T7 embedding
    # wrapper. Hidden VAL read: submission 9774965 (SCORED 2026-08-08) T6 AUROC 0.635 / F1 0.464
    # (up from 0.627 / 0.358), T7 AUROC 0.921 / F1 0.924. Deciding doc:
    # docs/t67_centred_val_ship_decision_20260807.md. SHARED queue: one upload covers both tasks.
    ("t67_test", "9620044", "task6_centred.sif",
     "Tasks 6+7 Linear Probing & Fairness (Method TEST, SHARED queue, ~20% weight; task6_centred.sif "
     "= centring-transform build; hidden VAL T6 AUROC 0.635 / F1 0.464, T7 0.921 / 0.924, submission "
     "9774965; docs/t67_centred_val_ship_decision_20260807.md)"),
    # T1 (10%): task1_ensD.sif -- arm-D late_fusion + 2.0mm conform + 6-seed logit-mean ensemble.
    # Hidden read: submission 9774988 on the Open-T1 VAL queue (entity syn76712903, SCORED
    # 2026-08-09T03:58:07Z) AUROC 0.739 (0.579 -> 0.739), pre-registered Band A fired. Deciding doc:
    # docs/t1_open_read_decision_20260808.md. Methods-eligible: same v3 stem, organizer data only,
    # and Open and Methods VAL score the SAME hidden set; the cross-track rule sends the whole
    # single-stem lineup to the Methods TEST queues.
    ("t1_test", "9620035", "task1_ensD.sif",
     "Task 1 Infarct Detection (Method TEST, ~10% weight; task1_ensD.sif = arm-D late_fusion + 2.0mm "
     "conform + 6-seed logit-mean ensemble; hidden read AUROC 0.739 on Open-T1 VAL, submission "
     "9774988, pre-registered Band A; docs/t1_open_read_decision_20260808.md)"),
    # T3 (10%): task3_geo.sif -- the 1.0mm-conform inference-geometry fix. Hidden VAL read: submission
    # 9774618 (entity syn76583395, SCORED 2026-08-03) MAE 9.676 / CORR 0.666, rank 1 of 17 at the
    # time. Deciding doc: docs/t3_test_ship_decision_20260804.md.
    ("t3_test", "9620038", "task3_geo.sif",
     "Task 3 Brain Age Regression (Method TEST, ~10% weight; task3_geo.sif = 1.0mm-conform geometry "
     "fix; hidden VAL MAE 9.676 / CORR 0.666, submission 9774618; "
     "docs/t3_test_ship_decision_20260804.md)"),
    # T5 (10%): task5_probe.sif -- the frozen-stem L2-logistic probe readout. Hidden VAL read:
    # submission 9774748 (entity syn76604170, SCORED 2026-08-05T11:00:04Z) AUROC 0.6900 (from 0.4796);
    # the pre-committed reading rule fired "confirms neither" band. Deciding doc:
    # docs/t5_test_ship_decision_20260807.md.
    ("t5_test", "9620042", "task5_probe.sif",
     "Task 5 Polymicrogyria Classification (Method TEST, ~10% weight; task5_probe.sif = frozen-stem "
     "probe readout; hidden VAL AUROC 0.6900, submission 9774748, pre-committed reading rule fired "
     "'confirms neither'; docs/t5_test_ship_decision_20260807.md)"),
    # T4 (25%): CLOSED 2026-08-16 on task4_kfold3.sif per rule R2 -- row stays LAST on
    # purpose (see the table comment). Owner, 2026-08-12, verbatim: 先别定，把这一行留到清单冻结前再说
    # ("do not decide yet; leave this row until just before the manifest freeze"). The 8/14 organizer
    # re-score (wrong dataset) REVERSED the old Band-C "keep task4.sif": on the corrected board
    # task4_kfold3.sif 0.403189 / 0.627227 is our BEST and task4.sif 0.363024 / 0.582692 our WORST
    # (docs/t4_leaderboard_rescore_observed_20260814.md), so the presumptive default is
    # task4_kfold3.sif. Close per pre-registered rule R2 (docs/t4_kfold5_mirror_val_decision_20260815.md
    # section 5) + Reading 2 (docs/t4_methods_val_attempt3_decision_20260815.md section 5) once the two
    # mirror scores land; if they have not landed by ~2026-08-25, close on task4_kfold3.sif. The close
    # is a DATA-ONLY edit of this row's sif_name to a member of T4_ALLOWED (runbook step 2b).
    ("t4_test", "9620040", "task4_kfold3.sif",
     "Task 4 Trigeminal Neuralgia Segmentation (Method TEST, ~25% weight; task4_kfold3.sif = K=8 CV "
     "retrain, folds {5,2,0} logit-mean ensemble; CLOSED 2026-08-16 per owner decision 2026-08-15 "
     "verbatim 等镜像出分后按 R2 定 (Recommended); R2 live read all six SCORED: rank 1 on BOTH metrics, "
     "DSC 0.403189 / NSD 0.627227, mean rank 1.0, owner_call false; ranking kfold3 1.0, geo 2.5, "
     "kfold5_mirror 3.0, ens3 4.0, geo_mirror 4.5, task4 6.0; "
     "docs/t4_kfold5_mirror_val_decision_20260815.md section 5 (R2); readout appendix 260815-tbv)"),
]

# eval id -> the verbatim substring the LIVE evaluation name must contain. Live name =
# "Stage TEST - FINAL SUBMISSION ONLY - " + this substring (re-verified 2026-08-15T15:19:55Z).
# The six ids are hard-coded, never computed: 9620034 is Task 1 OPEN and 9620035 is Task 1
# METHOD -- the pair is INVERTED relative to Tasks 2-7 (9620034 was created 2026-07-31T08:51:02.683Z,
# ~8 min before the other eleven), so any "even id = Method" rule is right for T2-T7 and wrong
# for T1. Selftest g13 also asserts each pin carries its own row's task token, so two pins
# transcribed into each other's slots are caught.
TEST_QUEUE_NAME_PIN = {
    "9620035": "FOMO26 Task 1 (Method Track) Infarct Detection",
    "9620036": "FOMO26 Task 2 (Method Track) Meningioma Segmentation",
    "9620038": "FOMO26 Task 3 (Method Track) Brain Age Regression",
    "9620040": "FOMO26 Task 4 (Method Track) Trigeminal Neuralgia Segmentation",
    "9620042": "FOMO26 Task 5 (Method Track) Polymicrogyria Classification",
    "9620044": "FOMO26 Task 6 and Task 7 (Method Track) Linear Probing and Bias and Fairness",
}

# The task token each row's pin must contain (derived from the key; used by the coherence check).
TASK_TOKEN_BY_KEY = {
    "t1_test": "Task 1",
    "t2_test": "Task 2",
    "t3_test": "Task 3",
    "t4_test": "Task 4",
    "t5_test": "Task 5",
    "t67_test": "Task 6 and Task 7",
}

# REFUSE-set 1: the six OPEN-track TEST ids -- never a target. 9620034 = Task 1 OPEN (the inverted
# pair, see above; createdOn 2026-07-31T08:51:02.683Z), 9620037 T2 Open, 9620039 T3 Open, 9620041 T4
# Open, 9620043 T5 Open, 9620045 T6+7 Open. Cross-track rule (organizer email 2026-08-12,
# docs/organizer_email_final_submission_20260812.md): "you may not participate on the open track
# with your methods track foundation model" -- our whole lineup is ONE stem (v3 run_id=89708), so
# these are refused in argv and in TEST_QUEUES, always.
TEST_OPEN_IDS = {"9620034", "9620037", "9620039", "9620041", "9620043", "9620045"}

# REFUSE-set 2: the mirror-image VALIDATION span, EXACTLY these 13 strings (live enumeration
# 2026-08-15, an internal record DELTA section D): Methods VAL = 42/44/46/48/50/53, Open VAL =
# 43/45/47/49/52/54. Span correction: 9619554 is the T6/7 OPEN VAL queue (a span ending at 553
# would MISS it); 9619551 is a 404 (unused, harmless in the set); 9619538-9619541 belong to another
# challenge and are NOT in the set. Applied as a substring test over EVERY argv token AND as exact
# membership over every TEST_QUEUES row, as the FIRST statement of main(), always on. Belt and
# braces: stage_name_guard also refuses any resolved name containing "[Stage: VAL]".
VAL_STAGE_EVAL_IDS = {
    "9619542", "9619543", "9619544", "9619545", "9619546", "9619547", "9619548",
    "9619549", "9619550", "9619551", "9619552", "9619553", "9619554",
}

# sif_name -> (absolute directory on the cluster, sha256). Location AND digest are pinned per
# artifact; there is no --sif-dir. The digests are TRANSCRIBED from the VAL driver's EXPECTED_SHA256
# (cluster/submit_to_synapse.py), where each was pinned at gate time -- that table is the single
# historical source of truth, and selftest g15 asserts equality under the same sif_name by
# ast.literal_eval of the sibling file (never exec, never import), so this table can never become
# a second hand-typed copy that drifts. task7.sif and task4_ens5.sif are deliberately ABSENT (as
# they are from EXPECTED_SHA256). Note task4_geo.sif lives in geo_build/ -- there is NO
# containers/task4_geo.sif (verified 2026-08-15).
TEST_ARTIFACTS = {
    "task1_ensD.sif": ("/scratch/<cluster-user>/cliu238/fomo26/t1ensD_build",
                       "e105f0c38023a485cd6b3f1caa938bcd967a448b58d5dae5d81a6770d5cd1237"),
    "task2_armB.sif": ("/scratch/<cluster-user>/cliu238/fomo26/t2armB_build",
                       "b81f188a5a87aaaa78ee8c06d156565d5d6ac2795734c39783daf23353945695"),
    "task3_geo.sif": ("/scratch/<cluster-user>/cliu238/fomo26/geo_build",
                      "5c96de198d0f92bd3ab17bce5d0008abbfd916e3b3fd8f6c242e8b5960dd4757"),
    "task5_probe.sif": ("/scratch/<cluster-user>/cliu238/fomo26/t5probe_build",
                        "d6ad8403c4f633685c687e3f94a963411b84fbb3c3429fa63e522504410c0c59"),
    "task6_centred.sif": ("/scratch/<cluster-user>/cliu238/fomo26/containers",
                          "b86bb4bdcbccb7b13e88d1a1bb8e5b7f128b09d6f94bb951eeb5769cd91fe77c"),
    "task4_kfold3.sif": ("/scratch/<cluster-user>/cliu238/fomo26/t4kfold3_build",
                         "83c4b0d1fe3d03412d058462d7343b385f970c863208108c0e23f6e5db208bc1"),
    "task4_geo_mirror.sif": ("/scratch/<cluster-user>/cliu238/fomo26/t4geomirror_build",
                             "7645f1d652e6cac091af93bdc405b6326f8d7a2ec95214a362d8325e549c72c4"),
    "task4_kfold5_mirror.sif": ("/scratch/<cluster-user>/cliu238/fomo26/t4kfold5mirror_build",
                                "eb7c3626d9d6325b18c9224114e215ad091f0d8adb6462a69b019839dbd9e48f"),
    "task4_geo.sif": ("/scratch/<cluster-user>/cliu238/fomo26/geo_build",
                      "8a6986f75dc171e94842e33c9bdca7688bff3f5dd88b54b6d5826d69555f1c36"),
    "task4_ens3.sif": ("/scratch/<cluster-user>/cliu238/fomo26/t4ens3_build",
                       "3b36a84c3b30a4854488bc4e6e9b55bac41de2447c0b938ca5fe89b926a4ceac"),
    "task4.sif": ("/scratch/<cluster-user>/cliu238/fomo26/containers",
                  "2cc97f0cdf3fd6683173eb5c6d119ea0af747d005d709909ace3e26a9d192ae5"),
}

# The six names the T4 row may be closed to, in this order (an internal record PREMISE UPDATE consequence
# 3', owner-vetoable): presumptive default task4_kfold3.sif first. Close rule R2
# (docs/t4_kfold5_mirror_val_decision_20260815.md section 5) + Reading 2
# (docs/t4_methods_val_attempt3_decision_20260815.md section 5). task4_ens5.sif is never a member.
T4_ALLOWED = ("task4_kfold3.sif", "task4_geo_mirror.sif", "task4_kfold5_mirror.sif",
              "task4_geo.sif", "task4_ens3.sif", "task4.sif")

# DIGEST-keyed block for task4_ens5.sif. Why a name-keyed BANNED entry cannot fire: the VAL
# driver's own audit (its comment above EXPECTED_SHA256) found its task7.sif BANNED check DEAD
# CODE, because sif_name only ever comes from the queue table, which never names a banned file.
# task4_ens5.sif differs from the shippable task4_ens3.sif by ONE character, so the block keys on
# the BYTES: digest_guard evaluates FORBIDDEN_SHA256 BEFORE the TEST_ARTIFACTS pin lookup, so the
# ens5 bytes are named as ens5 even when they sit under a shippable filename (selftest g08 observes
# exactly that). The key was MEASURED on the cluster on 2026-08-15 (`sha256sum
# /scratch/<cluster-user>/cliu238/fomo26/t4ens5_build/task4_ens5.sif`, 9179107328 bytes, mtime
# 2026-08-09 14:17:42 EDT) and agrees with the value cited in docs/t4_test_ship_decision_20260809.md;
# a doc-cited value alone was never acceptable as a pin because a wrong pin is a block that cannot
# fire.
FORBIDDEN_SHA256 = {
    "a6ed4e018b142bbd4e4b5104bd751a29b7285eed3ed3dcfc64cff8124f108b73":
        "task4_ens5.sif -- G-timing FAIL: worst_timing_sec 136.914 vs budget_sec 120.0 (verdict FAIL, "
        "cluster/task4_ens5_equivalence_result.json); its name differs from the shippable task4_ens3.sif "
        "by ONE character, so this block keys on the digest, not the name; digest MEASURED on the "
        "cluster 2026-08-15 (9179107328 bytes, mtime 2026-08-09 14:17:42 EDT). NEVER upload it.",
}

TEAM_ID = "3591694"
TEAM_NAME = "FariaTeam"
PARENT_PROJECT_DEFAULT = "syn76570206"   # "FOMO26 Methods Track - FariaTeam (JHU)" -- ours
ORGANIZERS_PROJECT = "syn72120565"       # the organizers' project -- refused
# Machine-enforced roundEnd of the TEST queues (= 2026-08-31 02:59:00 EDT). 9620036 (T2 Method) is an
# outlier ending 2026-09-01T11:59:00Z -- recorded, NEVER relied upon: this project's binding cutoff
# is the earlier instant, so deadline_guard refuses after it even if that one server window is
# still open.
DEADLINE_TEST_UTC = "2026-08-31T06:59:00Z"
EXPECTED_ROUND_LIMITS = [{"limitType": "TOTAL", "maximumSubmissions": 1}]
# SHARED with the VAL driver: one ledger of every irreversible action. Safe by construction: rows
# key on eval_id, so 96200xx (TEST) and 96195xx (VAL) rows can never block each other, and both
# readers tolerate extra keys (this driver adds stage/driver/team_id).
LEDGER_DEFAULT = "cluster/synapse_submissions.json"
# The committed lineup manifest. Read ONLY on the execute path, and only to refuse: the phase's
# premise is a FROZEN lineup, but until 2026-08-15 that precondition existed solely as a line in a human
# checklist -- this driver never opened the file, so the execute flag was accepted against a DRAFT manifest,
# or one whose last --check fired. Dry runs are deliberately NOT gated on it (the rehearsal must keep working
# while the manifest is still DRAFT).
MANIFEST_DEFAULT = "cluster/test_stage/test_lineup_manifest_20260815.json"

# The refusal every T4 attempt meets while the row is UNRESOLVED (artifact_guard). Cites ONLY the
# R2 docs and the re-score doc -- never docs/t4_test_ship_decision_20260809.md, whose Band-C
# default (task4.sif) is dead on the corrected board.
T4_UNRESOLVED_MSG = (
    "row 't4_test' has NO artifact (sif_name is None) -- the T4 lineup row is UNRESOLVED by owner "
    "decision (2026-08-12, verbatim: 先别定，把这一行留到清单冻结前再说 -- 'do not decide yet; leave this "
    "row until just before the manifest freeze'). presumptive default = task4_kfold3.sif (corrected "
    "board 0.403189 DSC / 0.627227 NSD, our best T4 number anywhere -- "
    "docs/t4_leaderboard_rescore_observed_20260814.md). The close follows pre-registered rule R2 "
    "(docs/t4_kfold5_mirror_val_decision_20260815.md section 5) and Reading 2 "
    "(docs/t4_methods_val_attempt3_decision_20260815.md section 5) once the two mirror scores "
    "(9775956 Open / 9775957 Methods) land; if they have not landed, close by 2026-08-25 on "
    "task4_kfold3.sif. The close is a DATA-ONLY edit of this row's sif_name to a member of "
    "T4_ALLOWED, then re-selftest, re-sync, re-check -- runbook step 2b (Plan 18-05). Nothing is "
    "submitted for T4 until then."
)


# ---------------------------------------------------------------------------------------------
# Helpers derived from cluster/submit_to_synapse.py lines 393-414 (sha256, _append_record).
# Copied, not imported: the upload path of a TOTAL=1 tool must have zero import-time coupling to a
# 600-line VAL-specific module (a future module-level side effect there would break this driver in
# ways unrelated to TEST), and importing it would load the live VAL QUEUES into a process whose
# entire purpose is never to touch VAL.
#
# DELIBERATE DIVERGENCE, recorded 2026-08-15 (WR-02). `sha256` is still BYTE-EQUAL to the sibling's and
# g18 asserts exactly that. `_append_record` is NOT, and must not be: the VAL version opens the
# destination with "w" (TRUNCATE) and only then serialises, so any exception inside json.dump leaves the
# ledger EMPTY with the previous rows gone and no .corrupt sidecar (that path covers only an unparseable
# EXISTING file); it also leaks the read handle. That is unacceptable for the ONLY local record of a
# consumed TOTAL=1 attempt. The TEST version writes a temp file, fsyncs, and os.replace()s it into place,
# so the ledger is either wholly the old bytes or wholly the new bytes. The VAL driver is byte-frozen at
# sha256 ffdb21af..5403 and is NOT edited from here; instead g18 pins the sha256 of ITS `_append_record`
# body, so a future change on that side is still detected -- the drift-detection value of the old
# byte-equality case is preserved without forcing this driver to keep a known-unsafe write.
# ---------------------------------------------------------------------------------------------

def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _read_ledger_rows(path):
    """Read the ledger, side-caring a malformed file. Closes its handle (the VAL copy does not)."""
    if not os.path.exists(path):
        return []
    try:
        with open(path) as fh:
            prev = json.load(fh)
    except Exception:
        # never lose a record to a malformed file — side-car it and start clean
        os.rename(path, path + ".corrupt")
        return []
    if not isinstance(prev, list):
        os.rename(path, path + ".corrupt")
        return []
    return prev


def _write_ledger_rows(path, rows):
    """ATOMIC write: serialise into <path>.tmp, fsync, then os.replace it into place. The ledger is
    therefore either wholly the old bytes or wholly the new bytes -- never the truncated middle that a
    truncate-the-destination-first write leaves behind if serialisation raises. (The needle g18 hunts for
    is deliberately NOT spelled anywhere in this function.)"""
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(rows, fh, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _append_record(path, row):
    """Append one row, crash-safely. Called for the INTENT row immediately BEFORE syn.submit and (via
    _upgrade_record) for the completed row immediately after it -- never deferred."""
    _write_ledger_rows(path, _read_ledger_rows(path) + [row])


def merge_submitted_row(rows, row):
    """Pure core, no I/O. Replace this eval_id's SUBMIT_ATTEMPTED intent row (written moments earlier by
    THIS process, so there is at most one) with the completed row; append if none is found. Never drops,
    reorders or rewrites any other row -- VAL rows included."""
    out = list(rows)
    for i in range(len(out) - 1, -1, -1):
        r = out[i]
        if isinstance(r, dict) and r.get("state") == "SUBMIT_ATTEMPTED" \
                and str(r.get("eval_id")) == str(row.get("eval_id")):
            out[i] = row
            return out
    return out + [row]


def _upgrade_record(path, row):
    """Replace this eval_id's intent row with the completed one, atomically."""
    _write_ledger_rows(path, merge_submitted_row(_read_ledger_rows(path), row))


def parse_utc(s):
    """The ONE place an ISO instant is parsed (roundStart/roundEnd such as
    '2026-08-09T22:00:00.000Z' -- fractional seconds AND a trailing 'Z' -- DEADLINE_TEST_UTC, and
    --now-utc). Replaces a trailing 'Z' with '+00:00' before datetime.fromisoformat (fromisoformat
    rejects a trailing 'Z' before Python 3.11) and always returns an AWARE UTC datetime, so a naive
    datetime is never compared with an aware one."""
    text = str(s).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _field(obj, name):
    """Read a field from a dict-like (synapseclient DictObject, plain dict) or an attribute object."""
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


# ---------------------------------------------------------------------------------------------
# PURE GUARD PREDICATES. Each returns None for "no objection" and a non-empty refusal string
# otherwise; main() wraps a refusal as sys.exit("REFUSING: " + msg). No predicate touches the
# network, the filesystem, synapseclient, scipy, or the clock except through explicit arguments
# (the g4_silent_load_audit.py convention: pure core, no I/O). Where a MISSING answer would
# otherwise read as "no objection", the predicate RAISES instead (analyze_t2_geo.py commit
# 90f9338: a missing dependency once turned a positive verdict into a null one).
# ---------------------------------------------------------------------------------------------

def scan_argv_and_queues(argv, queues):
    """Pure core, no I/O. Mirror image of the VAL driver's _assert_no_test_stage_ids: refuse if any
    VAL id (9619542-9619554) or any Open-track TEST id occurs as a substring of ANY argv token, or
    is the eval_id of ANY queues row. Called as the FIRST statement of main(), before argparse.
    Incidents behind it: the inverted T1 pair (9620034 = T1 OPEN) and the 9619554 span miss (a
    refuse-set ending at 553 would let the T6/7 Open VAL queue through)."""
    for tok in list(argv):
        text = str(tok)
        for vid in sorted(VAL_STAGE_EVAL_IDS):
            if vid in text:
                return (f"VALIDATION-stage evaluation id {vid} appears in the command ({tok!r}). This "
                        f"driver targets the six Methods TEST queues only; VAL queues 9619542-9619554 "
                        f"belong to cluster/submit_to_synapse.py and are never touched here.")
        for oid in sorted(TEST_OPEN_IDS):
            if oid in text:
                return (f"OPEN-track TEST evaluation id {oid} appears in the command ({tok!r}). "
                        f"Cross-track rule (organizer email 2026-08-12): our single-stem lineup competes "
                        f"on the Methods TEST queues only; the six Open TEST ids are a refuse-set, never "
                        f"a target.")
    for row in queues:
        eid = str(row[1])
        if eid in VAL_STAGE_EVAL_IDS:
            return (f"TEST_QUEUES row {row[0]!r} targets VALIDATION-stage evaluation {eid} -- this driver "
                    f"must never carry a VAL queue.")
        if eid in TEST_OPEN_IDS:
            return (f"TEST_QUEUES row {row[0]!r} targets OPEN-track TEST evaluation {eid} -- this driver "
                    f"must never carry an Open queue (cross-track rule).")
    return None


def stage_name_guard(eval_id, ev_name):
    """Pure core, no I/O. Refuse unless the resolved evaluation NAME is a Methods-track TEST-stage
    queue whose name still contains the pinned per-id substring. Incident behind it: "Method Track"
    is a substring of BOTH the VAL and the TEST names, so the stage literal, the VAL tag, the Open
    literal and the per-id pin are all checked (an organizer re-point of an id would show up as a
    changed name)."""
    name = ev_name or ""
    eid = str(eval_id)
    if TEST_STAGE_LITERAL not in name:
        return (f"evaluation {eid} is {ev_name!r} -- lacks the literal {TEST_STAGE_LITERAL!r} ('Stage TEST'): "
                f"not a TEST-stage FINAL SUBMISSION ONLY queue. Wrong stage -- nothing submitted.")
    if VAL_STAGE_TAG in name:
        return (f"evaluation {eid} is {ev_name!r} -- carries the {VAL_STAGE_TAG} tag; this driver never "
                f"touches a VALIDATION-stage queue.")
    if OPEN_TRACK_LITERAL in name:
        return (f"evaluation {eid} is {ev_name!r} -- an Open Track queue. Cross-track rule: our lineup "
                f"competes on the Methods TEST track only. Wrong track -- nothing submitted.")
    if METHOD_TRACK_LITERAL not in name:
        return (f"evaluation {eid} is {ev_name!r} -- lacks {METHOD_TRACK_LITERAL!r}. Wrong track -- "
                f"nothing submitted.")
    pin = TEST_QUEUE_NAME_PIN.get(eid)
    if pin is None:
        return (f"evaluation {eid} has no pinned name in TEST_QUEUE_NAME_PIN -- it is not one of the six "
                f"Methods TEST targets. Nothing submitted.")
    if pin not in name:
        return (f"evaluation {eid} name changed: live name {ev_name!r} lacks the pinned substring {pin!r} "
                f"(organizer re-point?). STOP and re-verify the queue map -- nothing submitted.")
    return None


def _pinned_id_for_key(key, queues=None):
    for q in (TEST_QUEUES if queues is None else queues):
        if q[0] == key:
            return str(q[1])
    return None


def expect_guard(key, resolved_eval_id, expect_eval_id, expect_substrings, ev_name):
    """Pure core, no I/O. Refuse unless the resolved evaluation id equals the key's PINNED id
    (always -- independent of whether an expectation was passed); unless --expect-eval-id, when
    given, equals that pinned id; and unless every expected substring occurs in the resolved
    NAME. expect_eval_id None skips ONLY its own sub-check (the bare all-six dry run passes no
    expectation)."""
    pinned = _pinned_id_for_key(key)
    if pinned is None:
        return f"row {key!r} is not one of the six TEST_QUEUES keys. Nothing submitted."
    if str(resolved_eval_id) != pinned:
        return (f"row {key!r} resolved evaluation {resolved_eval_id}, but its pinned id is {pinned}. "
                f"Wrong queue -- nothing submitted.")
    if expect_eval_id is not None and str(expect_eval_id) != pinned:
        return (f"row {key!r} is pinned to evaluation {pinned}, but --expect-eval-id is {expect_eval_id}. "
                f"Wrong queue -- nothing submitted.")
    name = ev_name or ""
    for part in (expect_substrings or ()):
        if part not in name:
            return (f"evaluation {resolved_eval_id} name {ev_name!r} lacks the expected literal {part!r} "
                    f"(row {key!r}). Wrong queue -- nothing submitted.")
    return None


def team_guard(team, member_ok):
    """Pure core, no I/O. `team` is what syn.getTeam(TEAM_ID) returned (a Team DictObject or a
    dict); `member_ok` is whether GET /team/{TEAM_ID}/member/{me} succeeded. Refuse unless the
    resolved team is FariaTeam 3591694 and we are a member: an individual submission is auto-INVALID,
    and the resolved Team OBJECT (never a name string) is what syn.submit receives."""
    tid = _field(team, "id")
    tname = _field(team, "name")
    if str(tname) != TEAM_NAME:
        return (f"team resolved by id {TEAM_ID} is named {tname!r}, expected {TEAM_NAME!r} -- refusing to "
                f"submit under an unexpected team.")
    if str(tid) != TEAM_ID:
        return (f"team object id {tid!r} != {TEAM_ID} -- the resolved team is not FariaTeam 3591694; "
                f"refusing.")
    if not member_ok:
        return (f"membership lookup GET /team/{TEAM_ID}/member/<me> failed -- cannot confirm we are a "
                f"member of {TEAM_NAME}; an individual submission is auto-INVALID. Refusing.")
    return None


def quota_guard(rounds_resp, eligibility, own_count, now, eval_id):
    """Pure core, no I/O. The live H2 pre-check on ONE queue: exactly one round, `now` inside
    [roundStart, roundEnd], limits == TOTAL/1, team eligible+registered+quota unfilled, and our own
    submission count 0. `rounds_resp` must be the FULL envelope {"page": [...]} returned by POST
    /evaluation/{id}/round/list -- a bare list, a missing/empty page, a round missing
    roundStart/roundEnd/limits, or a non-integer own count RAISES ValueError (never None: a missing
    quota answer is not evidence of an open quota -- 90f9338). A changed limit is a STOP in both
    modes: it means the world changed."""
    if not isinstance(rounds_resp, dict) or "page" not in rounds_resp:
        raise ValueError(f'round/list response for evaluation {eval_id} is not the expected '
                         f'{{"page": [...]}} envelope (got {type(rounds_resp).__name__}); refusing to '
                         f'infer an open quota from a malformed answer.')
    page = rounds_resp["page"]
    if not isinstance(page, list) or len(page) == 0:
        raise ValueError(f'round/list response for evaluation {eval_id} has an empty or non-list "page" '
                         f'-- no round information; refusing to infer an open quota.')
    if len(page) != 1:
        return (f"evaluation {eval_id} has {len(page)} rounds, expected exactly 1 -- the world changed; "
                f"STOP and re-verify before any upload.")
    rnd = page[0]
    if not isinstance(rnd, dict):
        raise ValueError(f"round entry for evaluation {eval_id} is not an object: {rnd!r}")
    # evaluationId is REQUIRED, exactly like its three siblings. It used to be checked only when present
    # ("if 'evaluationId' in rnd and ..."), so an answer that OMITTED the field -- the one shape that can hide
    # a quota answer belonging to a DIFFERENT queue -- was read as agreement. Every other key here raises on
    # absence for the stated reason "a missing quota answer is not evidence of an open quota" (90f9338); this
    # one silently agreed. The committed 2026-08-15 envelope carries the field on all six queues.
    for k in ("roundStart", "roundEnd", "limits", "evaluationId"):
        if k not in rnd:
            raise ValueError(f"round for evaluation {eval_id} is missing {k!r}: {rnd!r} -- refusing to "
                             f"infer an open quota from an incomplete answer.")
    if str(rnd["evaluationId"]) != str(eval_id):
        return (f"round/list answered for evaluation {rnd['evaluationId']!r}, not {eval_id} -- mismatched "
                f"quota answer; STOP.")
    elig = eligibility or {}
    if elig.get("isEligible") is not True:
        return (f"team {TEAM_ID} isEligible={elig.get('isEligible')!r} on evaluation {eval_id} -- not "
                f"eligible; nothing submitted.")
    if elig.get("isRegistered") is not True:
        return (f"team {TEAM_ID} isRegistered={elig.get('isRegistered')!r} on evaluation {eval_id} -- not "
                f"registered; nothing submitted.")
    if elig.get("isQuotaFilled") is not False:
        return (f"team {TEAM_ID} isQuotaFilled={elig.get('isQuotaFilled')!r} on evaluation {eval_id} -- "
                f"the TOTAL=1 quota is filled or unknown; nothing submitted.")
    start = parse_utc(rnd["roundStart"])
    end = parse_utc(rnd["roundEnd"])
    if now < start:
        return (f"now {now.isoformat()} is before roundStart {rnd['roundStart']} for evaluation {eval_id} "
                f"-- the window is not open; nothing submitted.")
    if now > end:
        return (f"now {now.isoformat()} is after roundEnd {rnd['roundEnd']} for evaluation {eval_id} -- "
                f"the window is closed; nothing submitted.")
    if rnd["limits"] != EXPECTED_ROUND_LIMITS:
        return (f"evaluation {eval_id} round limits {rnd['limits']!r} != expected {EXPECTED_ROUND_LIMITS!r} "
                f"-- the quota changed, so the world changed; STOP in both modes and re-verify.")
    if isinstance(own_count, bool) or not isinstance(own_count, int):
        raise ValueError(f"own submission count for evaluation {eval_id} is {own_count!r}, not an integer "
                         f"-- refusing to infer 'no prior submission' from a missing answer.")
    if own_count != 0:
        return (f"evaluation {eval_id} already has {own_count} submission(s) from us "
                f"(submission/bundle totalNumberOfResults) -- under TOTAL=1 the attempt is GONE; "
                f"investigate, never retry.")
    return None


def deadline_guard(now):
    """Pure core, no I/O. Refuse once `now` is past DEADLINE_TEST_UTC -- even if a server window
    (the 9620036 outlier) is still open: this project never relies on the outlier."""
    if now > parse_utc(DEADLINE_TEST_UTC):
        return (f"now {now.isoformat()} is past the binding TEST deadline {DEADLINE_TEST_UTC} "
                f"(= 2026-08-31 02:59:00 EDT). Nothing submitted -- the 9620036 outlier window is never "
                f"relied upon.")
    return None


# sif_name family each key may carry (a transposed row would upload one task's container to
# another task's TOTAL=1 queue).
_KEY_SIF_PREFIX = {
    "t1_test": "task1", "t2_test": "task2", "t3_test": "task3",
    "t4_test": "task4", "t5_test": "task5", "t67_test": "task6",
}


def artifact_guard(key, sif_name):
    """Pure core, no I/O. Refuse an UNRESOLVED row (sif_name None -- the owner's 8/12 deferral,
    re-derived after the 8/14 re-score: presumptive default task4_kfold3.sif, close rule R2), a T4
    name outside T4_ALLOWED, a name with no TEST_ARTIFACTS pin, or a name from another task's family.
    Runs BEFORE any path join (which would TypeError on None)."""
    if sif_name is None:
        if key == "t4_test":
            return T4_UNRESOLVED_MSG
        return f"row {key!r} has no artifact (sif_name is None) -- UNRESOLVED rows are never shippable."
    if key == "t4_test" and sif_name not in T4_ALLOWED:
        return (f"row 't4_test' names {sif_name!r}, which is NOT in T4_ALLOWED {T4_ALLOWED!r} -- the "
                f"owner-vetoable six-name close set (CONTEXT.md PREMISE UPDATE consequence 3'); "
                f"task4_ens5.sif is never allowed. Nothing submitted.")
    if sif_name not in TEST_ARTIFACTS:
        return (f"row {key!r} names {sif_name!r}, which has no pin in TEST_ARTIFACTS -- not an approved "
                f"upload artifact. Nothing submitted.")
    prefix = _KEY_SIF_PREFIX.get(key)
    if prefix is None:
        return f"row {key!r} is not one of the six TEST_QUEUES keys. Nothing submitted."
    if not str(sif_name).startswith(prefix):
        return (f"row {key!r} names {sif_name!r}, which is not a {prefix}* artifact -- a transposed row "
                f"would upload another task's container to this TOTAL=1 queue. Nothing submitted.")
    return None


def digest_guard(sif_name, digest, artifacts=None, forbidden=None):
    """Pure core, no I/O. `digest` is the sha256 of the bytes on disk. The FORBIDDEN check runs
    BEFORE the pin lookup so task4_ens5.sif's bytes are named as ens5 even under a shippable
    filename (G-timing FAIL 136.914 s vs 120 s; the VAL driver's name-keyed BANNED is dead code by
    its own audit). Then the digest must equal the TEST_ARTIFACTS pin for sif_name."""
    table = TEST_ARTIFACTS if artifacts is None else artifacts
    banned = FORBIDDEN_SHA256 if forbidden is None else forbidden
    d = str(digest).lower()
    if d in banned:
        return (f"the bytes presented as {sif_name!r} hash to {d}, which is the FORBIDDEN digest of "
                f"task4_ens5.sif: {banned[d]}")
    pin = table.get(sif_name)
    if pin is None:
        return f"{sif_name} has no pinned sha256 in TEST_ARTIFACTS -- it is not an approved upload artifact."
    if d != str(pin[1]).lower():
        return (f"{sif_name} sha256 mismatch.\n  expected {pin[1]}\n  actual   {d}\n"
                f"This is NOT the artifact that passed the gates. Do not upload it.")
    return None


def execute_flags_guard(execute, only, expect_eval_id, queues, now_utc=None):
    """Pure core, no I/O. Under the execute flag: --only <one key> AND --expect-eval-id equal to that
    key's pinned id are both mandatory (one irreversible TOTAL=1 action per command), and --now-utc
    is refused (a clock override would bypass deadline_guard/quota_guard; it is legal only in dry
    run and selftest -- there is no override flag on the execute path). Incidents: the 8/10 argv
    exposure and the TOTAL=1 world."""
    if not execute:
        return None
    pinned = {q[0]: str(q[1]) for q in queues}
    if only is None:
        return (f"the execute flag requires --only <key>: one irreversible action (TOTAL=1) per command. "
                f"Valid keys: {' '.join(pinned)}. Nothing submitted.")
    if only not in pinned:
        return f"--only {only!r} is not a TEST_QUEUES key; valid keys: {' '.join(pinned)}. Nothing submitted."
    if expect_eval_id is None:
        return (f"the execute flag requires --expect-eval-id <id> equal to the pinned id of --only "
                f"{only!r} ({pinned[only]}): an irreversible upload must restate the queue it expects. "
                f"Run the dry run first, read the 'queue  :' line, then pass that id back explicitly.")
    if str(expect_eval_id) != pinned[only]:
        return (f"--expect-eval-id {expect_eval_id} does not equal the pinned id {pinned[only]} of --only "
                f"{only!r}. Wrong queue -- nothing submitted.")
    if now_utc is not None:
        return (f"--now-utc is a dry-run/selftest clock override and is refused together with the execute "
                f"flag: it would bypass deadline_guard/quota_guard on the TOTAL=1 path. Nothing submitted.")
    return None


def parent_guard(parent):
    """Pure core, no I/O. Refuse the organizers' project (syn72120565) and any non-synId."""
    p = str(parent or "")
    if p == ORGANIZERS_PROJECT:
        return (f"--parent {ORGANIZERS_PROJECT} is the organizers' project; we cannot write to it. Use a "
                f"project WE own (default {PARENT_PROJECT_DEFAULT}).")
    if not (p.startswith("syn") and p[3:].isdigit()):
        return f"--parent {parent!r} is not a Synapse id (synNNNNNNNN)."
    return None


def ledger_guard(rows, eval_id, key):
    """Pure core, no I/O. Refuse if the ledger already holds ANY row for this TEST eval_id: under
    TOTAL=1 the attempt is GONE -- investigate, never retry; there is no resubmit flag. A malformed
    ledger (not a list of objects) RAISES ValueError (90f9338). Inert against VAL rows by
    construction: 96195xx ids never equal a 96200xx id."""
    if not isinstance(rows, list):
        raise ValueError(f"ledger rows must be a list, got {type(rows).__name__} -- refusing to proceed "
                         f"blind: it is the only local record of consumed attempts.")
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"ledger row is not an object: {row!r} -- refusing to proceed blind.")
        if str(row.get("eval_id")) == str(eval_id):
            if row.get("state") == "SUBMIT_ATTEMPTED":
                return (f"the ledger holds a SUBMIT_ATTEMPTED intent row for TEST evaluation {eval_id} (row "
                        f"{key!r}): {row.get('sif')!r}, entity {row.get('entity_id')!r} at "
                        f"{row.get('attempted_utc')!r}, with NO submission id. A submit call was STARTED and "
                        f"its outcome was never recorded, so the TOTAL=1 attempt may already be CONSUMED. "
                        f"Confirm server-side (getSubmissionBundles(myOwn=True) on evaluation {eval_id}) "
                        f"BEFORE anything else; never retry blind.")
            return (f"the ledger already holds a row for TEST evaluation {eval_id} (row {key!r}): "
                    f"submission {row.get('submission_id')!r}, {row.get('sif')!r} at "
                    f"{row.get('submitted_utc')!r} -- the TEST attempt is GONE (TOTAL=1); investigate, "
                    f"never retry. There is no resubmit flag in this driver.")
    return None


def manifest_guard(manifest, key, sif_name):
    """Pure core, no I/O. Refuse unless the committed lineup manifest is FROZEN and its row for `key` binds
    the same queue and names exactly the artifact this command would upload. Scope: the manifest's INTERNAL
    consistency and its agreement with the evidence is the freeze gate's job (F1..F21, including F18's
    content hash); this guard only refuses the two shapes the gate cannot see from here -- an upload against
    a manifest that was never frozen, and an upload of an artifact the frozen manifest does not name."""
    if not isinstance(manifest, dict):
        return (f"the lineup manifest is not a JSON object (got {type(manifest).__name__}) -- refusing to "
                f"read a freeze out of a malformed document.")
    state = manifest.get("state")
    if state != "FROZEN":
        return (f"the lineup manifest state is {state!r}, not 'FROZEN' -- freeze it first "
                f"(cluster/test_stage/freeze_manifest.py --freeze, runbook step 3). A DRAFT manifest is not "
                f"a frozen lineup, and TOTAL=1 leaves no way to undo an upload made against one.")
    rows = manifest.get("rows")
    if not isinstance(rows, list):
        return "the lineup manifest has no `rows` list -- refusing to proceed blind."
    row = None
    for r in rows:
        if isinstance(r, dict) and r.get("submit_key") == key:
            if row is not None:
                return f"the lineup manifest has MORE THAN ONE row with submit_key {key!r} -- ambiguous; STOP."
            row = r
    if row is None:
        return (f"the lineup manifest has no row with submit_key {key!r} -- this queue is not part of the "
                f"frozen lineup. Nothing submitted.")
    if _field(row.get("decision"), "state") != "DECIDED":
        return (f"the lineup manifest row {key!r} has decision.state "
                f"{_field(row.get('decision'), 'state')!r}, not 'DECIDED' -- an unresolved row is never "
                f"shippable (the freeze gate's F1 says the same thing).")
    named = _field(row.get("decision"), "artifact")
    if named != sif_name:
        return (f"the lineup manifest row {key!r} names {named!r} but this command would upload {sif_name!r} "
                f"-- the frozen lineup and the driver disagree about the artifact. STOP; nothing submitted.")
    pinned = _pinned_id_for_key(key)
    if str(row.get("eval_id")) != str(pinned):
        return (f"the lineup manifest row {key!r} binds evaluation {row.get('eval_id')!r} but the driver pins "
                f"{pinned} -- wrong queue. Nothing submitted.")
    return None


def record_guard(execute, record_abs, ledger_abs, record_exists):
    """Pure core, no I/O (the caller resolves both paths and asks the filesystem once). Under the execute
    flag, --record must be the SHARED ledger and that file must already exist.

    Why: --record takes an arbitrary path and a MISSING file is otherwise treated as an EMPTY ledger
    (`rows = []`, then a cheerful `ledger : <path> (0 rows)`), which removes ledger_guard and filter_todo
    from the irreversible path entirely. The 2026-08-15 rehearsal exercises exactly that shape
    (`--record /tmp/ledger_neg_20260815.json`, NEG 7), so a copy-pasted rehearsal command, a typo, or a
    wrong CWD (LEDGER_DEFAULT is CWD-relative) would arm a TOTAL=1 upload with no local double-submit
    guard at all -- leaving only server-side `isQuotaFilled` and a caller-scoped `own_count` whose
    behaviour for a TEAM submission is not established anywhere in our evidence. An absent ledger is not
    evidence that no attempt was consumed (90f9338). Dry runs are unaffected: they may use any path."""
    if not execute:
        return None
    if record_abs != ledger_abs:
        return (f"the execute flag only accepts the shared ledger {ledger_abs} (got {record_abs}) -- an "
                f"alternate --record path would hide a consumed TOTAL=1 attempt from ledger_guard and "
                f"filter_todo. Re-run from the repo root without --record.")
    if not record_exists:
        return (f"the submission record {record_abs} does not exist -- refusing to proceed blind: an absent "
                f"ledger is NOT evidence that no attempt was consumed, and a missing file would silently "
                f"read as an empty ledger. Check the CWD (the default path is CWD-relative) and the file.")
    return None


def filter_todo(queues, only, execute, ledger_rows):
    """Pure core, no I/O. The step-8 todo filter: (todo, consumed_lines, refusal). A row whose TEST
    eval_id already appears in the ledger is REFUSED under --only or the execute flag and DROPPED
    with a CONSUMED line in the bare all-six dry run. Keys are matched against `queues`."""
    valid = [q[0] for q in queues]
    if only is not None and only not in valid:
        return [], [], f"--only {only!r} matched nothing; valid keys: {' '.join(valid)}"
    todo = [q for q in queues if only is None or q[0] == only]
    kept, consumed = [], []
    for q in todo:
        objection = ledger_guard(ledger_rows, q[1], q[0])
        if objection is None:
            kept.append(q)
            continue
        if only is not None or execute:
            return [], [], objection
        sid = None
        for row in ledger_rows:
            if str(row.get("eval_id")) == str(q[1]):
                sid = row.get("submission_id")
                break
        consumed.append(f"CONSUMED {q[0].upper()}: queue {q[1]} already has submission {sid} — TEST attempt "
                        f"is GONE (TOTAL=1); investigate, never retry")
    return kept, consumed, None


def check_table_coherence(queues, pins, open_ids, val_ids):
    """Pure core, no I/O. The g13 coherence rule over the tables (or copies of them): six rows, the
    exact id set and key order, pins covering exactly the ids, each pin carrying (Method Track) and
    its own row's task token, Open ids exact and disjoint from the pins, VAL ids exactly the 13
    strings. Returns a reason or None."""
    want_ids = {"9620035", "9620036", "9620038", "9620040", "9620042", "9620044"}
    want_keys = ["t2_test", "t67_test", "t1_test", "t3_test", "t5_test", "t4_test"]
    if len(queues) != 6:
        return f"TEST_QUEUES has {len(queues)} rows, expected 6"
    for q in queues:
        if not (isinstance(q, (tuple, list)) and len(q) == 4):
            return f"TEST_QUEUES row is not a 4-tuple: {q!r}"
        if not isinstance(q[1], str):
            return f"eval id must be a string: {q!r}"
        if q[2] is not None and not isinstance(q[2], str):
            return f"sif_name must be None or a string: {q!r}"
    if [q[0] for q in queues] != want_keys:
        return f"TEST_QUEUES keys/order {[q[0] for q in queues]!r} != {want_keys!r}"
    if {q[1] for q in queues} != want_ids:
        return f"TEST_QUEUES ids {sorted(q[1] for q in queues)!r} != {sorted(want_ids)!r}"
    # The T4 row's STATE rule. It stays LAST (already implied by want_keys; restated so a refusal names
    # it), and its sif_name is EITHER None -- still UNRESOLVED, the owner's 2026-08-12 deferral -- OR one
    # of the six T4_ALLOWED names, which is what the runbook's step-2b DATA-ONLY close writes. Asserting
    # "still None" here would BRICK THE DRIVER FOR ALL SIX QUEUES the moment the documented close is
    # applied, because main() re-runs the whole suite on every real invocation and exits 1 on any failure
    # (a T2 upload would die on a T4 assertion). The state itself is enforced where it belongs: the freeze
    # gate's F1 refuses an UNRESOLVED manifest row and F20 refuses manifest<=>driver incoherence.
    t4 = queues[-1]
    if t4[0] != "t4_test":
        return f"last TEST_QUEUES row is {t4[0]!r}, not 't4_test' -- the T4 row must stay LAST"
    if t4[2] is not None:
        if t4[2] == "task4_ens5.sif":
            return ("TEST_QUEUES t4_test names task4_ens5.sif -- PERMANENTLY EXCLUDED (G-timing FAIL "
                    "136.914 s vs the 120 s/case budget); it is not in T4_ALLOWED and never may be")
        if t4[2] not in T4_ALLOWED:
            return (f"TEST_QUEUES t4_test names {t4[2]!r}, which is neither None nor a member of "
                    f"T4_ALLOWED {T4_ALLOWED!r} -- the step-2b close may only name one of those six")
    if set(pins) != want_ids:
        return f"TEST_QUEUE_NAME_PIN ids {sorted(pins)!r} != {sorted(want_ids)!r}"
    for q in queues:
        pin = pins[q[1]]
        token = TASK_TOKEN_BY_KEY.get(q[0])
        if token is None:
            return f"no task token for key {q[0]!r}"
        if METHOD_TRACK_LITERAL not in pin:
            return f"pin for {q[1]} lacks {METHOD_TRACK_LITERAL!r}: {pin!r}"
        if token not in pin:
            return f"pin for {q[1]} (row {q[0]!r}) lacks its task token {token!r}: {pin!r} -- swapped pins?"
        if q[0] != "t67_test" and "Task 6" in pin:
            return f"pin for {q[1]} (row {q[0]!r}) carries the T6/7 token: {pin!r} -- swapped pins?"
    if set(open_ids) != {"9620034", "9620037", "9620039", "9620041", "9620043", "9620045"}:
        return f"TEST_OPEN_IDS is {sorted(open_ids)!r}, not the six Open ids"
    if set(open_ids) & set(pins):
        return "TEST_OPEN_IDS overlaps the pinned ids"
    if set(val_ids) != {"9619542", "9619543", "9619544", "9619545", "9619546", "9619547", "9619548",
                        "9619549", "9619550", "9619551", "9619552", "9619553", "9619554"}:
        return f"VAL_STAGE_EVAL_IDS is {sorted(val_ids)!r}, not the 13 strings 9619542..9619554"
    if set(val_ids) & (set(pins) | set(open_ids)):
        return "VAL_STAGE_EVAL_IDS overlaps a TEST id"
    return None


# ---------------------------------------------------------------------------------------------
# argparse
# ---------------------------------------------------------------------------------------------

def build_argparser():
    keys = "|".join(q[0] for q in TEST_QUEUES)
    ap = argparse.ArgumentParser(
        description=("FOMO26 TEST-stage submission driver: six Methods TEST queues, TOTAL=1 each; "
                     "dry run by default; refuses every VAL and Open-track id, always."))
    ap.add_argument("--parent", default=PARENT_PROJECT_DEFAULT,
                    help="synId of a Synapse PROJECT WE OWN, to upload the .sif into "
                         "(default %(default)s; the organizers' syn72120565 is refused)")
    ap.add_argument("--only", default=None,
                    help="submit just one queue: " + keys + " (mandatory with the execute flag)")
    ap.add_argument("--execute", action="store_true",
                    help="ACTUALLY SUBMIT -- one queue per command; requires --only and --expect-eval-id. "
                         "Without this the script is a dry run.")
    ap.add_argument("--expect-eval-id", default=None,
                    help="refuse unless the targeted row resolves to exactly this evaluation id (one of "
                         "the six pinned Methods TEST ids). REQUIRED with the execute flag; optional in a "
                         "dry run.")
    ap.add_argument("--expect-name-substrings", nargs="*", default=None,
                    help="refuse unless the resolved evaluation NAME contains every one of these literals "
                         "(e.g. 'Stage TEST' 'Task 3' '(Method Track)').")
    ap.add_argument("--record", default=LEDGER_DEFAULT,
                    help="the shared submission ledger (default %(default)s)")
    ap.add_argument("--manifest", default=MANIFEST_DEFAULT,
                    help="the committed lineup manifest (default %(default)s); read ONLY on the execute path, "
                         "which refuses unless it is FROZEN and its row names this exact artifact")
    ap.add_argument("--selftest", action="store_true",
                    help="Run the local self-checks (no network, no synapseclient, no cluster) and exit.")
    ap.add_argument("--now-utc", default=None,
                    help="testing only: an ISO instant overriding the clock for the deadline/window guards "
                         "in a dry run or selftest; refused together with the execute flag.")
    return ap


# ---------------------------------------------------------------------------------------------
# --selftest: OBSERVE every guard fire and one consistent fixture pass. Mac-runnable, stdlib only.
# Output contract: case lines "[selftest] <group>_<name>: PASS|FAIL",
# terminal "SELFTEST OK n/n" / "SELFTEST FAILED n/n", exit 0 only if all pass. Case names carry a
# group tag g01..g22 and never the token REFUSING. Cases that probe this file's OWN source build
# their needles by concatenation so a probe never plants the constant it hunts.
# ---------------------------------------------------------------------------------------------

# The verbatim round/list envelope for 9620035 (2026-08-15T15:19:55Z), character for character.
_VERBATIM_ROUND_ENVELOPE_9620035 = (
    '{"page":[{"id":"577","evaluationId":"9620035","roundStart":"2026-08-09T22:00:00.000Z",'
    '"roundEnd":"2026-08-31T06:59:00.000Z","limits":[{"limitType":"TOTAL","maximumSubmissions":1}]}]}'
)


def _parse_exit_code(argv):
    """argparse's SystemExit code for argv (stderr silenced), or None if it parsed."""
    saved = sys.stderr
    sink = open(os.devnull, "w")
    try:
        sys.stderr = sink
        try:
            build_argparser().parse_args(argv)
            return None
        except SystemExit as exc:
            return exc.code
    finally:
        sys.stderr = saved
        sink.close()


def _raises_value_error(fn):
    try:
        fn()
    except ValueError:
        return True
    return False


def _module_ast_and_source(path):
    with open(path, encoding="utf-8") as fh:
        src = fh.read()
    return src, ast.parse(src)


def _top_level_assign(tree, name):
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == name:
                    return node
    return None


def _top_level_funcdef(tree, name):
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    return None


def _dedent_block(text):
    lines = text.splitlines()
    indents = [len(l) - len(l.lstrip()) for l in lines if l.strip()]
    cut = min(indents) if indents else 0
    return "\n".join(l[cut:] if len(l) >= cut else l for l in lines)


def run_selftest(verbose=True):
    results = []

    def check(name, cond):
        ok = bool(cond)
        results.append((name, ok))
        if verbose or not ok:
            print(f"[selftest] {name}: {'PASS' if ok else 'FAIL'}")

    def refuses(msg, *needles):
        return bool(msg) and all(n in msg for n in needles)

    here = os.path.abspath(__file__)
    src, tree = _module_ast_and_source(here)
    live_names = {eid: TEST_STAGE_LITERAL + " - " + pin for eid, pin in TEST_QUEUE_NAME_PIN.items()}
    ens5 = list(FORBIDDEN_SHA256)[0]
    now_ok = parse_utc("2026-08-16T00:00:00Z")
    envelope = json.loads(_VERBATIM_ROUND_ENVELOPE_9620035)
    elig_ok = {"isEligible": True, "isRegistered": True, "isQuotaFilled": False}
    clean_argv = ["--parent", "syn76570206", "--only", "t2_test", "--expect-eval-id", "9620036"]

    def envelope_for(eid, **over):
        env = json.loads(_VERBATIM_ROUND_ENVELOPE_9620035)
        env["page"][0]["evaluationId"] = str(eid)
        env["page"][0].update(over)
        return env

    def mutate_row(queues, key, new_eval_id):
        return [(k, new_eval_id if k == key else e, s, l) for (k, e, s, l) in queues]

    # ---- g01 scan_argv_and_queues -----------------------------------------------------------
    check("g01_val_id_in_argv_expect_eval_id_refused",
          refuses(scan_argv_and_queues(["--expect-eval-id", "9619548"], TEST_QUEUES), "9619548", "VALIDATION"))
    check("g01_val_id_as_substring_of_argv_token_refused",
          refuses(scan_argv_and_queues(["--only", "t4", "x9619554y"], TEST_QUEUES), "9619554"))
    check("g01_open_test_id_in_argv_refused",
          refuses(scan_argv_and_queues(["9620034"], TEST_QUEUES), "9620034", "OPEN-track"))
    check("g01_val_id_in_queues_row_refused",
          refuses(scan_argv_and_queues(clean_argv, mutate_row(TEST_QUEUES, "t2_test", "9619544")), "9619544", "row"))
    check("g01_open_test_id_in_queues_row_refused",
          refuses(scan_argv_and_queues(clean_argv, mutate_row(TEST_QUEUES, "t1_test", "9620034")), "9620034", "row"))
    check("g01_clean_argv_and_real_queues_pass",
          scan_argv_and_queues(clean_argv, TEST_QUEUES) is None)

    # ---- g02 stage_name_guard -----------------------------------------------------------------
    check("g02_name_lacking_stage_test_literal_refused",
          refuses(stage_name_guard("9620036", "[Stage: VAL] FOMO26 Task 2 Meningioma Segmentation (Method Track)"),
                  "Stage TEST"))
    check("g02_open_track_name_refused",
          refuses(stage_name_guard("9620034", TEST_STAGE_LITERAL + " - FOMO26 Task 1 (Open Track) Infarct Detection"),
                  "Open"))
    check("g02_name_lacking_method_track_refused",
          refuses(stage_name_guard("9620035", TEST_STAGE_LITERAL + " - FOMO26 Task 1 Infarct Detection"),
                  METHOD_TRACK_LITERAL))
    check("g02_name_changed_pin_absent_refused",
          refuses(stage_name_guard("9620035", TEST_STAGE_LITERAL + " - FOMO26 Task 9 (Method Track) Infarct Detection"),
                  "name changed"))
    check("g02_unpinned_eval_id_refused",
          refuses(stage_name_guard("9629999", live_names["9620035"]), "no pinned name"))
    check("g02_val_tag_inside_test_looking_name_refused",
          refuses(stage_name_guard("9620035", live_names["9620035"] + " [Stage: VAL]"), VAL_STAGE_TAG))
    for eid in sorted(live_names):
        check(f"g02_live_name_{eid}_passes", stage_name_guard(eid, live_names[eid]) is None)

    # ---- g03 expect_guard ---------------------------------------------------------------------
    n2 = live_names["9620036"]
    check("g03_resolved_id_differs_from_pinned_refused_without_expectation",
          refuses(expect_guard("t2_test", "9620035", None, (), n2), "pinned"))
    check("g03_expect_eval_id_mismatch_refused",
          refuses(expect_guard("t2_test", "9620036", "9620035", (), n2), "--expect-eval-id"))
    check("g03_no_expectation_skips_only_that_subcheck",
          expect_guard("t2_test", "9620036", None, ("Task 2",), n2) is None)
    check("g03_expected_substring_absent_refused",
          refuses(expect_guard("t2_test", "9620036", "9620036", ("Task 9",), n2), "Task 9"))
    check("g03_matching_passes",
          expect_guard("t2_test", "9620036", "9620036", ("Stage TEST", "Task 2", "(Method Track)"), n2) is None)
    check("g03_unknown_key_refused",
          refuses(expect_guard("t9_test", "9620036", None, (), n2), "t9_test"))

    # ---- g04 team_guard -----------------------------------------------------------------------
    check("g04_wrong_team_name_refused",
          refuses(team_guard({"id": "3591694", "name": "NotFariaTeam"}, True), "FariaTeam"))
    check("g04_wrong_team_id_refused",
          refuses(team_guard({"id": "1", "name": "FariaTeam"}, True), "3591694"))
    check("g04_membership_lookup_failed_refused",
          refuses(team_guard({"id": "3591694", "name": "FariaTeam"}, False), "member"))
    check("g04_correct_team_dict_passes",
          team_guard({"id": "3591694", "name": "FariaTeam"}, True) is None)

    class _TeamObj:
        id = "3591694"
        name = "FariaTeam"
    check("g04_correct_team_object_passes", team_guard(_TeamObj(), True) is None)

    # ---- g05 quota_guard ----------------------------------------------------------------------
    check("g05_bare_list_raises",
          _raises_value_error(lambda: quota_guard(envelope["page"], elig_ok, 0, now_ok, "9620035")))
    check("g05_missing_page_raises",
          _raises_value_error(lambda: quota_guard({"rounds": envelope["page"]}, elig_ok, 0, now_ok, "9620035")))
    check("g05_empty_page_raises",
          _raises_value_error(lambda: quota_guard({"page": []}, elig_ok, 0, now_ok, "9620035")))
    for missing in ("roundStart", "roundEnd", "limits", "evaluationId"):
        env = json.loads(_VERBATIM_ROUND_ENVELOPE_9620035)
        del env["page"][0][missing]
        check(f"g05_round_missing_{missing}_raises",
              _raises_value_error(lambda env=env: quota_guard(env, elig_ok, 0, now_ok, "9620035")))
    # the specific hole WR-12 names: an OMITTED evaluationId must not be read as agreement about the queue
    _no_eid = json.loads(_VERBATIM_ROUND_ENVELOPE_9620035)
    del _no_eid["page"][0]["evaluationId"]
    check("g05_omitted_evaluationId_is_not_agreement_it_raises",
          _raises_value_error(lambda: quota_guard(_no_eid, elig_ok, 0, now_ok, "9620036")))
    check("g05_not_eligible_refused",
          refuses(quota_guard(envelope, dict(elig_ok, isEligible=False), 0, now_ok, "9620035"), "isEligible"))
    check("g05_not_registered_refused",
          refuses(quota_guard(envelope, dict(elig_ok, isRegistered=False), 0, now_ok, "9620035"), "isRegistered"))
    check("g05_quota_filled_refused",
          refuses(quota_guard(envelope, dict(elig_ok, isQuotaFilled=True), 0, now_ok, "9620035"), "isQuotaFilled"))
    two = {"page": [envelope["page"][0], dict(envelope["page"][0], id="578")]}
    check("g05_two_rounds_refused",
          refuses(quota_guard(two, elig_ok, 0, now_ok, "9620035"), "expected exactly 1"))
    check("g05_now_before_roundStart_refused",
          refuses(quota_guard(envelope, elig_ok, 0, parse_utc("2026-08-01T00:00:00Z"), "9620035"), "before roundStart"))
    check("g05_now_after_roundEnd_refused",
          refuses(quota_guard(envelope, elig_ok, 0, parse_utc("2026-09-01T00:00:00Z"), "9620035"), "after roundEnd"))
    check("g05_limits_changed_refused",
          refuses(quota_guard(envelope_for("9620035", limits=[{"limitType": "TOTAL", "maximumSubmissions": 3}]),
                              elig_ok, 0, now_ok, "9620035"), "quota changed"))
    check("g05_own_count_nonzero_refused",
          refuses(quota_guard(envelope, elig_ok, 1, now_ok, "9620035"), "already"))
    check("g05_own_count_missing_raises",
          _raises_value_error(lambda: quota_guard(envelope, elig_ok, None, now_ok, "9620035")))
    check("g05_mismatched_evaluationId_refused",
          refuses(quota_guard(envelope, elig_ok, 0, now_ok, "9620036"), "mismatched"))
    check("g05_verbatim_9620035_envelope_all_good_passes",
          quota_guard(json.loads(_VERBATIM_ROUND_ENVELOPE_9620035), elig_ok, 0, now_ok, "9620035") is None)

    # ---- g06 deadline_guard -------------------------------------------------------------------
    check("g06_now_after_deadline_refused",
          refuses(deadline_guard(parse_utc("2026-08-31T07:00:00Z")), DEADLINE_TEST_UTC))
    # 9620036's server window is still open at this instant; the project never relies on the outlier.
    check("g06_outlier_window_does_not_extend_deadline",
          refuses(deadline_guard(parse_utc("2026-09-01T00:00:00Z")), DEADLINE_TEST_UTC))
    check("g06_now_before_deadline_passes", deadline_guard(now_ok) is None)
    check("g06_parse_utc_accepts_fractional_seconds_and_Z",
          parse_utc("2026-08-09T22:00:00.000Z") == parse_utc("2026-08-09T22:00:00+00:00"))

    # ---- g07 artifact_guard -------------------------------------------------------------------
    m = artifact_guard("t4_test", None)
    check("g07_t4_unresolved_names_key_and_verbatim_deferral",
          refuses(m, "t4_test", "先别定，把这一行留到清单冻结前再说"))
    check("g07_t4_unresolved_names_kfold3_as_presumptive_default_not_task4",
          refuses(m, "presumptive default = task4_kfold3.sif") and "presumptive default = task4.sif" not in m)
    check("g07_t4_unresolved_names_r2_and_both_docs",
          refuses(m, "R2", "docs/t4_kfold5_mirror_val_decision_20260815.md",
                  "docs/t4_methods_val_attempt3_decision_20260815.md"))
    check("g07_t4_unresolved_names_close_by_and_runbook_step",
          refuses(m, "close by 2026-08-25", "runbook step 2b"))
    check("g07_t4_unresolved_never_cites_the_dead_band_c_doc",
          "t4_test_ship_decision_20260809" not in m)
    check("g07_t4_ens5_not_allowed_refused",
          refuses(artifact_guard("t4_test", "task4_ens5.sif"), "T4_ALLOWED"))
    check("g07_t4_unknown_name_refused",
          refuses(artifact_guard("t4_test", "task4_new.sif"), "T4_ALLOWED"))
    check("g07_t4_kfold3_passes", artifact_guard("t4_test", "task4_kfold3.sif") is None)
    check("g07_every_t4_allowed_name_passes",
          all(artifact_guard("t4_test", n) is None for n in T4_ALLOWED))
    check("g07_t1_ensD_passes", artifact_guard("t1_test", "task1_ensD.sif") is None)
    check("g07_unpinned_name_refused",
          refuses(artifact_guard("t1_test", "task_unknown.sif"), "no pin"))
    check("g07_cross_task_artifact_refused",
          refuses(artifact_guard("t1_test", "task3_geo.sif"), "task1"))
    check("g07_non_t4_none_refused",
          refuses(artifact_guard("t1_test", None), "None"))

    # ---- g08 digest_guard ---------------------------------------------------------------------
    check("g08_ens5_bytes_under_ens3_filename_refused_naming_ens5",
          refuses(digest_guard("task4_ens3.sif", ens5), "task4_ens5.sif", "136.91"))
    check("g08_forbidden_checked_before_pin_lookup",
          refuses(digest_guard("task4_ens3.sif", ens5, artifacts={"task4_ens3.sif": ("/x", ens5)}), "task4_ens5.sif"))
    check("g08_forbidden_under_its_own_name_refused",
          refuses(digest_guard("task4_ens5.sif", ens5), "task4_ens5.sif", "FORBIDDEN"))
    check("g08_mismatch_refused",
          refuses(digest_guard("task1_ensD.sif", "0" * 64), "mismatch"))
    check("g08_unpinned_refused",
          refuses(digest_guard("task_unknown.sif", "0" * 64), "no pinned"))
    check("g08_real_pin_passes",
          digest_guard("task1_ensD.sif", TEST_ARTIFACTS["task1_ensD.sif"][1]) is None)
    check("g08_uppercase_digest_normalised",
          digest_guard("task1_ensD.sif", TEST_ARTIFACTS["task1_ensD.sif"][1].upper()) is None)

    # ---- g09 execute_flags_guard --------------------------------------------------------------
    check("g09_execute_without_only_refused",
          refuses(execute_flags_guard(True, None, None, TEST_QUEUES), "--only"))
    check("g09_execute_without_expect_eval_id_refused",
          refuses(execute_flags_guard(True, "t2_test", None, TEST_QUEUES), "--expect-eval-id"))
    check("g09_execute_with_wrong_id_for_key_refused",
          refuses(execute_flags_guard(True, "t2_test", "9620035", TEST_QUEUES), "pinned"))
    check("g09_execute_with_clock_override_refused",
          refuses(execute_flags_guard(True, "t2_test", "9620036", TEST_QUEUES, "2026-08-16T00:00:00Z"), "--now-utc"))
    check("g09_execute_with_unknown_key_refused",
          refuses(execute_flags_guard(True, "t9_test", "9620036", TEST_QUEUES), "t9_test"))
    check("g09_execute_only_plus_matching_expect_passes",
          execute_flags_guard(True, "t2_test", "9620036", TEST_QUEUES) is None)
    check("g09_dry_run_passes", execute_flags_guard(False, None, None, TEST_QUEUES) is None)
    check("g09_dry_run_may_override_clock",
          execute_flags_guard(False, None, None, TEST_QUEUES, "2026-08-16T00:00:00Z") is None)

    # ---- g10 parent_guard ---------------------------------------------------------------------
    check("g10_organizers_project_refused", refuses(parent_guard("syn72120565"), "organizers"))
    check("g10_non_synid_refused", refuses(parent_guard("not-a-synid"), "not a Synapse id"))
    check("g10_our_project_passes", parent_guard("syn76570206") is None)

    # ---- g11 ledger_guard ---------------------------------------------------------------------
    val_rows = [{"task": "t2", "eval_id": "9619544", "submission_id": "9774982", "sif": "task2_armB.sif"},
                {"task": "t4", "eval_id": "9619548", "submission_id": "9775957", "sif": "task4_kfold5_mirror.sif"}]
    test_row = {"task": "t2_test", "eval_id": "9620036", "submission_id": "9999999", "sif": "task2_armB.sif",
                "submitted_utc": "2026-08-20T00:00:00+00:00", "stage": "TEST"}
    check("g11_existing_test_row_refused_attempt_gone",
          refuses(ledger_guard(val_rows + [test_row], "9620036", "t2_test"), "attempt is GONE", "never retry"))
    check("g11_val_only_rows_pass", ledger_guard(val_rows, "9620036", "t2_test") is None)
    check("g11_empty_ledger_passes", ledger_guard([], "9620036", "t2_test") is None)
    check("g11_malformed_ledger_raises",
          _raises_value_error(lambda: ledger_guard({"eval_id": "9620036"}, "9620036", "t2_test")))
    check("g11_non_object_row_raises",
          _raises_value_error(lambda: ledger_guard(["9620036"], "9620036", "t2_test")))

    # ---- g24 manifest_guard: the execute path must be backed by a FROZEN row naming this artifact ----
    def _manifest(state="FROZEN", key="t2_test", eval_id="9620036", art="task2_armB.sif", row_state="DECIDED", extra=()):
        rows = [{"submit_key": key, "eval_id": eval_id,
                 "decision": {"state": row_state, "artifact": art}}]
        rows.extend(extra)
        return {"state": state, "rows": rows}

    check("g24_draft_manifest_refused_naming_the_freeze_step",
          refuses(manifest_guard(_manifest(state="DRAFT"), "t2_test", "task2_armB.sif"), "'DRAFT'", "freeze_manifest.py"))
    check("g24_missing_row_for_the_key_refused",
          refuses(manifest_guard(_manifest(key="t3_test", eval_id="9620038", art="task3_geo.sif"), "t2_test", "task2_armB.sif"), "no row"))
    check("g24_row_naming_a_different_artifact_refused",
          refuses(manifest_guard(_manifest(art="task4_kfold3.sif"), "t2_test", "task2_armB.sif"), "disagree"))
    check("g24_unresolved_row_refused",
          refuses(manifest_guard(_manifest(row_state="UNRESOLVED", art=None), "t2_test", "task2_armB.sif"), "UNRESOLVED"))
    check("g24_row_bound_to_the_wrong_queue_refused",
          refuses(manifest_guard(_manifest(eval_id="9620040"), "t2_test", "task2_armB.sif"), "wrong queue"))
    check("g24_duplicate_rows_for_one_key_refused",
          refuses(manifest_guard(_manifest(extra=[{"submit_key": "t2_test", "eval_id": "9620036",
                                                   "decision": {"state": "DECIDED", "artifact": "task2_armB.sif"}}]),
                                 "t2_test", "task2_armB.sif"), "MORE THAN ONE"))
    check("g24_non_object_manifest_refused",
          refuses(manifest_guard(["rows"], "t2_test", "task2_armB.sif"), "not a JSON object"))
    check("g24_frozen_row_naming_this_artifact_passes",
          manifest_guard(_manifest(), "t2_test", "task2_armB.sif") is None)
    check("g24_t4_frozen_close_to_kfold3_passes",
          manifest_guard(_manifest(key="t4_test", eval_id="9620040", art="task4_kfold3.sif"),
                         "t4_test", "task4_kfold3.sif") is None)

    # ---- g23 record_guard: the execute path may only use the SHARED ledger, and it must exist ----
    _led = "/repo/cluster/synapse_submissions.json"
    check("g23_execute_with_an_alternate_record_path_refused",
          refuses(record_guard(True, "/tmp/ledger_neg_20260815.json", _led, True), "shared ledger", "TOTAL=1"))
    check("g23_execute_with_a_missing_shared_ledger_refused",
          refuses(record_guard(True, _led, _led, False), "does not exist", "NOT evidence"))
    check("g23_execute_with_the_real_existing_ledger_passes",
          record_guard(True, _led, _led, True) is None)
    check("g23_dry_run_may_use_any_record_path",
          record_guard(False, "/tmp/ledger_neg_20260815.json", _led, False) is None)

    # ---- g12 argparse: undefined flags are rejected (exit 2) ---------------------------------
    check("g12_undefined_resubmit_flag_rejected_exit_2", _parse_exit_code(["--allow-resubmit"]) == 2)
    check("g12_undefined_open_track_flag_rejected_exit_2", _parse_exit_code(["--allow-open-track"]) == 2)
    check("g12_undefined_test_stage_flag_rejected_exit_2", _parse_exit_code(["--allow-test-stage"]) == 2)
    check("g12_undefined_sif_dir_flag_rejected_exit_2", _parse_exit_code(["--sif-dir", "/x"]) == 2)
    parsed = build_argparser().parse_args(["--parent", "syn76570206", "--only", "t2_test"])
    check("g12_dry_run_args_parse_with_execute_false",
          parsed.execute is False and parsed.only == "t2_test" and parsed.parent == "syn76570206")
    check("g12_manifest_defaults_to_the_committed_lineup_manifest",
          parsed.manifest == MANIFEST_DEFAULT and MANIFEST_DEFAULT.endswith("test_lineup_manifest_20260815.json"))

    # ---- g13 table coherence ------------------------------------------------------------------
    check("g13_real_tables_coherent",
          check_table_coherence(TEST_QUEUES, TEST_QUEUE_NAME_PIN, TEST_OPEN_IDS, VAL_STAGE_EVAL_IDS) is None)
    check("g13_six_rows_exact_ids",
          len(TEST_QUEUES) == 6 and {q[1] for q in TEST_QUEUES} == {"9620035", "9620036", "9620038", "9620040", "9620042", "9620044"})
    check("g13_keys_exact_order",
          [q[0] for q in TEST_QUEUES] == ["t2_test", "t67_test", "t1_test", "t3_test", "t5_test", "t4_test"])
    # The T4 row is LAST and its sif_name is None (still UNRESOLVED) OR a legitimate T4_ALLOWED close.
    # This case DELIBERATELY does not assert "still None": the runbook's step-2b DATA-ONLY close writes
    # a T4_ALLOWED name into this row, and main() re-runs this suite on every real invocation -- a
    # state assertion here would make the documented close refuse every one of the six queues.
    check("g13_t4_row_last_and_none_or_allowed",
          TEST_QUEUES[-1][0] == "t4_test"
          and (TEST_QUEUES[-1][2] is None or TEST_QUEUES[-1][2] in T4_ALLOWED))

    def close_t4(queues, name):
        """A COPY of the queue table with the t4_test row closed to `name` (never mutates the real table)."""
        return [(k, e, name if k == "t4_test" else s, l) for (k, e, s, l) in queues]

    def coherent(queues):
        return check_table_coherence(queues, TEST_QUEUE_NAME_PIN, TEST_OPEN_IDS, VAL_STAGE_EVAL_IDS)

    check("g13_t4_row_still_none_passes_coherence",
          coherent(close_t4(TEST_QUEUES, None)) is None)
    check("g13_t4_row_closed_to_every_allowed_name_passes_coherence",
          all(coherent(close_t4(TEST_QUEUES, n)) is None for n in T4_ALLOWED))
    check("g13_t4_row_closed_outside_T4_ALLOWED_refused_in_a_copy",
          refuses(coherent(close_t4(TEST_QUEUES, "task4_new.sif")), "T4_ALLOWED", "task4_new.sif"))
    check("g13_t4_row_closed_to_ens5_refused_in_a_copy_naming_the_timing_fail",
          refuses(coherent(close_t4(TEST_QUEUES, "task4_ens5.sif")), "task4_ens5.sif", "136.914"))
    check("g13_pins_cover_exactly_the_six_ids", set(TEST_QUEUE_NAME_PIN) == {q[1] for q in TEST_QUEUES})
    check("g13_each_pin_has_method_track_and_task_token",
          all(METHOD_TRACK_LITERAL in TEST_QUEUE_NAME_PIN[q[1]] and TASK_TOKEN_BY_KEY[q[0]] in TEST_QUEUE_NAME_PIN[q[1]]
              for q in TEST_QUEUES))
    swapped = dict(TEST_QUEUE_NAME_PIN)
    swapped["9620035"], swapped["9620036"] = swapped["9620036"], swapped["9620035"]
    check("g13_swapped_pins_detected_in_a_copy",
          refuses(check_table_coherence(TEST_QUEUES, swapped, TEST_OPEN_IDS, VAL_STAGE_EVAL_IDS), "swapped pins"))
    check("g13_open_ids_exact_and_disjoint_from_pins",
          TEST_OPEN_IDS == {"9620034", "9620037", "9620039", "9620041", "9620043", "9620045"}
          and not (TEST_OPEN_IDS & set(TEST_QUEUE_NAME_PIN)))
    check("g13_val_ids_exactly_13_strings",
          VAL_STAGE_EVAL_IDS == {str(i) for i in range(9619542, 9619555)})
    check("g13_val_id_9619554_present_and_9619541_absent",
          "9619554" in VAL_STAGE_EVAL_IDS and "9619541" not in VAL_STAGE_EVAL_IDS)
    check("g13_wrong_row_count_detected_in_a_copy",
          refuses(check_table_coherence(TEST_QUEUES[:5], TEST_QUEUE_NAME_PIN, TEST_OPEN_IDS, VAL_STAGE_EVAL_IDS), "rows"))

    # ---- g14 artifact-table coherence ---------------------------------------------------------
    hexdigits = set("0123456789abcdef")
    check("g14_t4_allowed_exact_order",
          list(T4_ALLOWED) == ["task4_kfold3.sif", "task4_geo_mirror.sif", "task4_kfold5_mirror.sif",
                               "task4_geo.sif", "task4_ens3.sif", "task4.sif"])
    check("g14_t4_allowed_all_pinned", all(n in TEST_ARTIFACTS for n in T4_ALLOWED))
    check("g14_artifacts_exactly_11_keys", len(TEST_ARTIFACTS) == 11)
    check("g14_no_task7_no_ens5", "task7.sif" not in TEST_ARTIFACTS and "task4_ens5.sif" not in TEST_ARTIFACTS)
    check("g14_every_digest_64_lowercase_hex",
          all(len(d) == 64 and set(d) <= hexdigits for _, d in TEST_ARTIFACTS.values()))
    check("g14_every_dir_absolute_under_R",
          all(os.path.isabs(p) and p.startswith("/scratch/<cluster-user>/cliu238/fomo26/") for p, _ in TEST_ARTIFACTS.values()))
    check("g14_forbidden_single_hex_key_not_a_pin",
          len(FORBIDDEN_SHA256) == 1 and len(ens5) == 64 and set(ens5) <= hexdigits
          and ens5 not in {d for _, d in TEST_ARTIFACTS.values()})
    check("g14_forbidden_message_names_ens5_and_timing", "task4_ens5.sif" in FORBIDDEN_SHA256[ens5] and "136.91" in FORBIDDEN_SHA256[ens5])
    check("g14_task4_geo_lives_in_geo_build", TEST_ARTIFACTS["task4_geo.sif"][0].endswith("/geo_build"))

    # ---- g15 digest cross-check against the VAL driver's EXPECTED_SHA256 (ast, never import) ---
    sibling = os.path.join(os.path.dirname(here), "submit_to_synapse.py")
    val_pins = None
    if os.path.isfile(sibling):
        _, val_tree = _module_ast_and_source(sibling)
        node = _top_level_assign(val_tree, "EXPECTED_SHA256")
        if node is not None:
            try:
                val_pins = ast.literal_eval(node.value)
            except Exception:
                val_pins = None
    check("g15_sibling_val_driver_present_with_EXPECTED_SHA256", isinstance(val_pins, dict) and len(val_pins) >= 11)
    check("g15_every_test_digest_equals_val_driver_pin_under_same_name",
          isinstance(val_pins, dict) and all(name in val_pins and val_pins[name] == d for name, (_, d) in TEST_ARTIFACTS.items()))
    check("g15_val_driver_also_lacks_ens5_and_task7",
          isinstance(val_pins, dict) and "task4_ens5.sif" not in val_pins and "task7.sif" not in val_pins)

    # ---- g16 call-free literals (ast.literal_eval-able tables) --------------------------------
    for tname in ("TEST_QUEUES", "TEST_QUEUE_NAME_PIN", "TEST_OPEN_IDS", "VAL_STAGE_EVAL_IDS",
                  "TEST_ARTIFACTS", "T4_ALLOWED", "FORBIDDEN_SHA256"):
        node = _top_level_assign(tree, tname)
        ok = node is not None and not any(isinstance(c, ast.Call) for c in ast.walk(node.value))
        if ok:
            try:
                ast.literal_eval(node.value)
            except Exception:
                ok = False
        check(f"g16_{tname}_is_a_call_free_literal", ok)

    # ---- g17 banner/string contract -----------------------------------------------------------
    # (the two mode-banner literals are asserted INSIDE main()'s own source segment by g21, so the
    #  probe cannot satisfy itself by carrying the needle)
    flag = "--" + "execute"
    docnode = None
    if tree.body and isinstance(tree.body[0], ast.Expr) and isinstance(getattr(tree.body[0], "value", None), ast.Constant) \
            and isinstance(tree.body[0].value.value, str):
        docnode = tree.body[0].value
    bad = [n.value for n in ast.walk(tree)
           if isinstance(n, ast.Constant) and isinstance(n.value, str) and n is not docnode
           and flag in n.value and n.value != flag and "ACTUALLY SUBMIT" not in n.value]
    check("g17_no_string_constant_spells_the_execute_flag_except_docstring_option_and_help", not bad)
    check("g17_exactly_one_bare_execute_option_string_constant",
          sum(1 for n in ast.walk(tree) if isinstance(n, ast.Constant) and n.value == flag) == 1)
    check("g17_docstring_never_passed_to_argparse",
          ("description=" + "__doc__") not in src and ("epilog=" + "__doc__") not in src)

    # ---- g18 helper parity with the VAL driver, and the ONE deliberate divergence ------------
    # sha256 is still byte-equal (copied verbatim, never re-typed). _append_record deliberately DIVERGES
    # since 2026-08-15 (WR-02): the VAL version truncates before serialising and leaks its read handle, and
    # the VAL driver is byte-frozen at ffdb21af..5403 so it cannot be fixed from here. The drift-detection
    # value of the old byte-equality case is preserved by PINNING the sha256 of the VAL body instead: if the
    # VAL side ever changes, this case fires and the divergence must be re-reviewed.
    VAL_APPEND_RECORD_BODY_SHA256 = "55e65f98a69ed760890673a20d4ef2c8edd3958aebecbbdc18c1e8aa7f09bbe7"
    parity, val_bodies, my_bodies = {}, {}, {}
    if os.path.isfile(sibling):
        val_src, val_tree = _module_ast_and_source(sibling)
        for fname in ("sha256", "_append_record"):
            mine = _top_level_funcdef(tree, fname)
            theirs = _top_level_funcdef(val_tree, fname)
            if mine is not None and theirs is not None:
                my_bodies[fname] = _dedent_block(ast.get_source_segment(src, mine))
                val_bodies[fname] = _dedent_block(ast.get_source_segment(val_src, theirs))
                parity[fname] = my_bodies[fname] == val_bodies[fname]
    check("g18_sha256_helper_byte_equal_to_val_driver", parity.get("sha256") is True)
    check("g18_val_driver_append_record_body_unchanged_since_the_20260815_baseline",
          "_append_record" in val_bodies
          and hashlib.sha256(val_bodies["_append_record"].encode("utf-8")).hexdigest()
              == VAL_APPEND_RECORD_BODY_SHA256)
    check("g18_append_record_diverges_from_the_val_driver_on_purpose", parity.get("_append_record") is False)
    mine_ar = my_bodies.get("_append_record", "") + _dedent_block(
        ast.get_source_segment(src, _top_level_funcdef(tree, "_write_ledger_rows")) or "")
    truncate_pattern = "open(path, " + '"w"' + ")"
    check("g18_ledger_write_is_atomic_tmp_fsync_replace",
          "os.replace(" in mine_ar and 'tmp = path + ".tmp"' in mine_ar and "os.fsync(" in mine_ar
          and truncate_pattern not in mine_ar)
    check("g18_ledger_read_closes_its_handle",
          "with open(path) as fh" in _dedent_block(ast.get_source_segment(src, _top_level_funcdef(tree, "_read_ledger_rows")) or "")
          and ("json.load(" + "open(") not in src)
    check("g18_divergence_is_documented_in_this_file",
          "DELIBERATE DIVERGENCE" in src and "WR-02" in src)

    # ---- g25 merge_submitted_row: the intent row is REPLACED, never duplicated, and nothing else moves ----
    _intent = {"task": "t2_test", "eval_id": "9620036", "sif": "task2_armB.sif", "submission_id": None,
               "state": "SUBMIT_ATTEMPTED", "stage": "TEST"}
    _done = {"task": "t2_test", "eval_id": "9620036", "sif": "task2_armB.sif", "submission_id": "9999999",
             "state": "SUBMITTED", "stage": "TEST"}
    _val = [{"task": "t2", "eval_id": "9619544", "submission_id": "9774982"}]
    check("g25_intent_row_is_replaced_in_place_not_appended",
          merge_submitted_row(_val + [_intent], _done) == _val + [_done])
    check("g25_no_intent_row_means_plain_append",
          merge_submitted_row(_val, _done) == _val + [_done])
    check("g25_a_DIFFERENT_eval_ids_intent_row_is_left_alone",
          merge_submitted_row(_val + [dict(_intent, eval_id="9620040")], _done)
          == _val + [dict(_intent, eval_id="9620040"), _done])
    check("g25_val_rows_are_never_touched",
          merge_submitted_row(_val + [_intent], _done)[0] is _val[0])
    check("g11_orphaned_intent_row_refused_naming_it_as_possibly_consumed",
          refuses(ledger_guard(val_rows + [_intent], "9620036", "t2_test"),
                  "SUBMIT_ATTEMPTED", "may already be CONSUMED", "never retry blind"))

    # ---- g19 the consistent positive fixture (T4 closed to kfold3 IN THE FIXTURE ONLY) --------
    fixture = [(k, e, "task4_kfold3.sif" if k == "t4_test" else s, l) for (k, e, s, l) in TEST_QUEUES]
    check("g19_fixture_scan_passes", scan_argv_and_queues(clean_argv, fixture) is None)
    check("g19_fixture_stage_names_pass", all(stage_name_guard(e, live_names[e]) is None for _, e, _, _ in fixture))
    check("g19_fixture_expect_passes",
          all(expect_guard(k, e, e, ("Stage TEST", TASK_TOKEN_BY_KEY[k], "(Method Track)"), live_names[e]) is None
              for k, e, _, _ in fixture))
    check("g19_fixture_team_passes", team_guard({"id": "3591694", "name": "FariaTeam"}, True) is None)
    check("g19_fixture_quota_passes_on_all_six",
          all(quota_guard(envelope_for(e), elig_ok, 0, now_ok, e) is None for _, e, _, _ in fixture))
    check("g19_fixture_deadline_passes", deadline_guard(now_ok) is None)
    check("g19_fixture_artifact_passes_on_all_six", all(artifact_guard(k, s) is None for k, _, s, _ in fixture))
    check("g19_fixture_digest_passes_on_all_six",
          all(digest_guard(s, TEST_ARTIFACTS[s][1]) is None for _, _, s, _ in fixture))
    check("g19_fixture_execute_flags_pass",
          execute_flags_guard(True, "t2_test", "9620036", fixture, None) is None)
    check("g19_fixture_parent_passes", parent_guard("syn76570206") is None)
    check("g19_fixture_ledger_passes_on_all_six",
          all(ledger_guard(val_rows, e, k) is None for k, e, _, _ in fixture))
    check("g19_fixture_todo_filter_keeps_all_six",
          filter_todo(fixture, None, False, val_rows)[0] == fixture)

    # ---- g20 the step-8 todo filter over a synthetic ledger (no network) --------------------
    consumed_row = {"task": "t2_test", "eval_id": "9620036", "submission_id": "9999999", "sif": "task2_armB.sif",
                    "stage": "TEST", "driver": "submit_test_stage.py"}
    todo, consumed, refusal = filter_todo(TEST_QUEUES, None, False, val_rows + [consumed_row])
    check("g20_bare_dry_run_drops_consumed_row_with_consumed_line",
          refusal is None and [q[0] for q in todo] == ["t67_test", "t1_test", "t3_test", "t5_test", "t4_test"]
          and len(consumed) == 1 and "CONSUMED T2_TEST" in consumed[0] and "9620036" in consumed[0]
          and "GONE" in consumed[0] and "never retry" in consumed[0])
    check("g20_only_on_consumed_row_refused",
          refuses(filter_todo(TEST_QUEUES, "t2_test", False, val_rows + [consumed_row])[2], "attempt is GONE"))
    check("g20_execute_on_consumed_row_refused",
          refuses(filter_todo(TEST_QUEUES, "t2_test", True, val_rows + [consumed_row])[2], "attempt is GONE"))
    check("g20_only_unknown_key_refused_naming_valid_keys",
          refuses(filter_todo(TEST_QUEUES, "t9_test", False, val_rows)[2], "matched nothing", "t2_test"))
    check("g20_only_valid_key_clean_ledger_yields_one_row",
          filter_todo(TEST_QUEUES, "t3_test", False, val_rows)[0] == [q for q in TEST_QUEUES if q[0] == "t3_test"])
    check("g20_val_rows_never_block_test_rows",
          filter_todo(TEST_QUEUES, None, False, val_rows)[0] == TEST_QUEUES)

    # ---- g21 guard order in main(), asserted from this file's OWN source segment -------------
    main_node = _top_level_funcdef(tree, "main")
    main_src = ast.get_source_segment(src, main_node) if main_node is not None else ""

    def _order(first, second):
        return first in main_src and second in main_src and main_src.index(first) < main_src.index(second)

    check("g21_main_is_the_last_function_definition",
          main_node is not None and [n.name for n in tree.body if isinstance(n, ast.FunctionDef)][-1] == "main")
    check("g21_scan_precedes_argparse", _order("scan_argv_and_queues(", "build_argparser("))
    check("g21_quiet_selftest_precedes_synapseclient_import",
          _order("run_selftest(verbose=False)", "import synapseclient"))
    check("g21_deadline_guard_precedes_synapseclient_import", _order("deadline_guard(", "import synapseclient"))
    check("g21_parent_and_execute_flags_precede_synapseclient_import",
          _order("parent_guard(", "import synapseclient") and _order("execute_flags_guard(", "import synapseclient"))
    check("g21_team_resolved_before_row_loop", _order("getTeam(", "for key, eval_id, sif_name, label in todo:"))
    check("g21_record_guard_precedes_the_ledger_load", _order("record_guard(", "filter_todo("))
    check("g21_manifest_guard_precedes_synapseclient_import", _order("manifest_guard(", "import synapseclient"))
    check("g21_artifact_guard_precedes_path_join", _order("artifact_guard(", "os.path.join("))
    check("g21_digest_guard_precedes_getEvaluation", _order("digest_guard(", "syn.getEvaluation("))
    check("g21_stage_name_guard_precedes_quota_guard", _order("stage_name_guard(", "quota_guard("))
    check("g21_ledger_append_precedes_team_alarm", _order("_append_record(", "ALARM"))
    check("g21_mode_banners_printed_by_main",
          "EXECUTE — UPLOADS ARE IRREVERSIBLE (TOTAL=1)" in main_src and "DRY RUN — nothing will be uploaded" in main_src)
    check("g21_dry_run_action_line_printed_by_main",
          "would upload + submit as team, then append the ledger row" in main_src)
    # the words "entity " / "submission id " belong to the execute path ONLY (an earlier plan asserts
    # their absence from every dry-run log): no string constant reachable before the dry-run
    # `continue` may contain them (f-string pieces included)
    dry_cut = None
    if main_node is not None:
        for node in ast.walk(main_node):
            if isinstance(node, ast.If) and isinstance(node.test, ast.UnaryOp) \
                    and isinstance(node.test.operand, ast.Attribute) and node.test.operand.attr == "execute":
                dry_cut = node.lineno if dry_cut is None else min(dry_cut, node.lineno)
    early = [n.value for n in (ast.walk(main_node) if main_node is not None else [])
             if isinstance(n, ast.Constant) and isinstance(n.value, str) and dry_cut is not None
             and n.lineno < dry_cut and ("entity " in n.value or "submission id " in n.value)]
    check("g21_execute_only_words_absent_before_dry_run_continue", dry_cut is not None and not early)

    # ---- g22 single submit call, team passed as the resolved OBJECT (needles by concatenation) --
    submit_needle = "syn." + "submit("
    name_needle = "team=" + "TEAM_NAME"
    check("g22_single_submit_call_team_by_object",
          src.count(submit_needle) == 1 and name_needle not in src
          and "team=team" in src[src.index(submit_needle):src.index(submit_needle) + 200])

    n_ok = sum(1 for _, p in results if p)
    n = len(results)
    ok = n_ok == n
    run_selftest.last = (n_ok, n)
    if verbose or not ok:
        print(f"SELFTEST OK {n_ok}/{n}" if ok else f"SELFTEST FAILED {n_ok}/{n}")
    return ok


run_selftest.last = (0, 0)


# ---------------------------------------------------------------------------------------------
# main -- MUST stay the LAST function definition in the file (selftest g21 and an earlier plan read
# its source segment). Order is the guarantee: scan -> argparse -> quiet selftest -> parent ->
# execute-flags -> deadline -> login -> team-by-id -> ledger -> per-row guards -> live H2 pre-check
# -> dry-run/execute, with the ledger append BEFORE the team alarm.
# ---------------------------------------------------------------------------------------------

def main():
    # (1) FIRST statement -- mirror image of the VAL driver's _assert_no_test_stage_ids: no VAL id
    # and no Open TEST id anywhere in argv or in TEST_QUEUES. Before argparse. Always on.
    objection = scan_argv_and_queues(sys.argv, TEST_QUEUES)
    if objection:
        sys.exit("REFUSING: " + objection)

    # (2) argparse; explicit --selftest prints the full listing and exits.
    args = build_argparser().parse_args()
    if args.selftest:
        sys.exit(0 if run_selftest() else 1)

    # (3) Defense in depth: never trust a stale prior selftest result
    # (cluster/g5_t4_metric_calibration.py:555-558) -- the quiet suite re-runs on EVERY real
    # invocation; a failing guard suite means the driver itself is not trustworthy.
    if not run_selftest(verbose=False):
        sys.exit(1)
    n_ok, n = run_selftest.last
    print(f"selftest : OK {n_ok}/{n} (defense in depth)")

    # (4) Pure pre-flight, BEFORE any import of synapseclient: parent, execute-flag shape (which
    # refuses --now-utc under the execute flag -- the clock override is a dry-run/selftest hook and
    # nothing else), then the deadline.
    objection = parent_guard(args.parent)
    if objection:
        sys.exit("REFUSING: " + objection)
    objection = execute_flags_guard(args.execute, args.only, args.expect_eval_id, TEST_QUEUES, args.now_utc)
    if objection:
        sys.exit("REFUSING: " + objection)
    if args.now_utc is not None:
        try:
            now = parse_utc(args.now_utc)
        except Exception as exc:
            sys.exit(f"REFUSING: --now-utc {args.now_utc!r} is not an ISO instant: {exc}")
        print(f"clock    : OVERRIDDEN by --now-utc = {now.isoformat()} (dry run / selftest hook only)")
    else:
        now = datetime.now(timezone.utc)
    objection = deadline_guard(now)
    if objection:
        sys.exit("REFUSING: " + objection)

    # (4b) FROZEN-lineup link -- execute path ONLY, still before any network import. Until 2026-08-15 the
    # "manifest state is FROZEN" precondition was enforced only by a human reading a checklist.
    if args.execute:
        manifest_path = os.path.abspath(args.manifest)
        try:
            with open(manifest_path, encoding="utf-8") as fh:
                manifest_doc = json.load(fh)
        except Exception as exc:
            sys.exit(f"REFUSING: cannot read the lineup manifest {manifest_path}: {exc} -- an unreadable "
                     f"manifest is NOT evidence of a frozen lineup. Nothing submitted.")
        row_sif = None
        for q in TEST_QUEUES:
            if q[0] == args.only:
                row_sif = q[2]
        objection = manifest_guard(manifest_doc, args.only, row_sif)
        if objection:
            sys.exit("REFUSING: " + objection)
        print(f"manifest : {manifest_path}  state FROZEN, row {args.only} names {row_sif} ✓")

    mode = "EXECUTE — UPLOADS ARE IRREVERSIBLE (TOTAL=1)" if args.execute else "DRY RUN — nothing will be uploaded"
    print(f"mode     : {mode}")
    print(f"deadline : {DEADLINE_TEST_UTC} (= 2026-08-31 02:59:00 EDT; TOTAL=1 per queue; INVALID-refund at "
          f"TEST is UNKNOWN -- treat every upload as unrecoverable)")
    if not args.execute and args.expect_eval_id is None:
        print("NOTE: DRY RUN without --expect-eval-id -- fine for a look; the execute flag will REQUIRE "
              "--only <key> and --expect-eval-id <that key's pinned id>.")

    # (5) synapseclient is imported LAZILY here (the Mac has none; everything above runs there).
    # The token reaches the process ONLY via the environment -- never on argv, never printed.
    try:
        import synapseclient
    except ImportError as exc:
        sys.exit(f"synapseclient is not importable in this interpreter ({exc}) -- run from the cluster login "
                 f"node under submit_env (cluster/submit_env_setup.sh). Nothing submitted.")
    token = os.environ.get("SYNAPSE_AUTH_TOKEN")
    if not token:
        sys.exit("SYNAPSE_AUTH_TOKEN not set (source the .env first; the token is read from the environment "
                 "only and is never printed or placed on argv)")
    syn = synapseclient.Synapse(silent=True)
    syn.login(authToken=token)
    me = syn.getUserProfile()
    # label deliberately "login" (not "identity"): an earlier plan asserts the words "entity " and
    # "submission id " appear ZERO times in a dry-run log, and "identity :" contains "entity ".
    print(f"login    : {me['userName']} ({me['ownerId']})")

    # (6) parent project must exist and be readable by us
    try:
        parent = syn.get(args.parent, downloadFile=False)
    except Exception as exc:
        sys.exit(f"REFUSING: cannot read --parent {args.parent}: {exc}")
    print(f"parent   : {args.parent}  {getattr(parent, 'name', '?')!r}")

    # (7) team BY ID -- before the loop and therefore before the dry-run `continue`, so a dry run
    # exercises it. If getTeam raises, REFUSE: never degrade to passing a name string.
    try:
        team = syn.getTeam(TEAM_ID)
    except Exception as exc:
        sys.exit(f"REFUSING: syn.getTeam({TEAM_ID!r}) failed: {exc} -- the team must be resolved by id; "
                 f"never submit under a name string.")
    try:
        syn.restGET(f"/team/{TEAM_ID}/member/{me['ownerId']}")
        member_ok = True
    except Exception:
        member_ok = False
    objection = team_guard(team, member_ok)
    if objection:
        sys.exit("REFUSING: " + objection)
    print(f"team     : {TEAM_NAME} ({TEAM_ID}) resolved-by-id ✓")

    # (8) ledger -- the only local record of consumed attempts. SHARED with the VAL driver and inert
    # against its rows by construction: the filter keys on eval_id, so 96195xx VAL rows can never
    # block a 96200xx TEST row. A TEST row already present is REFUSED under --only / the execute
    # flag and dropped with a CONSUMED line in the bare all-six dry run -- there is NO override.
    record_path = os.path.abspath(args.record)
    objection = record_guard(args.execute, record_path, os.path.abspath(LEDGER_DEFAULT),
                             os.path.exists(record_path))
    if objection:
        sys.exit("REFUSING: " + objection)
    rows = []
    if os.path.exists(record_path):
        try:
            with open(record_path) as fh:
                rows = json.load(fh)
        except Exception as exc:
            sys.exit(f"cannot read the submission record {record_path}: {exc}\n"
                     f"Refusing to proceed blind: it is the only local record of consumed attempts.")
    if not isinstance(rows, list):
        sys.exit(f"REFUSING: the submission record {record_path} is not a JSON list -- refusing to proceed "
                 f"blind: it is the only local record of consumed attempts.")
    todo, consumed, objection = filter_todo(TEST_QUEUES, args.only, args.execute, rows)
    if objection:
        sys.exit("REFUSING: " + objection)
    for line in consumed:
        print(line)
    if not todo:
        sys.exit("Nothing to do: every requested queue already has a recorded TEST submission.")
    print(f"ledger   : {record_path} ({len(rows)} rows)")
    print()

    # (9) per row, in the guaranteed order; every objection is a sys.exit("REFUSING: ...")
    results = []
    for key, eval_id, sif_name, label in todo:
        # (a) artifact -- BEFORE any path join (which would TypeError on None)
        objection = artifact_guard(key, sif_name)
        if objection:
            sys.exit("REFUSING: " + objection)
        # (b) pinned location; the file must exist
        abs_dir, pinned = TEST_ARTIFACTS[sif_name]
        sif = os.path.join(abs_dir, sif_name)
        if not os.path.isfile(sif):
            sys.exit(f"REFUSING: missing container: {sif} (TEST_ARTIFACTS pins this exact path)")
        # (c) row header, queue id (the name comes after resolution), file
        size_gb = os.path.getsize(sif) / 1e9
        print(f"--- {key.upper()} {label}")
        print(f"    queue  : {eval_id}")
        print(f"    file   : {sif}  ({size_gb:.2f} GB)")
        # (d) digest gate on the REAL bytes -- runs in DRY RUN too; the forbidden digest is
        # checked before the pin lookup inside digest_guard
        print("    sha256 : computing…", flush=True)
        digest = sha256(sif)
        objection = digest_guard(sif_name, digest)
        if objection:
            sys.exit("REFUSING: " + objection)
        print(f"             {digest}  ✓ matches the validated build")
        # (e) resolve the live evaluation; stage/track/pin guard; then the caller's expectations
        try:
            ev = syn.getEvaluation(eval_id)
        except Exception as exc:
            sys.exit(f"REFUSING: syn.getEvaluation({eval_id}) failed: {exc}")
        objection = stage_name_guard(eval_id, ev.name)
        if objection:
            sys.exit("REFUSING: " + objection)
        objection = expect_guard(key, str(ev.id), args.expect_eval_id,
                                 tuple(args.expect_name_substrings or ()), ev.name)
        if objection:
            sys.exit("REFUSING: " + objection)
        print(f"    name   : {ev.name}")
        # (f) live H2 pre-check on the SAME queue, in dry run too. If any of the three calls raises,
        # REFUSE with the exception text -- never wrap in a try that continues.
        try:
            elig = syn.restGET(f"/evaluation/{eval_id}/team/{TEAM_ID}/submissionEligibility")
        except Exception as exc:
            sys.exit(f"REFUSING: submissionEligibility GET failed for evaluation {eval_id}: {exc}")
        try:
            rounds = syn.restPOST(f"/evaluation/{eval_id}/round/list", body="{}")
        except Exception as exc:
            sys.exit(f"REFUSING: round/list POST failed for evaluation {eval_id}: {exc}")
        try:
            own = syn.restGET(f"/evaluation/{eval_id}/submission/bundle?limit=20&offset=0")
        except Exception as exc:
            sys.exit(f"REFUSING: submission/bundle GET failed for evaluation {eval_id}: {exc}")
        own_count = own.get("totalNumberOfResults") if isinstance(own, dict) else None
        team_elig = (elig or {}).get("teamEligibility", {}) if isinstance(elig, dict) else {}
        try:
            objection = quota_guard(rounds, team_elig, own_count, now, eval_id)
        except ValueError as exc:
            sys.exit(f"REFUSING: quota pre-check for evaluation {eval_id} got a malformed answer: {exc}")
        if objection:
            sys.exit("REFUSING: " + objection)
        rnd = rounds["page"][0]
        print(f"    quota  : {rnd['limits']}  window {rnd['roundStart']} .. {rnd['roundEnd']}  eligible ✓  "
              f"own_submissions {own_count}")
        # (g) dry run stops here: the digest gate, the name pins, the team resolution and the live
        # H2 check have ALL run; only syn.store and the submit call are withheld.
        if not args.execute:
            print("    action : would upload + submit as team, then append the ledger row")
            print()
            results.append({"task": key, "eval_id": eval_id, "sif": sif_name, "dry_run": True})
            continue

        # (10) EXECUTE -- reachable only with --only + matching --expect-eval-id, so todo has one row.
        name = f"{TEAM_NAME}_{key}_{datetime.now(timezone.utc).strftime('%Y%m%d')}"
        print(f"    upload : storing into {args.parent} …", flush=True)
        entity = syn.store(synapseclient.File(sif, parent=args.parent, name=f"{key}_{sif_name}"))
        print(f"             entity {entity.id}")
        # INTENT ROW, written BEFORE the irreversible call. If the submit succeeds server-side but the
        # response is lost (timeout, dropped connection, killed process), the TOTAL=1 attempt is consumed and
        # the old code -- which recorded only AFTER syn.submit returned -- left no local trace of it at all.
        # This row makes the next run's ledger_guard refuse and say why, instead of seeing a clean ledger.
        _append_record(record_path, {
            "task": key, "eval_id": eval_id, "eval_name": ev.name, "sif": sif_name, "sha256": digest,
            "entity_id": entity.id, "submission_id": None, "name": name,
            "attempted_utc": datetime.now(timezone.utc).isoformat(), "state": "SUBMIT_ATTEMPTED",
            "stage": "TEST", "driver": "submit_test_stage.py", "team_id": TEAM_ID,
        })
        print(f"    intent : SUBMIT_ATTEMPTED recorded -> {record_path} (upgraded in place on success)")
        print(f"    submit : as team {TEAM_NAME} ({TEAM_ID}, resolved by id) …", flush=True)
        sub = syn.submit(evaluation=ev, entity=entity, name=name, team=team)
        print(f"    ✅ submission id {sub.id}")
        print()
        team_id_seen = str(getattr(sub, "teamId", None))
        row = {
            "task": key, "eval_id": eval_id, "eval_name": ev.name, "sif": sif_name,
            "sha256": digest, "entity_id": entity.id, "submission_id": sub.id,
            "name": name, "submitted_utc": datetime.now(timezone.utc).isoformat(),
            "state": "SUBMITTED",
            "stage": "TEST", "driver": "submit_test_stage.py", "team_id": team_id_seen,
        }
        results.append(row)
        # Persist IMMEDIATELY: the TOTAL=1 slot is spent the moment the submit call returns; a
        # deferred write would lose the only local record. Absolute path so CWD cannot misplace it.
        # This REPLACES this eval_id's intent row in place (atomic tmp+os.replace), so the ledger ends
        # with exactly one row per attempt. The write PRECEDES the team check below -- load-bearing.
        _upgrade_record(record_path, row)
        print(f"    recorded -> {record_path}")
        if team_id_seen != TEAM_ID:
            print("🚨 ALARM 🚨 the submission's teamId does not match the expected team:")
            print(f"    submission teamId = {team_id_seen!r}   expected TEAM_ID = {TEAM_ID!r} ({TEAM_NAME})")
            print("    The row IS recorded above. Investigate with getSubmissionBundles(myOwn=True) before "
                  "touching any other queue.")

    # (11) end
    if args.execute and results:
        print(f"\nrecorded {len(results)} submission(s) -> {record_path}")
        print("NEXT: confirm receipt with getSubmissionStatus (NOT a score -- no TEST leaderboard table is "
              "known); transcribe into docs/test_stage_launch_runbook.md")


if __name__ == "__main__":
    main()
