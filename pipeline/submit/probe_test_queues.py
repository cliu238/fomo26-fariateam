#!/usr/bin/env python3
"""
probe_test_queues.py -- read-only, tri-state live probe of the six FOMO26 *Method-track TEST* queues,
the VAL positive control (9619548), and the STATUS of the two T4 mirror VAL reads.

Phase 18 / an earlier plan, Task 1. Stdlib only, so it runs on the Mac and on the cluster's bare python3.

WHAT IT DOES (every request is a GET, or the read-only POST `round/list` with body `{}`):
  * per Method TEST queue: GET /evaluation/{id}, POST /evaluation/{id}/round/list, GET .../team/3591694/
    submissionEligibility, GET .../submission/bundle (our own count)
  * GET /evaluation/available?limit=50 (count), GET /entity/syn72120565/wiki/642958 (modifiedOn)
  * positive control: the same reads on VAL queue 9619548 (readable) -- ONLY verdict == OPEN is asserted
    on it; its TOTAL/4 limit and 2026-08-29T07:59Z round end are recorded as snapshot facts, not verdicts
  * mirror reads: GET /evaluation/submission/{9775956|9775957}/status -> `status` ONLY. A SCORED status is
    NOT a readable score (annotations are `{}` and the table lags ~4 min); scores are t4_r2_rank.py's job.

TRI-STATE. A probe has THREE outcomes -- OPEN, CLOSED, INDETERMINATE -- and only a positively-identified
403 body may be called CLOSED. A 200 whose `name` no longer contains the pinned substring is INDETERMINATE
flagged CHANGED, never OPEN (a re-pointed queue that still returns 200 is the most dangerous silent
failure). Every field whose live value differs from the committed baseline is listed under `deltas`; a
non-empty deltas list is a STOP-AND-RECONCILE condition, never something to edit the baseline for.

EXIT CODES (split 2026-08-15, WR-08). 0 = every target queue OPEN, no deltas of any kind. 2 = STOP: a
per-QUEUE delta, or a window verdict other than ALL_OPEN -- facts that can make an upload wrong. 3 = a
GLOBAL delta only (the /evaluation/available count, or the organizer wiki's modifiedOn) with every queue
still clean: LOUD BUT NON-BLOCKING, because neither fact can make an upload wrong and the organizers edit
that wiki and add evaluations silently and often -- folding them into the blocking condition meant one
benign wiki touch two days before the cutoff stopped the whole freeze path (probe rc 2 -> gather exit 61 ->
no observed file -> no --check -> no --freeze). gather_observed.sh treats 3 as "record the note and
continue"; the freeze gate surfaces global deltas under `notes` and fires nothing for them.

TOKEN. SYNAPSE_AUTH_TOKEN is read from the ENVIRONMENT ONLY (never argv), is used only as an
Authorization header, is never stored, and the serialized output is asserted token-free before writing.

NEVER writes anything to Synapse. Never touches submit_to_synapse.py / submit_test_stage.py / the ledger.
"""
import argparse
import hashlib
import json
import os
import platform
import socket
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone

BASE = "https://repo-prod.prod.sagebase.org/repo/v1"
TEAM_ID = "3591694"           # FariaTeam
HTTP_TIMEOUT_S = 30

# ----------------------------------------------------------------------------- LITERAL id lists, never generated
# arithmetically (a shell once rendered a generated 9620034..9620045 list as 9.62003e+06, and T1's pair is INVERTED
# so an arithmetic rule is wrong in principle: 9620034 is T1 OPEN, 9620035 is T1 METHOD).
TARGETS = ["9620035", "9620036", "9620038", "9620040", "9620042", "9620044"]
OPEN_IDS_NEVER_TARGETED = ["9620034", "9620037", "9620039", "9620041", "9620043", "9620045"]
CONTROL_ID = "9619548"        # Methods-T4 VAL, readable -- decides whose fault an INDETERMINATE window is

# Baseline = an internal record DELTA section G (live 2026-08-15T15:19:55Z) + section "Queue Mapping".
# Names are the verbatim `name` strings; the pin used by classify() is the FULL verbatim name.
_ROUND_START = "2026-08-09T22:00:00.000Z"
_ROUND_END = "2026-08-31T06:59:00.000Z"
_ROUND_END_9620036_OUTLIER = "2026-09-01T11:59:00.000Z"   # recorded, never planned against
_LIMITS_TOTAL_1 = [{"limitType": "TOTAL", "maximumSubmissions": 1}]
_ELIGIBLE = {"isEligible": True, "isRegistered": True, "isQuotaFilled": False}
BASELINE = {
    "9620035": {"task": "T1", "artifact_presumptive": "task1_ensD.sif",
                "name": "Stage TEST - FINAL SUBMISSION ONLY - FOMO26 Task 1 (Method Track) Infarct Detection",
                "roundStart": _ROUND_START, "roundEnd": _ROUND_END, "limits": _LIMITS_TOTAL_1,
                "teamEligibility": _ELIGIBLE, "our_submissions": 0},
    "9620036": {"task": "T2", "artifact_presumptive": "task2_armB.sif",
                "name": "Stage TEST - FINAL SUBMISSION ONLY - FOMO26 Task 2 (Method Track) Meningioma Segmentation",
                "roundStart": _ROUND_START, "roundEnd": _ROUND_END_9620036_OUTLIER, "limits": _LIMITS_TOTAL_1,
                "teamEligibility": _ELIGIBLE, "our_submissions": 0},
    "9620038": {"task": "T3", "artifact_presumptive": "task3_geo.sif",
                "name": "Stage TEST - FINAL SUBMISSION ONLY - FOMO26 Task 3 (Method Track) Brain Age Regression",
                "roundStart": _ROUND_START, "roundEnd": _ROUND_END, "limits": _LIMITS_TOTAL_1,
                "teamEligibility": _ELIGIBLE, "our_submissions": 0},
    "9620040": {"task": "T4", "artifact_presumptive": "UNRESOLVED (owner-deferred; presumptive default task4_kfold3.sif)",
                "name": "Stage TEST - FINAL SUBMISSION ONLY - FOMO26 Task 4 (Method Track) Trigeminal Neuralgia Segmentation",
                "roundStart": _ROUND_START, "roundEnd": _ROUND_END, "limits": _LIMITS_TOTAL_1,
                "teamEligibility": _ELIGIBLE, "our_submissions": 0},
    "9620042": {"task": "T5", "artifact_presumptive": "task5_probe.sif",
                "name": "Stage TEST - FINAL SUBMISSION ONLY - FOMO26 Task 5 (Method Track) Polymicrogyria Classification",
                "roundStart": _ROUND_START, "roundEnd": _ROUND_END, "limits": _LIMITS_TOTAL_1,
                "teamEligibility": _ELIGIBLE, "our_submissions": 0},
    "9620044": {"task": "T6+T7", "artifact_presumptive": "task6_centred.sif",
                "name": "Stage TEST - FINAL SUBMISSION ONLY - FOMO26 Task 6 and Task 7 (Method Track) Linear Probing and Bias and Fairness",
                "roundStart": _ROUND_START, "roundEnd": _ROUND_END, "limits": _LIMITS_TOTAL_1,
                "teamEligibility": _ELIGIBLE, "our_submissions": 0},
}
CONTROL_NAME_PIN = "[Stage: VAL] FOMO26 Task 4 Trigeminal Neuralgia Segmentation (Method Track)"
AVAILABLE_BASELINE = 24                              # /evaluation/available?limit=50 totalNumberOfResults
WIKI_ID = "642958"                                   # "3. Final Submission Instructions"
WIKI_OWNER = "syn72120565"
WIKI_MODIFIED_BASELINE = "2026-08-11T10:48:48.021Z"

# The two T4 mirror VAL reads (8/15). STATUS ONLY here; the score read is t4_r2_rank.py --live.
MIRROR_READS = {
    "9775956": {"artifact": "task4_geo_mirror.sif", "table": "syn74533865", "track": "Open", "queue": "9619549"},
    "9775957": {"artifact": "task4_kfold5_mirror.sif", "table": "syn74533864", "track": "Methods", "queue": "9619548"},
}
CLOSED_403_MARKER = "not authorized to READ evaluation"


# ----------------------------------------------------------------------------- pure classification (selftested)
def classify(transport_error, http_status, body_text, pinned_name):
    """Tri-state verdict for one GET /evaluation/{id} probe -> (verdict, flag).

    OPEN          : no transport error, 200, JSON dict body, `name` contains the pin
    CLOSED        : no transport error, 403, body contains CLOSED_403_MARKER (a positively-identified state)
    INDETERMINATE : anything else. A 200 whose `name` lacks the pin is INDETERMINATE + CHANGED, never OPEN.
    """
    if transport_error:
        return "INDETERMINATE", "TRANSPORT_ERROR"
    if body_text is None or str(body_text).strip() == "":
        return "INDETERMINATE", "EMPTY_BODY"
    if http_status == 200:
        try:
            doc = json.loads(body_text)
        except (ValueError, TypeError):
            return "INDETERMINATE", "UNPARSEABLE_BODY"
        if not isinstance(doc, dict):
            return "INDETERMINATE", "UNPARSEABLE_BODY"
        name = doc.get("name")
        if isinstance(name, str) and pinned_name and pinned_name in name:
            return "OPEN", ""
        return "INDETERMINATE", "CHANGED"
    if http_status == 403:
        if CLOSED_403_MARKER in str(body_text):
            return "CLOSED", ""
        return "INDETERMINATE", "UNEXPECTED_403_BODY"
    return "INDETERMINATE", "HTTP_%s" % http_status


def window_verdict(target_verdicts, control_verdict):
    """target_verdicts: {eval_id: verdict}. The positive control decides whose fault an INDETERMINATE is."""
    tv = list(target_verdicts.values())
    if tv and all(v == "INDETERMINATE" for v in tv) and control_verdict == "INDETERMINATE":
        return "WINDOW_INDETERMINATE"          # auth / network -- NOT organizer action; change no recorded state
    if control_verdict == "OPEN" and any(v != "OPEN" for v in tv):
        return "TARGET_DELTA"                  # the control reads fine and a target does not: a real delta -> alert
    if tv and all(v == "OPEN" for v in tv):
        return "ALL_OPEN" if control_verdict == "OPEN" else "TARGETS_OPEN_CONTROL_UNOBSERVED"
    return "PARTIAL_INDETERMINATE"


def classify_mirror(transport_error, status):
    """Status-only classification of a VAL submission (never a score)."""
    if transport_error or status is None:
        return "INDETERMINATE", "status not observed (transport/auth error)"
    if status == "SCORED":
        return "SCORED_STATUS_ONLY", ("a SCORED status is NOT a readable score: annotations are {} and the leaderboard "
                                      "table lags the flip ~4 min -- read DSC/NSD from the table (t4_r2_rank.py --live)")
    if status == "VALIDATED":
        return "PENDING", "validated, not yet scored (attempt consumed)"
    if status in ("INVALID", "REJECTED"):
        return "REFUNDED_DEFECT", "container defect; VAL attempt refunded"
    if status in ("RECEIVED", "ACCEPTED", "OPEN", "EVALUATION_IN_PROGRESS"):
        return "IN_FLIGHT", "not yet validated"
    return "OTHER", "unexpected status %r" % (status,)


# ----------------------------------------------------------------------------- HTTP (read-only)
def _token():
    tok = os.environ.get("SYNAPSE_AUTH_TOKEN", "")
    if not tok:
        sys.exit("SYNAPSE_AUTH_TOKEN is not set in the environment (set -a; . .env; set +a) -- never pass it on argv")
    return tok


def http(method, path, token, body=None):
    """-> (transport_error: str|None, status: int|None, body_text: str|None). Never raises on HTTP errors."""
    url = BASE + path
    data = None
    headers = {"Authorization": "Bearer " + token, "Accept": "application/json"}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_S) as resp:
            return None, resp.status, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        try:
            text = e.read().decode("utf-8", "replace")
        except Exception:
            text = ""
        return None, e.code, text
    except (urllib.error.URLError, socket.timeout, OSError, ValueError) as e:
        return "%s: %s" % (type(e).__name__, e), None, None


def _json_or_none(text):
    try:
        return json.loads(text) if text else None
    except (ValueError, TypeError):
        return None


def probe_queue(eval_id, token, pinned_name):
    """All reads for one queue. Returns a dict with verdict/flag/name/round/limits/eligibility/own count."""
    terr, status, body = http("GET", "/evaluation/%s" % eval_id, token)
    verdict, flag = classify(terr, status, body, pinned_name)
    doc = _json_or_none(body) if (status == 200 and not terr) else None
    row = {
        "eval_id": eval_id, "http_status": status, "transport_error": terr,
        "verdict": verdict, "flag": flag,
        "name": doc.get("name") if isinstance(doc, dict) else None,
        "name_pin_matched": bool(verdict == "OPEN"),
        "name_pin": pinned_name,
        "createdOn": doc.get("createdOn") if isinstance(doc, dict) else None,
        "round": None, "limits": None, "teamEligibility": None, "our_submissions": None,
        "sub_reads": {},
    }
    if verdict != "OPEN":
        return row
    # round window + quota
    terr2, st2, b2 = http("POST", "/evaluation/%s/round/list" % eval_id, token, body={})
    d2 = _json_or_none(b2) if (st2 == 200 and not terr2) else None
    row["sub_reads"]["round_list"] = {"http_status": st2, "transport_error": terr2}
    if isinstance(d2, dict) and isinstance(d2.get("page"), list) and d2["page"]:
        rounds = d2["page"]
        r0 = rounds[0]
        row["round"] = {"id": r0.get("id"), "roundStart": r0.get("roundStart"), "roundEnd": r0.get("roundEnd"),
                        "n_rounds": len(rounds)}
        row["limits"] = r0.get("limits")
    # team eligibility
    terr3, st3, b3 = http("GET", "/evaluation/%s/team/%s/submissionEligibility" % (eval_id, TEAM_ID), token)
    d3 = _json_or_none(b3) if (st3 == 200 and not terr3) else None
    row["sub_reads"]["submissionEligibility"] = {"http_status": st3, "transport_error": terr3}
    if isinstance(d3, dict) and isinstance(d3.get("teamEligibility"), dict):
        te = d3["teamEligibility"]
        row["teamEligibility"] = {k: te.get(k) for k in ("isEligible", "isRegistered", "isQuotaFilled")}
    # our own submission count
    terr4, st4, b4 = http("GET", "/evaluation/%s/submission/bundle?limit=50" % eval_id, token)
    d4 = _json_or_none(b4) if (st4 == 200 and not terr4) else None
    row["sub_reads"]["submission_bundle"] = {"http_status": st4, "transport_error": terr4}
    if isinstance(d4, dict) and "totalNumberOfResults" in d4:
        row["our_submissions"] = d4.get("totalNumberOfResults")
    return row


def deltas_for(row, base):
    """Name every field whose live value differs from the committed baseline (verbatim STRING comparisons)."""
    out = []
    if row["verdict"] != "OPEN":
        out.append("verdict=%s flag=%s (expected OPEN)" % (row["verdict"], row["flag"]))
    if not row["name_pin_matched"]:
        out.append("name_pin: live name %r does not contain the pin" % (row["name"],))
    if row["round"] is None:
        out.append("round: not readable")
    else:
        if row["round"].get("roundStart") != base["roundStart"]:
            out.append("roundStart: live %r != baseline %r" % (row["round"].get("roundStart"), base["roundStart"]))
        if row["round"].get("roundEnd") != base["roundEnd"]:
            out.append("roundEnd: live %r != baseline %r" % (row["round"].get("roundEnd"), base["roundEnd"]))
        if row["round"].get("n_rounds") != 1:
            out.append("n_rounds: live %r != 1" % (row["round"].get("n_rounds"),))
    if row["limits"] != base["limits"]:
        out.append("limits: live %r != baseline %r" % (row["limits"], base["limits"]))
    if row["teamEligibility"] != base["teamEligibility"]:
        out.append("teamEligibility: live %r != baseline %r" % (row["teamEligibility"], base["teamEligibility"]))
    if row["our_submissions"] != base["our_submissions"]:
        out.append("our_submissions: live %r != baseline %r" % (row["our_submissions"], base["our_submissions"]))
    return out


def probe_mirror(sub_id, token):
    terr, st, b = http("GET", "/evaluation/submission/%s/status" % sub_id, token)
    doc = _json_or_none(b) if (st == 200 and not terr) else None
    status = doc.get("status") if isinstance(doc, dict) else None
    verdict, note = classify_mirror(terr if terr else (None if st == 200 else "HTTP %s" % st), status)
    meta = MIRROR_READS[sub_id]
    return {
        "submission_id": sub_id, "artifact": meta["artifact"], "table": meta["table"], "track": meta["track"],
        "queue": meta["queue"], "http_status": st, "transport_error": terr,
        "status": status, "modifiedOn": doc.get("modifiedOn") if isinstance(doc, dict) else None,
        "verdict": verdict, "note": note,
        "score_read_path": "SELECT id, DSC, NSD, status, modifiedOn FROM %s WHERE id = %s (t4_r2_rank.py --live)" % (meta["table"], sub_id),
    }


# ----------------------------------------------------------------------------- live run
def run_probe(out_path):
    token = _token()
    per_queue = {}
    for eid in TARGETS:                                   # literal order
        base = BASELINE[eid]
        row = probe_queue(eid, token, base["name"])
        row["task"] = base["task"]
        row["artifact_presumptive"] = base["artifact_presumptive"]
        row["deltas"] = deltas_for(row, base)
        per_queue[eid] = row
        print("QUEUE %s %s: %s%s name_pin_matched=%s own=%s deltas=%d" % (
            eid, base["task"], row["verdict"], (" [" + row["flag"] + "]") if row["flag"] else "",
            row["name_pin_matched"], row["our_submissions"], len(row["deltas"])))
    control = probe_queue(CONTROL_ID, token, CONTROL_NAME_PIN)
    control["role"] = "positive control (VAL Methods-T4, readable)"
    control["note"] = ("ONLY verdict == OPEN is asserted on the control; its limits (TOTAL/4 since 8/14) and "
                       "roundEnd (2026-08-29T07:59Z) are recorded as snapshot facts, not verdicts")
    print("CONTROL %s: %s%s" % (CONTROL_ID, control["verdict"], (" [" + control["flag"] + "]") if control["flag"] else ""))

    terr_a, st_a, b_a = http("GET", "/evaluation/available?limit=50", token)
    d_a = _json_or_none(b_a) if (st_a == 200 and not terr_a) else None
    available = d_a.get("totalNumberOfResults") if isinstance(d_a, dict) else None
    terr_w, st_w, b_w = http("GET", "/entity/%s/wiki/%s" % (WIKI_OWNER, WIKI_ID), token)
    d_w = _json_or_none(b_w) if (st_w == 200 and not terr_w) else None
    wiki_mod = d_w.get("modifiedOn") if isinstance(d_w, dict) else None

    global_deltas = []
    if available != AVAILABLE_BASELINE:
        global_deltas.append("available_evaluation_count: live %r != baseline %r" % (available, AVAILABLE_BASELINE))
    if wiki_mod != WIKI_MODIFIED_BASELINE:
        global_deltas.append("wiki_%s_modifiedOn: live %r != baseline %r" % (WIKI_ID, wiki_mod, WIKI_MODIFIED_BASELINE))

    mirrors = {}
    for sid in ("9775956", "9775957"):                     # literal
        m = probe_mirror(sid, token)
        mirrors[sid] = m
        print("MIRROR %s %s (%s, table %s): %s -> %s" % (sid, m["artifact"], m["track"], m["table"], m["status"], m["verdict"]))

    wv = window_verdict({k: v["verdict"] for k, v in per_queue.items()}, control["verdict"])
    queue_delta = any(per_queue[k]["deltas"] for k in per_queue)
    any_delta = bool(global_deltas) or queue_delta      # kept for record-compatibility with the 8/15 snapshot

    me = os.path.abspath(__file__)
    doc = {
        "schema": "fomo26-test-queue-snapshot/1",
        "plan": "18-02",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),   # WRITTEN only, never parsed
        "probed_from": socket.gethostname(),
        "python_version": platform.python_version(),
        "script_sha256": hashlib.sha256(open(me, "rb").read()).hexdigest(),
        "window_verdict": wv,
        "any_delta": any_delta,
        "queue_delta": queue_delta,
        "global_deltas": global_deltas,
        "global_deltas_blocking": False,
        "targets": list(TARGETS),
        "open_ids_never_targeted": list(OPEN_IDS_NEVER_TARGETED),
        "team_id": TEAM_ID,
        "available_evaluation_count": available, "available_baseline": AVAILABLE_BASELINE,
        "wiki_642958_modified_on": wiki_mod, "wiki_642958_modified_baseline": WIKI_MODIFIED_BASELINE,
        "per_queue": per_queue,
        "control": control,
        "mirror_reads": mirrors,
        "baseline_source": "18-RESEARCH.md DELTA section G (2026-08-15T15:19:55Z) + section 'Queue Mapping'",
        "notes": [
            "tri-state: OPEN | CLOSED (positively-identified 403 body) | INDETERMINATE (everything else, incl. a 200 whose name lacks the pin -> CHANGED)",
            "a non-empty PER-QUEUE deltas list is a STOP-AND-RECONCILE condition (rc 2); never adjust a baseline to match",
            "a GLOBAL delta alone (evaluation count, organizer wiki modifiedOn) is rc 3: loud, recorded, NON-BLOCKING -- neither fact can make an upload wrong",
            "mirror_reads carry STATUS ONLY; a SCORED status is not a readable score",
            "read-only: no upload, no --execute, nothing written to Synapse",
        ],
    }
    serialized = json.dumps(doc, indent=1, sort_keys=False)
    if token and token in serialized:
        raise RuntimeError("REFUSING TO WRITE: the token would leak into the snapshot")
    if "Authorization" in serialized:
        raise RuntimeError("REFUSING TO WRITE: an Authorization header would leak into the snapshot")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        f.write(serialized + "\n")
    print("WINDOW_VERDICT=%s queue_delta=%s global_deltas=%d available=%s wiki_modifiedOn=%s -> wrote %s"
          % (wv, queue_delta, len(global_deltas), available, wiki_mod, out_path))
    if queue_delta or wv != "ALL_OPEN":
        print("!!! STOP-AND-RECONCILE (rc 2): window_verdict=%s; per-queue deltas present -- Plan 18-04's F14/F15/F23 "
              "will refuse until reconciled" % wv)
        for k, v in per_queue.items():
            for dl in v["deltas"]:
                print("   delta %s: %s" % (k, dl))
        for dl in global_deltas:
            print("   delta global: %s" % dl)
        return 2
    if global_deltas:
        print("!!! NOTE (rc 3, NON-BLOCKING): every target queue is still OPEN with no per-queue delta, but a GLOBAL "
              "fact moved. Neither the evaluation count nor the organizer wiki's modifiedOn can make an upload wrong, "
              "and both change silently and often -- READ these, then proceed:")
        for dl in global_deltas:
            print("   delta global: %s" % dl)
        return 3
    return 0


# ----------------------------------------------------------------------------- --selftest (no network)
def run_selftest():
    results = []

    def check(name, fn):
        try:
            ok = bool(fn())
        except Exception as e:      # a stub or a bug is a FAIL, never a crash
            ok = False
            print("[selftest] %s raised %s: %s" % (name, type(e).__name__, e))
        results.append((name, ok))
        print("[selftest] %s: %s" % (name, "PASS" if ok else "FAIL"))

    pin = BASELINE["9620035"]["name"]
    good = json.dumps({"id": "9620035", "name": pin, "createdOn": "2026-07-31T08:59:11.000Z"})
    changed = json.dumps({"id": "9620035", "name": "Stage TEST - something else entirely"})
    check("classify: transport error -> INDETERMINATE",
          lambda: classify("URLError: timed out", None, None, pin) == ("INDETERMINATE", "TRANSPORT_ERROR"))
    check("classify: 200 + JSON + name contains pin -> OPEN",
          lambda: classify(None, 200, good, pin) == ("OPEN", ""))
    check("classify: 200 + JSON + name lacks pin -> INDETERMINATE flagged CHANGED (never OPEN)",
          lambda: classify(None, 200, changed, pin) == ("INDETERMINATE", "CHANGED"))
    check("classify: 200 + unparseable body -> INDETERMINATE",
          lambda: classify(None, 200, "<html>maintenance</html>", pin) == ("INDETERMINATE", "UNPARSEABLE_BODY"))
    check("classify: 403 + 'not authorized to READ evaluation' -> CLOSED",
          lambda: classify(None, 403, '{"reason":"User 3587805 is not authorized to READ evaluation 9620035 (...)"}', pin) == ("CLOSED", ""))
    check("classify: 403 + any other body -> INDETERMINATE",
          lambda: classify(None, 403, '{"reason":"quota exceeded"}', pin) == ("INDETERMINATE", "UNEXPECTED_403_BODY"))
    for code in (0, 401, 404, 500, 502, 503):
        check("classify: HTTP %s -> INDETERMINATE" % code,
              lambda code=code: classify(None, code, '{"reason":"x"}', pin) == ("INDETERMINATE", "HTTP_%s" % code))
    check("classify: empty body -> INDETERMINATE",
          lambda: classify(None, 200, "", pin)[0] == "INDETERMINATE" and classify(None, 403, "", pin)[0] == "INDETERMINATE")
    six = dict((t, "INDETERMINATE") for t in TARGETS)
    check("window: all six INDETERMINATE + control INDETERMINATE -> WINDOW_INDETERMINATE",
          lambda: window_verdict(six, "INDETERMINATE") == "WINDOW_INDETERMINATE")
    mixed = dict((t, "OPEN") for t in TARGETS); mixed["9620040"] = "CLOSED"
    check("window: control OPEN + one target not OPEN -> TARGET_DELTA",
          lambda: window_verdict(mixed, "OPEN") == "TARGET_DELTA")
    check("window: all six OPEN + control OPEN -> ALL_OPEN",
          lambda: window_verdict(dict((t, "OPEN") for t in TARGETS), "OPEN") == "ALL_OPEN")
    check("mirror: SCORED -> SCORED_STATUS_ONLY with a table note",
          lambda: classify_mirror(None, "SCORED")[0] == "SCORED_STATUS_ONLY" and "table" in classify_mirror(None, "SCORED")[1])
    check("mirror: VALIDATED -> PENDING", lambda: classify_mirror(None, "VALIDATED")[0] == "PENDING")
    check("mirror: INVALID/REJECTED -> REFUNDED_DEFECT",
          lambda: classify_mirror(None, "INVALID")[0] == "REFUNDED_DEFECT" and classify_mirror(None, "REJECTED")[0] == "REFUNDED_DEFECT")
    check("mirror: transport error -> INDETERMINATE", lambda: classify_mirror("URLError", None)[0] == "INDETERMINATE")
    check("literal id lists: six Method targets, six Open never-targeted, T1 inversion encoded",
          lambda: TARGETS == ["9620035", "9620036", "9620038", "9620040", "9620042", "9620044"]
          and OPEN_IDS_NEVER_TARGETED[0] == "9620034" and "(Method Track)" in BASELINE["9620035"]["name"])

    n_ok = sum(1 for _, p in results if p)
    n = len(results)
    ok = n_ok == n
    print(("SELFTEST OK %d/%d" if ok else "SELFTEST FAILED %d/%d") % (n_ok, n))
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true", help="run the pure-function selftests (no network) and exit")
    # REQUIRED, never defaulted (WR-07). The old default was the COMMITTED 2026-08-15 evidence artifact
    # cluster/test_stage/test_queue_snapshot_20260815.json, so a bare `python3 cluster/test_stage/probe_test_queues.py`
    # from the repo root silently overwrote a dated record with a later probe. The sibling t4_r2_rank.py already
    # documents its own --out as "never a committed path by default"; the two tools now agree, on the safe side.
    ap.add_argument("--out", default=None,
                    help="snapshot JSON path (indent=1). REQUIRED for a real probe -- pass an explicit path "
                         "such as /tmp/probe_now.json; never a committed evidence file (the dated snapshots "
                         "under cluster/test_stage/ are records of what was observed, not outputs to refresh).")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if run_selftest() else 1)
    # Enforced here, not by argparse's required=True, so --selftest still runs with no other argument
    # (freeze_manifest.py enforces its own --manifest/--observed/--out the same way).
    if not args.out:
        print("probe_test_queues.py: --out <path> is required for a real probe (there is deliberately NO default: "
              "the old one was the committed evidence file cluster/test_stage/test_queue_snapshot_20260815.json, "
              "which a bare invocation silently overwrote). Use e.g. --out /tmp/probe_now.json.")
        sys.exit(2)
    sys.exit(run_probe(args.out))


if __name__ == "__main__":
    main()
