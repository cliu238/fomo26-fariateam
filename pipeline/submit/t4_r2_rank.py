#!/usr/bin/env python3
"""
t4_r2_rank.py -- the pre-registered T4 TEST-pick rule R2 and Reading 2, as a selftested stdlib instrument.

Phase 18 / an earlier plan, Task 1. Every output is labelled a RECOMMENDATION -- the ship decision is the owner's
call. Nothing here closes the T4 row (that is runbook step 2b). Nothing here writes to Synapse.

R2 (docs/t4_kfold5_mirror_val_decision_20260815.md section 5, committed 7bc841a BEFORE the upload):
    rank ALL of our SCORED T4 artifacts on the corrected VAL boards (both tracks, same hidden set) by DSC and
    by NSD separately, average the two ranks; the lowest mean rank is the presumptive Methods-TEST T4 artifact
    -- a RECOMMENDATION to the owner. Ties -> keep the current presumptive task4_kfold3.sif. Any artifact that
    failed a gate is ineligible regardless of score; task4_ens5.sif never.
    SCOPE OF THE TIE CLAUSE (corrected 2026-08-15): "Ties -> keep kfold3" applies only to a tie the INCUMBENT
    IS IN. A tie among challengers that kfold3 is not part of is NOT the pre-registered tie -- the instrument
    returns recommendation None with owner_call True and the reason spelled out, rather than silently handing
    back the third-placed artifact while ranking[0] says otherwise.
Reading 2 (docs/t4_methods_val_attempt3_decision_20260815.md section 5):
    a challenger supersedes kfold3 only if DSC > 0.403189 AND NSD > 0.627227; one metric above and the other
    at-or-below -> mean-rank tie, OWNER call with both numbers reported; otherwise kfold3 stays.

Modes:
    --selftest              pure-function cases (a)-(h) from the plan, no network
    --scores <json>         {name: [dsc, nsd]} (transcribed numbers; NaN/null = pending)
    --live [--out <json>]   read DSC/NSD for our SIX T4 submission ids from the two leaderboard TABLES
                            (syn74533864 Methods-T4, syn74533865 Open-T4) via the async table query; scores come
                            ONLY from the tables (never from a submission's status annotations, which are {}
                            even at SCORED); a SCORED row with NaN DSC/NSD is PENDING_TABLE_LAG, never a score.
Token: SYNAPSE_AUTH_TOKEN from the ENVIRONMENT ONLY (never argv); asserted absent from any written output.
Ranking convention: rank 1 = highest value; ties share the MIN rank (rank = 1 + number of strictly-higher values).
"""
import argparse
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

BASE = "https://repo-prod.prod.sagebase.org/repo/v1"
HTTP_TIMEOUT_S = 30
LIVE_POLL_CAP_S = 120

KFOLD3 = "task4_kfold3.sif"
ENS5 = "task4_ens5.sif"                                   # NEVER ranked, NEVER recommended -> raises
KFOLD3_REF = (0.403189, 0.627227)                         # corrected board, live 8/15 (used when kfold3 is not in the input)
LABEL = "RECOMMENDATION -- the ship decision is the owner's call"

R2_TEXT = (
    "R2 -- TEST-pick rule. Once this score lands (and whichever of the sibling's has landed), rank ALL of our "
    "SCORED T4 artifacts on the corrected VAL boards (both tracks, same hidden set) by DSC and by NSD separately, "
    "average the two ranks; the lowest mean rank is the presumptive Methods-TEST T4 artifact -- a RECOMMENDATION "
    "to the owner (the ship decision is the owner's call per docs/t4_leaderboard_rescore_observed_20260814.md). "
    "Ties -> keep the current presumptive task4_kfold3.sif. Any artifact that failed a gate (e.g. worst timing "
    "> 110 s) is ineligible regardless of score; task4_ens5.sif never. Cross-track rule (organizer email "
    "2026-08-12): our whole lineup derives from one FM (the v3 stem), so we compete on ONE TEST track -- the Open "
    "VAL reads are diagnostics for the single Methods-TEST pick, never a second TEST entry."
)
READING2_TEXT = (
    "Reading 2 -- TEST-pick threshold. Incumbent = task4_kfold3.sif = 0.403189 DSC / 0.627227 NSD (submission "
    "9775071, Open-T4, re-scored board). This attempt changes the TEST pick ONLY if task4_geo_mirror.sif beats "
    "0.403189/0.627227 in the mean-rank sense: DSC > 0.403189 AND NSD > 0.627227 -> geo_mirror supersedes kfold3 "
    "as presumptive Methods-TEST T4 pick; one metric above and the other at-or-below -> mean-rank tie, OWNER call "
    "with both numbers reported; otherwise kfold3 stays."
)
RULES_SOURCE = {
    "R2": "docs/t4_kfold5_mirror_val_decision_20260815.md, section 5 'Pre-registered readings' (R2 -- TEST-pick rule)",
    "Reading 2": "docs/t4_methods_val_attempt3_decision_20260815.md, section 5 'Pre-registered reading' (Reading 2 -- TEST-pick threshold)",
    "facts": "docs/t4_leaderboard_rescore_observed_20260814.md (corrected board, 2026-08-14 re-score)",
}

# Our six T4 VAL submissions -> (artifact, table, track). Mapping is by FIXED submission id, never by name matching.
SUBMISSIONS = {
    "9774489": ("task4.sif", "syn74533864", "Methods"),
    "9774628": ("task4_geo.sif", "syn74533864", "Methods"),
    "9775957": ("task4_kfold5_mirror.sif", "syn74533864", "Methods"),
    "9775052": ("task4_ens3.sif", "syn74533865", "Open"),
    "9775071": ("task4_kfold3.sif", "syn74533865", "Open"),
    "9775956": ("task4_geo_mirror.sif", "syn74533865", "Open"),
}
TABLES = {"syn74533864": "Methods-T4 VAL leaderboard", "syn74533865": "Open-T4 VAL leaderboard"}


# ----------------------------------------------------------------------------- pure rule
def _isnan(x):
    try:
        return x is None or math.isnan(float(x))
    except (TypeError, ValueError):
        return True


def rank_r2(scored, ineligible=frozenset(), kfold3_ref=KFOLD3_REF):
    """scored: {name: (dsc, nsd)}; NaN/None = pending. ineligible: gate-failed names (never ranked).
    Returns the RECOMMENDATION dict. Raises on task4_ens5.sif anywhere, and on fewer than one scored artifact."""
    ineligible = set(ineligible or ())
    if ENS5 in scored or ENS5 in ineligible:
        raise ValueError("task4_ens5.sif is PERMANENTLY EXCLUDED (G-timing FAIL 136.91 s > 120 s): it is never ranked and never recommended")
    pending, excluded, eligible = [], [], {}
    for name, val in scored.items():
        if name in ineligible:
            excluded.append(name)
            continue
        try:
            dsc, nsd = val
        except (TypeError, ValueError):
            pending.append(name)
            continue
        if _isnan(dsc) or _isnan(nsd):
            pending.append(name)                    # NaN is pending, never ranked with a default of 0
            continue
        eligible[name] = (float(dsc), float(nsd))
    if len(eligible) < 1:
        raise ValueError("fewer than one scored, eligible T4 artifact -- nothing to rank (pending=%r excluded=%r)" % (pending, excluded))

    def comp_rank(idx):
        vals = {n: v[idx] for n, v in eligible.items()}
        return {n: 1 + sum(1 for m, w in vals.items() if w > vals[n]) for n in vals}   # ties share the MIN rank

    dsc_rank, nsd_rank = comp_rank(0), comp_rank(1)
    mean = {n: (dsc_rank[n] + nsd_rank[n]) / 2.0 for n in eligible}
    ranking = sorted(eligible, key=lambda n: (mean[n], -eligible[n][0], -eligible[n][1], n))
    best = min(mean.values())
    tied = sorted(n for n in eligible if mean[n] == best)
    reasons = []
    tie_rule_applied = False
    if len(tied) == 1:
        recommendation = tied[0]
    elif KFOLD3 in tied:
        # THE pre-registered tie. R2 says "Ties -> keep the current presumptive task4_kfold3.sif", and the
        # incumbent is IN the tie set, so keeping it is literally what the rule prescribes.
        recommendation = KFOLD3
        tie_rule_applied = True
    else:
        # A tie among CHALLENGERS is NOT the pre-registered tie. Handing back kfold3 here (the pre-2026-08-15
        # behaviour, keyed on `KFOLD3 in eligible`) returned the third-place artifact with owner_call False and
        # an empty reasons list, while ranking[0] in the same JSON named a different artifact -- a defaulted
        # verdict that reads as a finding (commit 90f9338's postmortem). R2's tie clause does not reach this
        # case, so there is NO recommendation: it is an owner call with every number reported.
        recommendation = None
        tie_rule_applied = True
        reasons.append(
            "mean-rank TIE among challengers %r at mean rank %s, and %s is NOT in the tie set (its mean rank is "
            "%s) -- R2's tie clause ('Ties -> keep the current presumptive %s') covers only a tie the incumbent "
            "is IN. NO recommendation is issued: OWNER call with all numbers reported (see ranking, mean_ranks "
            "and pairwise_vs_kfold3)." % (tied, best, KFOLD3, mean.get(KFOLD3), KFOLD3))

    ref = eligible.get(KFOLD3, tuple(kfold3_ref))
    pairwise = {}
    for n, (d, s) in eligible.items():
        if n == KFOLD3:
            continue
        beats_both = d > ref[0] and s > ref[1]
        below = d <= ref[0] and s <= ref[1]
        pairwise[n] = {"dsc": d, "nsd": s, "delta_dsc": round(d - ref[0], 6), "delta_nsd": round(s - ref[1], 6),
                       "beats_both": beats_both, "split": (not beats_both) and (not below), "below": below}
    for n, p in pairwise.items():
        if p["split"]:
            reasons.append("%s beats kfold3 on ONE metric only (dsc %+.6f, nsd %+.6f) -> Reading 2: owner call with both numbers" % (n, p["delta_dsc"], p["delta_nsd"]))
    if recommendation is None and KFOLD3 not in eligible:
        reasons.append("%s is absent from the ranked input entirely, so the incumbent's numbers above come from the "
                       "KFOLD3_REF constant (%.6f / %.6f), not from a live row" % (KFOLD3, ref[0], ref[1]))
    dominating = sorted(n for n in tied if pairwise.get(n, {}).get("beats_both") is True)
    if recommendation is None and dominating:
        reasons.append("every tied challenger %r ALSO meets Reading 2's supersede condition against %s "
                       "(DSC > %.6f AND NSD > %.6f) -- the supersede condition is met more than once, which "
                       "Reading 2 does not adjudicate; the owner picks between them" % (dominating, KFOLD3, ref[0], ref[1]))
    if recommendation not in (None, KFOLD3) and not pairwise.get(recommendation, {}).get("beats_both", False):
        reasons.append("R2 lowest mean rank is %s but it does not beat kfold3 on BOTH metrics -> R2 and Reading 2 disagree, owner call" % recommendation)
    return {
        "label": LABEL,
        "rules": {"R2": R2_TEXT, "Reading 2": READING2_TEXT},
        "rules_source": RULES_SOURCE,
        "kfold3_reference": {"dsc": ref[0], "nsd": ref[1], "source": "live kfold3 row" if KFOLD3 in eligible else "KFOLD3_REF constant (kfold3 not in input)"},
        "mean_ranks": {n: {"dsc": eligible[n][0], "nsd": eligible[n][1], "dsc_rank": dsc_rank[n], "nsd_rank": nsd_rank[n],
                           "mean_rank": mean[n]} for n in eligible},
        "ranking": ranking,
        "tie_set": tied,
        "recommendation": recommendation,
        "tie_rule_applied": tie_rule_applied,
        "pairwise_vs_kfold3": pairwise,
        "pending": sorted(pending),
        "excluded": sorted(excluded),
        "owner_call": bool(reasons),
        "owner_call_reasons": reasons,
    }


def mark_partial_read(result, scored):
    """Pure core, no I/O. R2 ranks ALL of our SCORED T4 artifacts; a read that saw only some of them -- or
    that never saw the INCUMBENT -- is not that input. rank_r2 raises only when NOTHING is rankable, so with
    one row readable and the other five pending it returned a clean "supersede kfold3" verdict, owner_call
    False, reasons [], from a read that had never seen kfold3. The runbook already states the rule ("If
    either mirror is still `pending`, R2 CANNOT yet be applied ... never substitute a partial ranking");
    this encodes it. The ranking is still reported -- it is informative -- but it is stamped PARTIAL and
    forced to an owner call, never a quiet recommendation."""
    pairs = scored or {}
    unread = []
    for name in sorted(pairs):
        v = pairs[name]
        try:
            dsc, nsd = v
        except (TypeError, ValueError):
            unread.append(name)
            continue
        if _isnan(dsc) or _isnan(nsd):
            unread.append(name)
    kfold3_read = KFOLD3 in pairs and KFOLD3 not in unread
    if not unread and kfold3_read:
        result["read"] = "COMPLETE"
        return result
    result["read"] = "PARTIAL"
    result["owner_call"] = True
    reasons = list(result.get("owner_call_reasons") or [])
    if unread:
        reasons.append("R2 is NOT applicable on a PARTIAL read: %d of %d T4 artifacts are unscored (%r). R2 ranks "
                       "ALL of our SCORED artifacts and the runbook's rule is HOLD -- never substitute a partial "
                       "ranking for the pre-registered one." % (len(unread), len(pairs), unread))
    if not kfold3_read:
        reasons.append("the INCUMBENT %s was not read in this pass, so every 'beats kfold3' statement above is "
                       "measured against the KFOLD3_REF constant rather than a live row -- a supersede claim from "
                       "a read that never saw the incumbent is not a finding." % KFOLD3)
    result["owner_call_reasons"] = reasons
    return result


# ----------------------------------------------------------------------------- live table read
def _token():
    tok = os.environ.get("SYNAPSE_AUTH_TOKEN", "")
    if not tok:
        sys.exit("SYNAPSE_AUTH_TOKEN is not set in the environment -- never pass it on argv")
    return tok


def _http(method, path, token, body=None):
    headers = {"Authorization": "Bearer " + token, "Accept": "application/json"}
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(BASE + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_S) as resp:
            return None, resp.status, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        try:
            text = e.read().decode("utf-8", "replace")
        except Exception:
            text = ""
        return None, e.code, text
    except (urllib.error.URLError, OSError, ValueError) as e:
        return "%s: %s" % (type(e).__name__, e), None, None


def query_table(table_id, sub_ids, token):
    """Async table query restricted to our submission ids. Returns {"rows": [...], "error": str|None, "sql": str}."""
    sql = "SELECT id, DSC, NSD, status, modifiedOn FROM %s WHERE id IN (%s)" % (table_id, ", ".join(sub_ids))
    body = {"concreteType": "org.sagebionetworks.repo.model.table.QueryBundleRequest",
            "entityId": table_id, "query": {"sql": sql}, "partMask": 1}
    terr, st, text = _http("POST", "/entity/%s/table/query/async/start" % table_id, token, body)
    if terr or st not in (200, 201):
        return {"rows": [], "error": "async/start failed: transport=%s http=%s body=%s" % (terr, st, (text or "")[:300]), "sql": sql}
    try:
        tokn = json.loads(text)["token"]
    except Exception:
        return {"rows": [], "error": "async/start returned no token: %s" % (text or "")[:300], "sql": sql}
    t0 = time.time()
    while True:
        terr, st, text = _http("GET", "/entity/%s/table/query/async/get/%s" % (table_id, tokn), token)
        if terr:
            return {"rows": [], "error": "async/get transport error: %s" % terr, "sql": sql}
        doc = None
        try:
            doc = json.loads(text) if text else None
        except ValueError:
            doc = None
        if st == 202 or (isinstance(doc, dict) and doc.get("jobState") == "PROCESSING"):
            if time.time() - t0 > LIVE_POLL_CAP_S:
                return {"rows": [], "error": "INDETERMINATE: async query still PROCESSING after %ss" % LIVE_POLL_CAP_S, "sql": sql}
            time.sleep(2)
            continue
        if st not in (200, 201) or not isinstance(doc, dict):      # Synapse answers the finished job with 201 (observed 8/15) or 200
            return {"rows": [], "error": "async/get http=%s body=%s" % (st, (text or "")[:300]), "sql": sql}
        # A 200/201 whose body carries no queryResult object is a malformed-but-successful answer: an
        # UNKNOWN, not "this table has no rows for us". Reporting it as {"rows": []} made every row read
        # ROW_ABSENT (a fact) instead of INDETERMINATE.
        if not isinstance(doc.get("queryResult"), dict):
            return {"rows": [], "sql": sql,
                    "error": "INDETERMINATE: http=%s succeeded but the body carries no queryResult object "
                             "(body=%s) -- a malformed-but-successful answer is an unknown, never 'no rows'"
                             % (st, (text or "")[:200])}
        qr = (doc.get("queryResult") or {}).get("queryResults") or {}
        headers = [h.get("name") for h in qr.get("headers", [])]
        rows = []
        for r in qr.get("rows", []):
            rows.append(dict(zip(headers, r.get("values", []))))
        return {"rows": rows, "error": None, "sql": sql}


def _num(x):
    if x is None:
        return float("nan")
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _epoch_ms_to_utc(v):
    try:
        ms = int(v)
        return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.") + "%03dZ" % (ms % 1000)
    except (TypeError, ValueError):
        return v


def live_read(token):
    per_table = {}
    scored, table_rows, notes = {}, {}, []
    for table_id in ("syn74533864", "syn74533865"):
        ids = sorted(k for k, v in SUBMISSIONS.items() if v[1] == table_id)
        res = query_table(table_id, ids, token)
        per_table[table_id] = {"description": TABLES[table_id], "sql": res["sql"], "error": res["error"], "n_rows": len(res["rows"])}
        seen = set()
        for r in res["rows"]:
            sid = str(r.get("id"))
            if sid not in SUBMISSIONS:
                continue                            # never map by name; ignore anything not in our fixed table
            art = SUBMISSIONS[sid][0]
            dsc, nsd, status = _num(r.get("DSC")), _num(r.get("NSD")), r.get("status")
            row = {"submission_id": sid, "table": table_id, "track": SUBMISSIONS[sid][2], "status": status,
                   "DSC": None if math.isnan(dsc) else dsc, "NSD": None if math.isnan(nsd) else nsd,
                   "modifiedOn_utc": _epoch_ms_to_utc(r.get("modifiedOn"))}
            if math.isnan(dsc) or math.isnan(nsd):
                row["read"] = "PENDING_TABLE_LAG" if status == "SCORED" else "PENDING"
            else:
                row["read"] = "SCORED"
            table_rows[art] = row
            scored[art] = (dsc, nsd)
            seen.add(sid)
        for sid in ids:
            if sid not in seen:
                art = SUBMISSIONS[sid][0]
                table_rows[art] = {"submission_id": sid, "table": table_id, "track": SUBMISSIONS[sid][2],
                                   "status": None, "DSC": None, "NSD": None, "read": "INDETERMINATE" if res["error"] else "ROW_ABSENT"}
                scored[art] = (float("nan"), float("nan"))
                notes.append("%s (%s) not returned by %s%s" % (art, sid, table_id, (": " + res["error"]) if res["error"] else ""))
    return scored, table_rows, per_table, notes


# ----------------------------------------------------------------------------- selftest
def run_selftest():
    results = []

    def check(name, fn):
        try:
            ok = bool(fn())
        except Exception as e:
            ok = False
            print("[selftest] %s raised %s: %s" % (name, type(e).__name__, e))
        results.append((name, ok))
        print("[selftest] %s: %s" % (name, "PASS" if ok else "FAIL"))

    NaN = float("nan")
    four = {"task4_kfold3.sif": (0.403189, 0.627227), "task4_geo.sif": (0.388877, 0.618467),
            "task4_ens3.sif": (0.384234, 0.614475), "task4.sif": (0.363024, 0.582692)}
    with_pending = dict(four); with_pending.update({"task4_geo_mirror.sif": (NaN, NaN), "task4_kfold5_mirror.sif": (NaN, NaN)})

    def case_a():
        r = rank_r2(with_pending)
        mr = {n: v["mean_rank"] for n, v in r["mean_ranks"].items()}
        return (mr == {"task4_kfold3.sif": 1.0, "task4_geo.sif": 2.0, "task4_ens3.sif": 3.0, "task4.sif": 4.0}
                and r["recommendation"] == "task4_kfold3.sif" and r["pending"] == ["task4_geo_mirror.sif", "task4_kfold5_mirror.sif"]
                and r["label"].startswith("RECOMMENDATION") and "R2" in r["rules"] and "Reading 2" in r["rules"] and r["rules_source"]["R2"])
    check("(a) four corrected scores -> kfold3 1.0 / geo 2.0 / ens3 3.0 / task4 4.0, recommend kfold3, mirrors pending", case_a)

    def case_b():
        d = dict(four); d["task4_geo_mirror.sif"] = (0.41, 0.63)
        r = rank_r2(d)
        return (r["mean_ranks"]["task4_geo_mirror.sif"]["mean_rank"] == 1.0 and r["recommendation"] == "task4_geo_mirror.sif"
                and r["pairwise_vs_kfold3"]["task4_geo_mirror.sif"]["beats_both"] is True and r["owner_call"] is False)
    check("(b) geo_mirror (0.41, 0.63) -> mean rank 1.0, recommended, beats_both", case_b)

    def case_c():
        # NOTE: the plan's literal example (0.41, 0.62) actually ranks NSD 2nd (0.62 > geo's 0.618467) and lands in an
        # exact 1.5/1.5 tie with kfold3 (that is case (d)'s territory, checked as (c') below). 0.617 realises the
        # structure the plan describes: DSC rank 1 / NSD rank 3 (below geo, above ens3) -> mean 2.0 vs kfold3's 1.5.
        d = dict(four); d["task4_kfold5_mirror.sif"] = (0.41, 0.617)
        r = rank_r2(d)
        m = r["mean_ranks"]
        return (m["task4_kfold5_mirror.sif"]["dsc_rank"] == 1 and m["task4_kfold5_mirror.sif"]["nsd_rank"] == 3
                and m["task4_kfold5_mirror.sif"]["mean_rank"] == 2.0 and m["task4_kfold3.sif"]["mean_rank"] == 1.5
                and r["recommendation"] == "task4_kfold3.sif" and r["tie_rule_applied"] is False
                and r["pairwise_vs_kfold3"]["task4_kfold5_mirror.sif"]["split"] is True
                and r["owner_call"] is True and "+0.006811" in json.dumps(r["owner_call_reasons"]) and "-0.010227" in json.dumps(r["owner_call_reasons"]))
    check("(c) kfold5_mirror (0.41, 0.617) -> DSC rank 1 / NSD rank 3 -> 2.0 vs kfold3 1.5 -> kfold3, split -> owner_call with both numbers", case_c)

    def case_c2():
        d = dict(four); d["task4_kfold5_mirror.sif"] = (0.41, 0.62)      # the plan's literal numbers: NSD rank 2 -> 1.5/1.5 tie
        r = rank_r2(d)
        m = r["mean_ranks"]
        return (m["task4_kfold5_mirror.sif"]["nsd_rank"] == 2 and m["task4_kfold5_mirror.sif"]["mean_rank"] == 1.5
                and r["recommendation"] == "task4_kfold3.sif" and r["tie_rule_applied"] is True
                and r["pairwise_vs_kfold3"]["task4_kfold5_mirror.sif"]["split"] is True and r["owner_call"] is True)
    check("(c') kfold5_mirror (0.41, 0.62) literal -> NSD rank 2 -> exact 1.5 tie -> kfold3 via tie rule, split -> owner_call", case_c2)

    def case_d():
        d = {"task4_kfold3.sif": (0.403189, 0.627227), "task4_x.sif": (0.41, 0.62)}   # ranks (2,1) vs (1,2): exact 1.5 tie
        r = rank_r2(d)
        return r["recommendation"] == "task4_kfold3.sif" and r["tie_rule_applied"] is True and r["mean_ranks"]["task4_x.sif"]["mean_rank"] == 1.5
    check("(d) exact mean-rank tie kfold3 vs X -> kfold3 (tie_rule_applied)", case_d)

    def case_e():
        d = dict(four); d["task4_bad.sif"] = (0.99, 0.99)
        r = rank_r2(d, ineligible={"task4_bad.sif"})
        return r["excluded"] == ["task4_bad.sif"] and "task4_bad.sif" not in r["mean_ranks"] and r["recommendation"] == "task4_kfold3.sif"
    check("(e) a gate-failed (ineligible) artifact is excluded from the ranking", case_e)

    def case_f():
        d = dict(four); d["task4_ens5.sif"] = (0.99, 0.99)
        try:
            rank_r2(d)
        except ValueError:
            pass
        else:
            return False
        try:
            rank_r2(four, ineligible={"task4_ens5.sif"})
        except ValueError:
            return True
        return False
    check("(f) task4_ens5.sif anywhere in the input RAISES", case_f)

    def case_g():
        d = dict(four); d["task4_geo_mirror.sif"] = (NaN, 0.63); d["task4_kfold5_mirror.sif"] = (0.41, None)
        r = rank_r2(d)
        return (r["pending"] == ["task4_geo_mirror.sif", "task4_kfold5_mirror.sif"] and "task4_geo_mirror.sif" not in r["mean_ranks"]
                and r["recommendation"] == "task4_kfold3.sif")
    check("(g) NaN/None for a name -> pending, never ranked with a default of 0", case_g)

    def case_h():
        for bad in ({}, {"task4_geo_mirror.sif": (NaN, NaN)}):
            try:
                rank_r2(bad)
            except ValueError:
                continue
            return False
        return True
    check("(h) fewer than one scored artifact RAISES", case_h)

    def case_i():
        # CR-03: two challengers STRICTLY DOMINATE kfold3 on both metrics and tie for rank 1. This is NOT the
        # pre-registered tie (kfold3 is not in the tie set). Before the fix this returned kfold3 -- the
        # THIRD-placed artifact -- with owner_call False and reasons [], while ranking[0] named a mirror.
        d = dict(four)
        d["task4_geo_mirror.sif"] = (0.45, 0.65)
        d["task4_kfold5_mirror.sif"] = (0.44, 0.66)
        r = rank_r2(d)
        m = {n: v["mean_rank"] for n, v in r["mean_ranks"].items()}
        return (m["task4_geo_mirror.sif"] == 1.5 and m["task4_kfold5_mirror.sif"] == 1.5 and m["task4_kfold3.sif"] == 3.0
                and r["tie_set"] == ["task4_geo_mirror.sif", "task4_kfold5_mirror.sif"] and KFOLD3 not in r["tie_set"]
                and r["recommendation"] is None and r["tie_rule_applied"] is True and r["owner_call"] is True
                and r["ranking"][0] == "task4_geo_mirror.sif"
                and r["pairwise_vs_kfold3"]["task4_geo_mirror.sif"]["beats_both"] is True
                and r["pairwise_vs_kfold3"]["task4_kfold5_mirror.sif"]["beats_both"] is True
                and "NOT in the tie set" in json.dumps(r["owner_call_reasons"])
                and "supersede condition is met more than once" in json.dumps(r["owner_call_reasons"]))
    check("(i) two challengers dominate kfold3 and tie for rank 1 -> NO recommendation, owner_call, kfold3 not in tie_set", case_i)

    def case_i2():
        # The starker shape: an exact duplicate score pair, both above the incumbent on both metrics.
        d = {"task4_kfold3.sif": (0.403189, 0.627227), "task4_geo_mirror.sif": (0.50, 0.70),
             "task4_kfold5_mirror.sif": (0.50, 0.70)}
        r = rank_r2(d)
        return (r["mean_ranks"]["task4_kfold3.sif"]["mean_rank"] == 3.0 and r["recommendation"] is None
                and r["owner_call"] is True and r["tie_rule_applied"] is True
                and r["tie_set"] == ["task4_geo_mirror.sif", "task4_kfold5_mirror.sif"])
    check("(i') identical dominating pairs -> still NO recommendation and owner_call, never a silent kfold3", case_i2)

    def case_i3():
        # The LEGITIMATE tie is untouched: when kfold3 IS in the tie set, R2's clause applies verbatim and the
        # challenger-tie reason must NOT appear.
        r = rank_r2({"task4_kfold3.sif": (0.403189, 0.627227), "task4_x.sif": (0.41, 0.62)})
        return (r["recommendation"] == KFOLD3 and r["tie_rule_applied"] is True and KFOLD3 in r["tie_set"]
                and "NOT in the tie set" not in json.dumps(r["owner_call_reasons"]))
    check("(i'') a tie the incumbent IS in still keeps kfold3 via R2's clause, with no challenger-tie reason", case_i3)

    def case_j():
        # WR-09: one row readable, the other five pending (the incumbent among them). Before the fix this
        # returned "supersede kfold3", owner_call False, reasons [], from a read that never saw kfold3.
        scored = {"task4_geo_mirror.sif": (0.41, 0.63)}
        for n_ in ("task4_kfold3.sif", "task4_geo.sif", "task4_ens3.sif", "task4.sif", "task4_kfold5_mirror.sif"):
            scored[n_] = (NaN, NaN)
        r = mark_partial_read(rank_r2(scored), scored)
        return (r["recommendation"] == "task4_geo_mirror.sif" and r["read"] == "PARTIAL" and r["owner_call"] is True
                and any("PARTIAL read" in x for x in r["owner_call_reasons"])
                and any("never saw the incumbent" in x for x in r["owner_call_reasons"])
                and r["kfold3_reference"]["source"].startswith("KFOLD3_REF constant"))
    check("(j) one row read, incumbent pending -> read PARTIAL, owner_call, both reasons named", case_j)

    def case_j2():
        # the mirrors pending is ALSO a partial read -- the runbook's HOLD case, now machine-stated
        r = mark_partial_read(rank_r2(with_pending), with_pending)
        return (r["read"] == "PARTIAL" and r["owner_call"] is True
                and any("2 of 6" in x for x in r["owner_call_reasons"])
                and not any("never saw the incumbent" in x for x in r["owner_call_reasons"]))
    check("(j') mirrors pending -> PARTIAL and owner_call, but the incumbent WAS read", case_j2)

    def case_j3():
        d = dict(four); d["task4_geo_mirror.sif"] = (0.41, 0.63); d["task4_kfold5_mirror.sif"] = (0.42, 0.64)
        r = mark_partial_read(rank_r2(d), d)
        return r["read"] == "COMPLETE" and r["owner_call"] is False and r["owner_call_reasons"] == []
    check("(j'') every artifact scored -> read COMPLETE and no partial-read owner call", case_j3)

    check("ranking convention: rank 1 = highest, ties share the MIN rank",
          lambda: [rank_r2({"a": (0.5, 0.5), "b": (0.5, 0.4), "task4_kfold3.sif": (0.4, 0.4)})["mean_ranks"][n]["dsc_rank"] for n in ("a", "b", "task4_kfold3.sif")] == [1, 1, 3])
    check("SUBMISSIONS: six fixed ids, three per table, kfold3 is Open 9775071",
          lambda: len(SUBMISSIONS) == 6 and sorted(k for k, v in SUBMISSIONS.items() if v[1] == "syn74533864") == ["9774489", "9774628", "9775957"]
          and SUBMISSIONS["9775071"][0] == KFOLD3)

    n_ok = sum(1 for _, p in results if p)
    n = len(results)
    ok = n_ok == n
    print(("SELFTEST OK %d/%d" if ok else "SELFTEST FAILED %d/%d") % (n_ok, n))
    return ok


# ----------------------------------------------------------------------------- main
def _emit(result, out_path, token=None):
    text = json.dumps(result, indent=1)
    if token and token in text:
        raise RuntimeError("REFUSING TO WRITE: token would leak into the output")
    print(text)
    if out_path:
        with open(out_path, "w") as f:
            f.write(text + "\n")
        print("wrote", out_path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--scores", help="JSON file {name: [dsc, nsd]} (NaN/null = pending)")
    ap.add_argument("--live", action="store_true", help="read our six T4 rows from the two leaderboard tables (token from env)")
    ap.add_argument("--ineligible", nargs="*", default=[], help="gate-failed artifact names to exclude")
    ap.add_argument("--out", help="write the result JSON here (never a committed path by default)")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if run_selftest() else 1)
    if args.scores:
        raw = json.load(open(args.scores))
        scored = {k: (v[0] if v else None, v[1] if v else None) for k, v in raw.items()}
        r = rank_r2(scored, ineligible=set(args.ineligible))
        mark_partial_read(r, scored)
        r["read_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        r["source"] = "transcribed scores from %s" % args.scores
        _emit(r, args.out)
        return
    if args.live:
        token = _token()
        scored, table_rows, per_table, notes = live_read(token)
        try:
            r = rank_r2(scored, ineligible=set(args.ineligible))
        except ValueError as e:
            # nothing rankable (a table read failed, or every row is pending): emit INDETERMINATE, never a default
            r = {"label": LABEL, "rules": {"R2": R2_TEXT, "Reading 2": READING2_TEXT}, "rules_source": RULES_SOURCE,
                 "recommendation": None, "read": "INDETERMINATE", "error": str(e), "mean_ranks": {}, "pairwise_vs_kfold3": {},
                 "pending": sorted(scored), "excluded": [], "owner_call": True,
                 "owner_call_reasons": ["live read produced nothing rankable: %s" % e]}
            r["read_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            r["source_tables"] = per_table
            r["table_rows"] = table_rows
            r["notes"] = notes
            _emit(r, args.out, token=token)
            sys.exit(2)
        mark_partial_read(r, scored)
        r["read_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        r["source_tables"] = per_table
        r["table_rows"] = table_rows
        r["notes"] = notes + ["scores read ONLY from the leaderboard tables by our fixed six submission ids; a SCORED status with NaN DSC/NSD is PENDING_TABLE_LAG, never a score",
                              "this output does NOT close the T4 row -- runbook step 2b, owner's call"]
        _emit(r, args.out, token=token)
        return
    ap.error("one of --selftest, --scores, --live is required")


if __name__ == "__main__":
    main()
