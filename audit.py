"""Audit log: a permanent record of every note the scribe generates, re-checks, or signs.

Each event is one JSON line appended to records/notes.jsonl (change the path with
CLINICAL_SCRIBE_AUDIT_LOG). Lines are only ever added, never edited or deleted, so the file
is a history: you can see the first draft, what was flagged, what the clinician changed,
and who signed it.

All events for one encounter share an `encounter_id`, so you can follow a note from draft
to signature:

    generated   -> the pipeline wrote (or verified) a draft note
    rechecked   -> the clinician edited the note and the check ran again
    signed      -> the clinician signed; the note is final
    sign_refused-> a sign attempt was blocked (open flags)
    declined    -> the clinician declined the draft, with a reason; it can never be signed
    record_updated -> after signing, the clinician approved changes to the patient record

TAMPER-EVIDENT: every line carries `prev_hash` (the fingerprint of the line before it) and
`hash` (the fingerprint of itself, including prev_hash). Editing, deleting, inserting or
reordering any earlier line breaks the chain, and `python audit.py verify` says where.
Lines written before the chain existed ("legacy") are covered too: the first chained line's
prev_hash is the fingerprint of everything above it.

Limits, stated plainly: this makes tampering DETECTABLE, not impossible. Someone who rewrites
the whole file and recomputes every hash, or who deletes lines from the END, is not caught by
the chain alone. To catch that, note down the head hash that `verify` prints (or keep it
somewhere else) and compare it later.

To store records somewhere else later (for example a database such as Supabase), replace
`_write` with code that inserts the same dict. Nothing else needs to change.

ALL DATA IS SYNTHETIC. Never log real patient data.
"""
import fcntl
import hashlib
import json
import os
import sys
import uuid
from datetime import datetime, timezone

_DEFAULT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "records", "notes.jsonl")
GENESIS = "0" * 64   # prev_hash of the very first line in an empty log


def _path():
    return os.environ.get("CLINICAL_SCRIBE_AUDIT_LOG") or _DEFAULT


def _fingerprint(record):
    """SHA-256 of the record (everything except its own `hash`), in a fixed key order."""
    body = {k: v for k, v in record.items() if k != "hash"}
    canonical = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def new_encounter_id():
    return uuid.uuid4().hex[:12]


def log_event(event, encounter_id, state, source):
    """Append one event for an encounter. Returns the record that was written."""
    record = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "event": event,
        "encounter_id": encounter_id,
        "source": source,                      # "web" or "cli"
        "status": state.get("status"),
        "finalized": state.get("finalized", False),
        "signed_by": state.get("signed_by"),
        "declined_by": state.get("declined_by"),
        "decline_reason": state.get("decline_reason"),
        "degraded": state.get("degraded", False),
        "model_path": state.get("model_path", []),
        "flags": state.get("flags", []),
        "evidence": state.get("evidence", []),
        "omissions": state.get("omissions", []),
        "completeness_checked": state.get("completeness_checked", False),
        "omissions_acknowledged": state.get("omissions_acknowledged", False),
        "patient_id": state.get("patient_id"),
        "entities": state.get("entities"),
        "alerts": state.get("alerts", []),
        "alerts_acknowledged": state.get("alerts_acknowledged", False),
        "proposed_updates": state.get("proposed_updates", []),
        "applied_updates": state.get("applied_updates", []),
        "note": state.get("soap", {}),
        "transcript": state.get("transcript", ""),
        "trace": state.get("trace", []),
    }
    _write(record)
    return record


def _write(record):
    """Append a record, chained to the line before it. Locked so two writers can't interleave."""
    path = _path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a+b") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            f.seek(0)
            existing = f.read()
            lines = [ln for ln in existing.split(b"\n") if ln.strip()]
            prev = GENESIS
            if lines:
                last = json.loads(lines[-1])
                # Chained log: link to the last line. Legacy log: link to ALL of it.
                prev = last["hash"] if "hash" in last else _sha(existing)
            record["prev_hash"] = prev
            record["hash"] = _fingerprint(record)
            f.seek(0, os.SEEK_END)
            f.write((json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8"))
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def verify_log(path=None):
    """Check the whole chain. Returns a report dict:

    ok          True if nothing was changed
    lines       number of lines checked
    legacy      lines from before the chain existed (protected by the first chained line)
    head_hash   hash of the last line: write it down to also catch deletions at the end
    problem     None, or (line_number, what is wrong) for the FIRST broken line
    """
    path = path or _path()
    report = {"ok": True, "lines": 0, "legacy": 0, "head_hash": GENESIS, "problem": None}
    if not os.path.exists(path):
        return report
    with open(path, "rb") as f:
        raw = f.read()
    prefix = b""            # raw bytes of all lines so far (for the legacy link)
    expected_prev = None    # set once the chain has started
    for n, line in enumerate(raw.split(b"\n"), start=1):
        if not line.strip():
            continue
        report["lines"] += 1

        def broken(why):
            report["ok"], report["problem"] = False, (n, why)
            return report
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            return broken("line is not valid JSON (edited by hand?)")
        if "hash" not in rec:
            if expected_prev is not None:
                return broken("line without a hash inside the chain (inserted?)")
            report["legacy"] += 1
        else:
            want_prev = expected_prev if expected_prev is not None else (
                _sha(prefix) if prefix else GENESIS)
            if rec.get("prev_hash") != want_prev:
                return broken("does not link to the line before it (a line was edited, "
                              "deleted, inserted or moved above this point)")
            if _fingerprint(rec) != rec["hash"]:
                return broken("contents changed after it was written")
            expected_prev = rec["hash"]
            report["head_hash"] = rec["hash"]
        prefix += line + b"\n"
    if expected_prev is None and prefix:   # legacy lines only: fingerprint them as a whole
        report["head_hash"] = _sha(prefix)
    return report


def read_events(encounter_id=None):
    """All logged events, oldest first, optionally for one encounter only."""
    path = _path()
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        events = [json.loads(line) for line in f if line.strip()]
    return [e for e in events if encounter_id is None or e["encounter_id"] == encounter_id]


if __name__ == "__main__":
    if sys.argv[1:] != ["verify"]:
        sys.exit("usage: python audit.py verify")
    r = verify_log()
    if r["ok"]:
        print(f"OK: log intact. {r['lines']} line(s) checked ({r['legacy']} legacy).")
        print(f"Head hash (write this down to detect deletions at the end later):\n  {r['head_hash']}")
    else:
        line, why = r["problem"]
        print(f"BROKEN at line {line}: {why}")
        sys.exit(1)
