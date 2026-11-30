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

To store records somewhere else later (for example a database such as Supabase), replace
`_write` with code that inserts the same dict. Nothing else needs to change.

ALL DATA IS SYNTHETIC. Never log real patient data.
"""
import json
import os
import uuid
from datetime import datetime, timezone

_DEFAULT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "records", "notes.jsonl")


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
        "degraded": state.get("degraded", False),
        "model_path": state.get("model_path", []),
        "flags": state.get("flags", []),
        "evidence": state.get("evidence", []),
        "note": state.get("soap", {}),
        "transcript": state.get("transcript", ""),
        "trace": state.get("trace", []),
    }
    _write(record)
    return record


def _write(record):
    path = os.environ.get("CLINICAL_SCRIBE_AUDIT_LOG") or _DEFAULT
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_events(encounter_id=None):
    """All logged events, oldest first, optionally for one encounter only."""
    path = os.environ.get("CLINICAL_SCRIBE_AUDIT_LOG") or _DEFAULT
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        events = [json.loads(line) for line in f if line.strip()]
    return [e for e in events if encounter_id is None or e["encounter_id"] == encounter_id]
