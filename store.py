"""Patient record store: long-term memory for the scribe.

Holds, per patient: allergies, medications (active or stopped), conditions, and the signed
encounters. Backed by one SQLite file for now (records/scribe.db, git-ignored). Every function
here is the ONLY way the rest of the app touches patient data, so moving to a shared database
later (Supabase / Postgres, see schema.sql) means rewriting this file only.

Safety rules this module enforces:
- The AI never writes here. Records change only through apply_updates(), which needs the
  clinician who approved the change and the encounter it came from.
- Nothing is deleted. A stopped medication keeps its row with status "stopped"; every applied
  change is also kept in record_changes, so the history of the record itself is visible.

    python store.py seed     # create a few synthetic patients with history
    python store.py show P-0001

ALL DATA IS SYNTHETIC.
"""
import json
import os
import sqlite3
import sys
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_DB = os.path.join(ROOT, "records", "scribe.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS patients (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, dob TEXT, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS allergies (
    id INTEGER PRIMARY KEY AUTOINCREMENT, patient_id TEXT NOT NULL REFERENCES patients(id),
    substance TEXT NOT NULL, reaction TEXT, encounter_id TEXT, approved_by TEXT, recorded_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS medications (
    id INTEGER PRIMARY KEY AUTOINCREMENT, patient_id TEXT NOT NULL REFERENCES patients(id),
    name TEXT NOT NULL, dose TEXT, frequency TEXT, status TEXT NOT NULL CHECK (status IN ('active','stopped')),
    started_encounter TEXT, stopped_encounter TEXT, approved_by TEXT, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS conditions (
    id INTEGER PRIMARY KEY AUTOINCREMENT, patient_id TEXT NOT NULL REFERENCES patients(id),
    name TEXT NOT NULL, certainty TEXT NOT NULL DEFAULT 'confirmed',
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active','resolved')),
    encounter_id TEXT, approved_by TEXT, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS encounters (
    id TEXT PRIMARY KEY, patient_id TEXT NOT NULL REFERENCES patients(id), status TEXT NOT NULL,
    signed_by TEXT, decided_at TEXT NOT NULL, note_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS record_changes (
    id INTEGER PRIMARY KEY AUTOINCREMENT, patient_id TEXT NOT NULL REFERENCES patients(id),
    encounter_id TEXT, change_json TEXT NOT NULL, approved_by TEXT NOT NULL, applied_at TEXT NOT NULL);
"""


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _path():
    return os.environ.get("CLINICAL_SCRIBE_DB") or _DEFAULT_DB


def connect():
    path = _path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript(SCHEMA)
    return con


# --- patients --------------------------------------------------------------------------

def list_patients():
    with connect() as con:
        return [dict(r) for r in con.execute("SELECT * FROM patients ORDER BY id")]


def create_patient(name, dob=None):
    """Add a patient and return their new ID (P-0001, P-0002, ...)."""
    if not name or not name.strip():
        raise ValueError("a patient name is required")
    with connect() as con:
        n = con.execute("SELECT COUNT(*) FROM patients").fetchone()[0] + 1
        pid = f"P-{n:04d}"
        while con.execute("SELECT 1 FROM patients WHERE id = ?", (pid,)).fetchone():
            n += 1
            pid = f"P-{n:04d}"
        con.execute("INSERT INTO patients VALUES (?, ?, ?, ?)", (pid, name.strip(), dob, _now()))
    return pid


def get_record(patient_id):
    """Everything known about a patient, for the history panel and for reconciliation."""
    with connect() as con:
        p = con.execute("SELECT * FROM patients WHERE id = ?", (patient_id,)).fetchone()
        if p is None:
            raise KeyError(f"no patient {patient_id}")
        q = lambda sql: [dict(r) for r in con.execute(sql, (patient_id,))]
        return {
            "patient": dict(p),
            "allergies": q("SELECT * FROM allergies WHERE patient_id = ? ORDER BY id"),
            "active_meds": q("SELECT * FROM medications WHERE patient_id = ? AND status = 'active' ORDER BY id"),
            "stopped_meds": q("SELECT * FROM medications WHERE patient_id = ? AND status = 'stopped' ORDER BY id"),
            "conditions": q("SELECT * FROM conditions WHERE patient_id = ? AND status = 'active' ORDER BY id"),
            "encounters": q("SELECT id, status, signed_by, decided_at FROM encounters "
                            "WHERE patient_id = ? ORDER BY decided_at DESC"),
            "changes": q("SELECT * FROM record_changes WHERE patient_id = ? ORDER BY id DESC"),
        }


def save_encounter(patient_id, encounter_id, status, signed_by, note):
    """Keep the final note of a signed or declined encounter with the patient."""
    with connect() as con:
        con.execute("INSERT OR REPLACE INTO encounters VALUES (?, ?, ?, ?, ?, ?)",
                    (encounter_id, patient_id, status, signed_by, _now(), json.dumps(note)))


# --- applying approved changes ---------------------------------------------------------

def apply_updates(patient_id, encounter_id, updates, approved_by):
    """Apply clinician-approved changes to the record. Returns how many were applied.

    Each update is a dict with "action":
      add_allergy    substance, reaction
      start_med      name, dose, frequency
      change_med     name, dose, frequency   (the old active entry is stopped, a new one added)
      stop_med       name
      add_condition  name, certainty
    """
    if not approved_by or not approved_by.strip():
        raise ValueError("an approving clinician is required to change a patient record")
    now, applied = _now(), 0
    with connect() as con:
        if not con.execute("SELECT 1 FROM patients WHERE id = ?", (patient_id,)).fetchone():
            raise KeyError(f"no patient {patient_id}")
        for u in updates:
            a = u.get("action")
            if a == "add_allergy":
                con.execute("INSERT INTO allergies (patient_id, substance, reaction, encounter_id, approved_by, "
                            "recorded_at) VALUES (?,?,?,?,?,?)",
                            (patient_id, u["substance"], u.get("reaction"), encounter_id, approved_by, now))
            elif a in ("start_med", "change_med"):
                if a == "change_med":
                    con.execute("UPDATE medications SET status='stopped', stopped_encounter=?, updated_at=? "
                                "WHERE patient_id=? AND lower(name)=lower(?) AND status='active'",
                                (encounter_id, now, patient_id, u["name"]))
                con.execute("INSERT INTO medications (patient_id, name, dose, frequency, status, started_encounter, "
                            "approved_by, updated_at) VALUES (?,?,?,?, 'active', ?,?,?)",
                            (patient_id, u["name"], u.get("dose"), u.get("frequency"), encounter_id, approved_by, now))
            elif a == "stop_med":
                con.execute("UPDATE medications SET status='stopped', stopped_encounter=?, approved_by=?, updated_at=? "
                            "WHERE patient_id=? AND lower(name)=lower(?) AND status='active'",
                            (encounter_id, approved_by, now, patient_id, u["name"]))
            elif a == "add_condition":
                con.execute("INSERT INTO conditions (patient_id, name, certainty, encounter_id, approved_by, updated_at) "
                            "VALUES (?,?,?,?,?,?)",
                            (patient_id, u["name"], u.get("certainty", "confirmed"), encounter_id, approved_by, now))
            else:
                raise ValueError(f"unknown update action: {a}")
            con.execute("INSERT INTO record_changes (patient_id, encounter_id, change_json, approved_by, applied_at) "
                        "VALUES (?,?,?,?,?)", (patient_id, encounter_id, json.dumps(u), approved_by, now))
            applied += 1
    return applied


# --- synthetic seed data ---------------------------------------------------------------

def seed():
    """A few synthetic patients whose history makes reconciliation alerts visible."""
    if list_patients():
        return "already seeded"
    p1 = create_patient("Jordan Lee (synthetic)", "1968-04-12")
    apply_updates(p1, "seed", [
        {"action": "add_allergy", "substance": "penicillin", "reaction": "hives"},
        {"action": "start_med", "name": "lisinopril", "dose": "10 mg", "frequency": "daily"},
        {"action": "add_condition", "name": "high blood pressure"},
    ], approved_by="seed data")
    p2 = create_patient("Sam Patel (synthetic)", "1959-09-30")
    apply_updates(p2, "seed", [
        {"action": "add_allergy", "substance": "codeine", "reaction": "vomiting"},
        {"action": "start_med", "name": "ibuprofen", "dose": "400 mg", "frequency": "twice daily"},
        {"action": "start_med", "name": "atorvastatin", "dose": "20 mg", "frequency": "at night"},
        {"action": "add_condition", "name": "osteoarthritis of both knees"},
        {"action": "add_condition", "name": "high cholesterol"},
    ], approved_by="seed data")
    p3 = create_patient("Alex Kim (synthetic)", "1990-01-22")
    return f"seeded {p1}, {p2}, {p3}"


if __name__ == "__main__":
    if sys.argv[1:] == ["seed"]:
        print(seed())
    elif len(sys.argv) == 3 and sys.argv[1] == "show":
        print(json.dumps(get_record(sys.argv[2]), indent=2))
    else:
        sys.exit("usage: python store.py seed | python store.py show P-0001")
