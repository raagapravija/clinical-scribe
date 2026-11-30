"""A small web screen for the clinical scribe.

    streamlit run app.py

Paste a transcript, generate a draft SOAP note, see which statements the faithfulness check
flagged, edit them, re-check, and sign. The Sign button stays locked while any statement is
flagged or while the note has edits that have not been re-checked, so the screen enforces the
same rule as sign_note(): nothing unsupported reaches a signed note.

ALL DATA IS SYNTHETIC. Never paste a real patient transcript here.
"""
import os

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
except ImportError:
    pass

import streamlit as st

from scribe import run_scribe, sign_note, SECTIONS
from audit import log_event, new_encounter_id, read_events
from run import CLEAN_TRANSCRIPT, SHORT_TRANSCRIPT, FABRICATED_DRAFT, NEGATION_FLIP_DRAFT

SECTION_NAMES = {"S": "Subjective — what the patient reports",
                 "O": "Objective — exam findings and vitals",
                 "A": "Assessment — diagnosis or impression",
                 "P": "Plan — next steps"}

SAMPLES = {
    "Knee pain (clean)": (CLEAN_TRANSCRIPT, None),
    "Knee pain + made-up ear infection and drug (demo)": (CLEAN_TRANSCRIPT, FABRICATED_DRAFT),
    "Knee pain + flipped 'no fever' (demo)": (CLEAN_TRANSCRIPT, NEGATION_FLIP_DRAFT),
    "Short visit": (SHORT_TRANSCRIPT, None),
    "Write my own": ("", None),
}

st.set_page_config(page_title="Clinical scribe", page_icon="🩺", layout="wide")
ss = st.session_state
ss.setdefault("result", None)    # last pipeline state (what the check actually looked at)
ss.setdefault("signed", None)    # state after a sign attempt
ss.setdefault("version", 0)      # bumps on each new result, to reset the edit boxes
ss.setdefault("encounter_id", None)  # links all audit-log events for one note


def show_records():
    """Sidebar summary of the audit log. Called last, after any new event is written."""
    with records_box:
        st.divider()
        st.header("Saved records")
        events = read_events()
        signed = [e for e in events if e["event"] == "signed"]
        st.markdown(f"**{len(signed)}** signed note(s), **{len(events)}** event(s) logged")
        st.caption("Saved on this computer in `records/notes.jsonl`.")
        if ss.encounter_id:
            st.caption(f"This note's ID: `{ss.encounter_id}`")


def model_label(role):
    m = os.environ.get(f"CLINICAL_SCRIBE_{role}_MODEL") or os.environ.get("CLINICAL_SCRIBE_MODEL")
    return m or "offline / auto-detect"


def run(transcript, draft=None, event="generated"):
    if event == "generated":
        ss.encounter_id = new_encounter_id()
    with st.spinner("Writing and checking the note..."):
        ss.result = run_scribe(transcript, draft=draft)
    log_event(event, ss.encounter_id, ss.result, source="web")
    ss.signed = None
    ss.version += 1


def edited_note():
    """The note as it is in the edit boxes now: one statement per line."""
    v = ss.version
    return {s: [ln.strip() for ln in ss.get(f"edit_{s}_{v}", "").splitlines() if ln.strip()]
            for s in SECTIONS}


# --- sidebar ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Setup")
    st.markdown(f"**Writes the note:** `{model_label('EXTRACT')}`")
    st.markdown(f"**Checks the note:** `{model_label('JUDGE')}`")
    st.caption("Change models in `.env`, then restart the app.")
    records_box = st.container()   # filled in at the END, so counts include this click
    st.divider()
    st.warning("Synthetic data only. Never paste a real patient transcript.")

st.title("🩺 Clinical scribe")
st.caption("Transcript → draft SOAP note → faithfulness check → clinician review and sign-off")

# --- 1. input --------------------------------------------------------------------------
st.subheader("1. Transcript")
sample = st.selectbox("Start from a sample", list(SAMPLES))
sample_text, sample_draft = SAMPLES[sample]
transcript = st.text_area("One line per utterance, like `Patient: ...` or `Clinician: ...`",
                          value=sample_text, height=200, key=f"transcript_{sample}")
if sample_draft is not None:
    st.info("This demo checks a note written elsewhere (a planted mistake) against the transcript, "
            "instead of writing a new one.")

if st.button("Generate note", type="primary", disabled=not transcript.strip()):
    run(transcript, sample_draft)

res = ss.result
if res is None:
    show_records()
    st.stop()

# --- 2. note and flags -----------------------------------------------------------------
st.divider()
st.subheader("2. Draft note")

flags = res.get("flags", [])
if res.get("degraded"):
    st.warning("A configured model failed, so a step used the simple offline logic instead. "
               "Expect false alarms. See the trace below for the reason.")
if flags:
    st.error(f"**{len(flags)} statement(s) are not supported by the transcript.** "
             "Fix or delete them below, then re-check. Signing is locked until then.")
else:
    st.success("Every statement is supported by the transcript. Review it, then sign.")
if res.get("evidence"):
    st.caption("Each passed statement has a quote from the transcript as proof. The app "
               "confirms every quote really appears in the transcript before accepting it.")

flagged = {}
for f in flags:
    flagged.setdefault(f["section"], []).append(f)
proofs = {}
for e in res.get("evidence", []):
    proofs.setdefault(e["section"], []).append(e)

cols = st.columns(2)
for i, s in enumerate(SECTIONS):
    with cols[i % 2]:
        st.markdown(f"**{s} — {SECTION_NAMES[s].split(' — ')[1]}**")
        for f in flagged.get(s, []):
            st.markdown(f":red[⚠ **{f['statement']}**]  \n"
                        f":red[not supported: {', '.join(f['unsupported'])}]")
        st.text_area(SECTION_NAMES[s], value="\n".join(res["soap"].get(s, [])),
                     key=f"edit_{s}_{ss.version}", height=130, label_visibility="collapsed")
        if proofs.get(s):
            with st.expander(f"✓ Proof from transcript ({len(proofs[s])})"):
                for e in proofs[s]:
                    st.markdown(f"**{e['statement']}**  \n:green[“{e['quote']}”]")

current = edited_note()
has_edits = current != {s: list(res["soap"].get(s, [])) for s in SECTIONS}
if has_edits:
    st.info("You edited the note. Re-check it before signing.")
if st.button("Re-check edited note", disabled=not has_edits):
    run(res["transcript"], current, event="rechecked")
    st.rerun()

# --- 3. sign-off -----------------------------------------------------------------------
st.divider()
st.subheader("3. Clinician sign-off")
clinician = st.text_input("Clinician name", placeholder="e.g. Dr. Rao (synthetic)")
already_signed = bool(ss.signed and ss.signed["finalized"])
locked_reason = ("the note is already signed" if already_signed else
                 "open flags" if flags else
                 "unchecked edits" if has_edits else
                 "enter a clinician name" if not clinician.strip() else None)
if st.button("Sign note", type="primary", disabled=locked_reason is not None):
    ss.signed = sign_note(res, clinician=clinician.strip())
    log_event("signed" if ss.signed["finalized"] else "sign_refused",
              ss.encounter_id, ss.signed, source="web")
if locked_reason and not already_signed:
    st.caption(f"🔒 Signing locked: {locked_reason}.")

if ss.signed:
    if ss.signed["finalized"]:
        st.success(f"✅ Signed by {ss.signed['signed_by']}. The note is final.")
    else:
        st.error(f"Not signed: {ss.signed['status']}")

# --- trace -----------------------------------------------------------------------------
with st.expander("Trace (what each step did, and which model it used)"):
    final = ss.signed or res
    for line in final["trace"]:
        st.text(line)
    st.caption(f"status: {final['status']} · degraded: {final.get('degraded')} · "
               f"finalized: {final.get('finalized')}")

show_records()
