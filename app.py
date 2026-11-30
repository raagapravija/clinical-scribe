"""Clinical Scribe: the review screen.

    streamlit run app.py

Left: the encounter transcript. Right: the AI-drafted SOAP note, with every check result shown
under the section it belongs to. At the bottom the clinician either SIGNS the note or DECLINES
it with a reason. Signing stays locked while any statement is unsupported, while edits have not
been re-checked, or while possible omissions have not been reviewed. Declining is always
possible. Every step is written to the tamper-evident audit log.

ALL DATA IS SYNTHETIC. Never paste a real patient transcript here.
"""
import html
import os

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
except ImportError:
    pass

import streamlit as st

from scribe import run_scribe, sign_note, decline_note, SECTIONS
import store
from memory import describe_update
from audit import log_event, new_encounter_id, read_events, verify_log
from run import CLEAN_TRANSCRIPT, SHORT_TRANSCRIPT, FABRICATED_DRAFT, NEGATION_FLIP_DRAFT

SECTION_NAMES = {"S": "Subjective", "O": "Objective", "A": "Assessment", "P": "Plan"}
SECTION_HINTS = {"S": "What the patient reports", "O": "Exam findings and vitals",
                 "A": "Diagnosis or impression", "P": "Treatment, orders, follow-up"}

REFILL_TRANSCRIPT = """\
Patient: I need a refill of my lisinopril.
Patient: I take 10 mg every morning and I have not missed any doses.
Patient: I am allergic to penicillin.
Clinician: Your blood pressure is 128 over 80 today.
Clinician: Your blood pressure is well controlled.
Clinician: I will refill lisinopril 10 mg daily for three months and order routine blood work.
"""
# A note that is TRUE but INCOMPLETE: it drops the penicillin allergy and the blood work.
REFILL_MISSING_DRAFT = {
    "S": ["Requests lisinopril refill; takes 10 mg every morning, no missed doses."],
    "O": ["BP 128/80."],
    "A": ["Blood pressure well controlled."],
    "P": ["Refill lisinopril 10 mg daily for 3 months."],
}

SINUS_TRANSCRIPT = """\
Patient: I have had a stuffy nose and pain over my cheeks for ten days.
Patient: Now I have a fever and thick green mucus.
Clinician: Your temperature is 100.8 and your cheeks are tender.
Clinician: This looks like a bacterial sinus infection.
Clinician: Start amoxicillin 500 mg three times a day for 10 days.
Clinician: Keep taking your lisinopril 10 mg every day.
Clinician: Come back if you are not better in a week.
"""
KNEE_FOLLOWUP_TRANSCRIPT = """\
Patient: My knees are worse this month, especially the right one.
Clinician: The right knee is swollen and tender, no redness.
Clinician: This is a flare of your knee osteoarthritis.
Clinician: Start naproxen 500 mg twice a day with food for two weeks.
Clinician: Come back in two weeks so we can see how the knee is doing.
"""

SAMPLES = {
    "Sinus infection (use patient P-0001)": (SINUS_TRANSCRIPT, None),
    "Knee follow-up (use patient P-0002)": (KNEE_FOLLOWUP_TRANSCRIPT, None),
    "Knee pain": (CLEAN_TRANSCRIPT, None),
    "Knee pain, draft with a fabricated diagnosis and drug": (CLEAN_TRANSCRIPT, FABRICATED_DRAFT),
    "Knee pain, draft that reverses 'no fever'": (CLEAN_TRANSCRIPT, NEGATION_FLIP_DRAFT),
    "Medication refill, draft missing the allergy and labs": (REFILL_TRANSCRIPT, REFILL_MISSING_DRAFT),
    "Short visit": (SHORT_TRANSCRIPT, None),
    "Blank transcript": ("", None),
}

CSS = """
<style>
:root {
  --ink: #1B1F24; --muted: #5B6470; --faint: #8A929C; --line: #DADEE3; --panel: #F5F6F8;
  --accent: #1F4E5F; --red: #A4262C; --red-bg: #FBF4F4; --amber: #7A5200; --amber-bg: #FBF7EE;
  --green: #2E6B3F;
}
header[data-testid="stHeader"], footer, #MainMenu, [data-testid="stToolbar"],
[data-testid="stDecoration"], [data-testid="stStatusWidget"] { display: none !important; }
.block-container { padding-top: 1.2rem; padding-bottom: 3rem; max-width: 1320px; }
html, body, [class*="css"] { font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue",
  "Segoe UI", Arial, sans-serif; color: var(--ink); }
h1, h2, h3 { letter-spacing: -0.01em; }

.topbar { display: flex; justify-content: space-between; align-items: flex-end;
  border-bottom: 1px solid var(--line); padding-bottom: 10px; margin-bottom: 18px; }
.brand { font-size: 20px; font-weight: 650; color: var(--ink); }
.brand small { display: block; font-size: 12px; font-weight: 400; color: var(--muted); margin-top: 2px; }

.label { font-size: 11px; letter-spacing: .08em; text-transform: uppercase; color: var(--muted);
  font-weight: 600; margin: 0 0 6px; }
.section-head { display: flex; justify-content: space-between; align-items: baseline;
  margin: 14px 0 4px; }
.section-head span { font-size: 14px; font-weight: 600; }
.section-head em { font-style: normal; font-size: 12px; color: var(--faint); }

.status { display: inline-block; font-size: 11px; letter-spacing: .06em; text-transform: uppercase;
  padding: 3px 8px; border-radius: 3px; border: 1px solid; font-weight: 600; }
.status.red { color: var(--red); border-color: var(--red); }
.status.amber { color: var(--amber); border-color: var(--amber); }
.status.green { color: var(--green); border-color: var(--green); }
.status.grey { color: var(--muted); border-color: var(--line); }
.statusline { display: flex; align-items: center; gap: 12px; margin: 2px 0 6px; }
.statusline p { margin: 0; font-size: 13px; color: var(--muted); }

.issue { border-left: 3px solid var(--red); background: var(--red-bg); padding: 7px 11px;
  margin: 4px 0 6px; font-size: 13px; line-height: 1.45; }
.issue.amber { border-left-color: var(--amber); background: var(--amber-bg); }
.issue .k { font-size: 11px; letter-spacing: .06em; text-transform: uppercase; font-weight: 600; }
.issue.red .k { color: var(--red); } .issue.amber .k { color: var(--amber); }
.issue .why { color: var(--muted); font-size: 12px; }
.evid { font-size: 12.5px; line-height: 1.45; padding: 5px 0; border-bottom: 1px solid var(--line); }
.evid:last-child { border-bottom: none; }
.evid q { color: var(--green); }
.note-line, .stMarkdown p.note-line { font-size: 13px !important; color: var(--muted); margin: 6px 0;
  line-height: 1.5; }
.trace { font-family: ui-monospace, Menlo, monospace; font-size: 11.5px; color: var(--muted);
  white-space: pre-wrap; line-height: 1.55; }
.decision { border: 1px solid var(--line); padding: 14px 16px 6px; background: var(--panel);
  border-radius: 4px; margin-top: 8px; }
.final { border: 1px solid var(--line); border-left: 3px solid var(--accent); padding: 10px 14px;
  font-size: 13.5px; margin-top: 10px; background: #fff; }
div.stButton > button { border-radius: 4px; font-weight: 600; }
.hist { border: 1px solid var(--line); border-radius: 4px; padding: 10px 12px; margin: 4px 0 14px;
  font-size: 12.5px; line-height: 1.5; background: var(--panel); }
.hist .row { display: flex; gap: 10px; padding: 3px 0; border-bottom: 1px solid var(--line); }
.hist .row:last-child { border-bottom: none; }
.hist .k { width: 92px; flex: none; color: var(--muted); font-size: 11px; letter-spacing: .06em;
  text-transform: uppercase; font-weight: 600; padding-top: 1px; }
.hist .allergy { color: var(--red); font-weight: 600; }
.issue.grey { border-left-color: var(--line); background: var(--panel); }
.issue.grey .k { color: var(--muted); }
textarea { font-size: 13.5px !important; line-height: 1.5 !important; }
[data-testid="stExpander"] details { border-radius: 4px; border-color: var(--line); }
</style>
"""

st.set_page_config(page_title="Clinical Scribe", layout="wide", initial_sidebar_state="collapsed")
st.markdown(CSS, unsafe_allow_html=True)

ss = st.session_state
ss.setdefault("result", None)        # last pipeline state (what the checks looked at)
ss.setdefault("decision", None)      # state after the clinician signed, declined, or was refused
ss.setdefault("version", 0)          # bumps on each new result, to reset the edit boxes
ss.setdefault("encounter_id", None)  # links all audit-log events for one note
ss.setdefault("applied", None)       # record updates applied after signing (list), or None
store.seed()                         # synthetic patients with history, created once

e = html.escape


def model_label(role):
    m = os.environ.get(f"CLINICAL_SCRIBE_{role}_MODEL") or os.environ.get("CLINICAL_SCRIBE_MODEL")
    return m or "offline"


def run(transcript, draft=None, event="generated", patient_id=None):
    if event == "generated":
        ss.encounter_id = new_encounter_id()
        ss.applied = None
    with st.spinner("Drafting and checking the note"):
        ss.result = run_scribe(transcript, draft=draft, patient_id=patient_id)
    log_event(event, ss.encounter_id, ss.result, source="web")
    ss.decision = None
    ss.version += 1


def edited_note(res):
    """The note as it is in the edit boxes now: one statement per line.

    A box that has not been drawn yet for this draft counts as unchanged (its draft lines).
    """
    v = ss.version
    out = {}
    for s in SECTIONS:
        key = f"edit_{s}_{v}"
        if key in ss:
            out[s] = [ln.strip() for ln in ss[key].splitlines() if ln.strip()]
        else:
            out[s] = list(res["soap"].get(s, []))
    return out


def status_of(res, decision, has_edits):
    """(css class, label, explanation) for the current note."""
    if decision and decision.get("declined_by"):
        return "grey", "Declined", f"Declined by {decision['declined_by']}. This draft will not be signed."
    if decision and decision.get("finalized"):
        return "green", "Signed", f"Signed by {decision['signed_by']}. The note is final."
    if res.get("flags"):
        n = len(res["flags"])
        return "red", "Blocked", f"{n} statement{'s' if n != 1 else ''} not supported by the transcript."
    if any(a["severity"] == "block" for a in res.get("alerts", [])):
        return "red", "Conflict", "The note conflicts with the patient record. See Patient record check."
    if has_edits:
        return "amber", "Edited", "Re-check the edited note before signing."
    if res.get("omissions"):
        n = len(res["omissions"])
        return "amber", "Needs review", f"{n} critical fact{'s' if n != 1 else ''} may be missing from the note."
    return "green", "Ready", "Every statement is supported by the transcript."


# --- top bar -----------------------------------------------------------------------------
st.markdown('<div class="topbar"><div class="brand">Clinical Scribe<small>AI-drafted visit notes, '
            'checked and signed by a clinician</small></div></div>', unsafe_allow_html=True)

left, right = st.columns([5, 7], gap="large")

# --- left: transcript --------------------------------------------------------------------
def history_panel(rec):
    allergies = ", ".join(f'<span class="allergy">{e(a["substance"])}</span>'
                          + (f' ({e(a["reaction"])})' if a.get("reaction") else "")
                          for a in rec["allergies"]) or "None recorded"
    meds = "<br>".join(e(f'{m["name"]} {m.get("dose") or ""} {m.get("frequency") or ""}'.strip())
                       for m in rec["active_meds"]) or "None recorded"
    conds = "<br>".join(e(c["name"] + (" (possible)" if c["certainty"] == "possible" else ""))
                        for c in rec["conditions"]) or "None recorded"
    visits = "<br>".join(e(f'{v["decided_at"][:10]}  {v["status"].replace("_", " ")}'
                           + (f' by {v["signed_by"]}' if v.get("signed_by") else ""))
                         for v in rec["encounters"][:5]) or "No previous visits"
    stopped = ", ".join(e(m["name"]) for m in rec["stopped_meds"])
    rows = [("Allergies", allergies), ("Medications", meds), ("Conditions", conds)]
    if stopped:
        rows.append(("Stopped", stopped))
    rows.append(("Visits", visits))
    st.markdown('<div class="hist">' + "".join(f'<div class="row"><span class="k">{k}</span><span>{v}</span></div>'
                                               for k, v in rows) + "</div>", unsafe_allow_html=True)


with left:
    st.markdown('<p class="label">Patient</p>', unsafe_allow_html=True)
    patients = store.list_patients()
    options = ["No patient selected"] + [f'{p["id"]}  {p["name"]}' for p in patients]
    if "pending_patient" in ss:   # set by "Create patient" on the previous run
        ss.patient_choice = ss.pop("pending_patient")
    choice = st.selectbox("Patient", options, label_visibility="collapsed", key="patient_choice")
    patient_id = None if choice == options[0] else choice.split()[0]
    if ss.get("patient_for_result") != patient_id:
        ss.result, ss.decision, ss.applied = None, None, None   # never show a draft under the wrong patient
        ss.patient_for_result = patient_id
    if patient_id:
        history_panel(store.get_record(patient_id))
    else:
        st.markdown('<p class="note-line">Without a patient, the note is checked against the transcript '
                    'only, with no medication or allergy history.</p>', unsafe_allow_html=True)
    with st.expander("Add a new patient"):
        new_name = st.text_input("Full name", key="new_name", placeholder="Synthetic name only")
        new_dob = st.text_input("Date of birth", key="new_dob", placeholder="YYYY-MM-DD")
        if st.button("Create patient", disabled=not new_name.strip()):
            pid = store.create_patient(new_name, new_dob or None)
            ss.pending_patient = f"{pid}  {new_name.strip()}"
            st.rerun()

    st.markdown('<p class="label" style="margin-top:6px">Encounter transcript</p>', unsafe_allow_html=True)
    sample = st.selectbox("Load a sample encounter", list(SAMPLES), label_visibility="collapsed")
    sample_text, sample_draft = SAMPLES[sample]
    transcript = st.text_area("Transcript", value=sample_text, height=420, key=f"transcript_{sample}",
                              label_visibility="collapsed",
                              placeholder="One line per speaker turn, for example\nPatient: ...\nClinician: ...")
    if sample_draft is not None:
        st.markdown('<p class="note-line">This sample checks a draft written elsewhere against the '
                    'transcript, instead of drafting a new one.</p>', unsafe_allow_html=True)
    if st.button("Draft note", type="primary", disabled=not transcript.strip(), use_container_width=True):
        run(transcript, sample_draft, patient_id=patient_id)
        st.rerun()   # redraw from the top so the header shows the new encounter ID

res = ss.result

# --- right: draft note -------------------------------------------------------------------
with right:
    st.markdown('<p class="label">Draft note</p>', unsafe_allow_html=True)
    if res is None:
        st.markdown('<p class="note-line">Load or paste a transcript, then choose Draft note. '
                    'The draft and every check result will appear here.</p>', unsafe_allow_html=True)
    else:
        decision = ss.decision
        decided = bool(decision and (decision.get("finalized") or decision.get("declined_by")))
        current = edited_note(res)
        has_edits = current != {s: list(res["soap"].get(s, [])) for s in SECTIONS}
        cls, label, text = status_of(res, decision, has_edits)
        st.markdown(f'<div class="statusline"><span class="status {cls}">{e(label)}</span>'
                    f'<p>{e(text)}</p></div>', unsafe_allow_html=True)
        if res.get("degraded"):
            st.markdown('<div class="issue amber"><span class="k">Degraded check</span><br>A configured '
                        'model failed and a step used the offline backup, which raises many false alarms. '
                        'The reason is in the audit trail below.</div>', unsafe_allow_html=True)

        flagged, proofs = {}, {}
        for f in res.get("flags", []):
            flagged.setdefault(f["section"], []).append(f)
        for ev in res.get("evidence", []):
            proofs.setdefault(ev["section"], []).append(ev)

        for s in SECTIONS:
            st.markdown(f'<div class="section-head"><span>{SECTION_NAMES[s]}</span>'
                        f'<em>{SECTION_HINTS[s]}</em></div>', unsafe_allow_html=True)
            lines = res["soap"].get(s, [])
            st.text_area(SECTION_NAMES[s], value="\n".join(lines), key=f"edit_{s}_{ss.version}",
                         height=max(68, 26 * len(lines) + 30), label_visibility="collapsed",
                         disabled=decided)
            for f in flagged.get(s, []):
                st.markdown(f'<div class="issue red"><span class="k">Not supported</span><br>'
                            f'{e(f["statement"])}<br><span class="why">{e("; ".join(f["unsupported"]))}'
                            f'</span></div>', unsafe_allow_html=True)
            if proofs.get(s):
                with st.expander(f"Evidence from transcript ({len(proofs[s])})"):
                    st.markdown("".join(f'<div class="evid">{e(p["statement"])}<br>'
                                        f'<q>{e(p["quote"])}</q></div>' for p in proofs[s]),
                                unsafe_allow_html=True)

        omissions = res.get("omissions", [])
        st.markdown('<div class="section-head"><span>Completeness</span>'
                    '<em>Allergies, medications, diagnosis, plan, warnings</em></div>',
                    unsafe_allow_html=True)
        if omissions:
            for o in omissions:
                st.markdown(f'<div class="issue amber"><span class="k">Possibly missing: '
                            f'{e(o["category"])}</span><br>{e(o["fact"])}<br><span class="why">'
                            f'{e(o["why"]).capitalize()}. Transcript: "{e(o["quote"].rstrip("."))}"'
                            f'</span></div>', unsafe_allow_html=True)
        elif res.get("completeness_checked"):
            st.markdown('<p class="note-line">Every critical fact found in the transcript is in the note.</p>',
                        unsafe_allow_html=True)
        else:
            st.markdown('<p class="note-line">Not checked (requires a checking model). Review the note '
                        'for missing allergies, medications and plan items manually.</p>',
                        unsafe_allow_html=True)

        alerts = res.get("alerts", [])
        blocking = [a for a in alerts if a["severity"] == "block"]
        if res.get("patient_id"):
            st.markdown(f'<div class="section-head"><span>Patient record check</span>'
                        f'<em>Against the record of {e(res["patient_id"])}</em></div>', unsafe_allow_html=True)
            if res.get("entities") is None:
                st.markdown('<p class="note-line">Not checked (requires a checking model).</p>', unsafe_allow_html=True)
            elif not alerts:
                st.markdown('<p class="note-line">No conflicts with the patient record.</p>', unsafe_allow_html=True)
            names = {"block": ("red", "Conflict"), "warn": ("amber", "Warning"), "info": ("grey", "Note")}
            for a in alerts:
                cls, word = names[a["severity"]]
                st.markdown(f'<div class="issue {cls}"><span class="k">{word}: {e(a["kind"].replace("_", " "))}'
                            f'</span><br>{e(a["message"])}</div>', unsafe_allow_html=True)

        if has_edits and not decided:
            if st.button("Re-check edited note"):
                run(res["transcript"], current, event="rechecked", patient_id=res.get("patient_id"))
                st.rerun()

        # --- decision ----------------------------------------------------------------
        st.markdown('<div class="section-head"><span>Clinician decision</span>'
                    '<em>Sign the note, or decline the draft with a reason</em></div>',
                    unsafe_allow_html=True)
        if decided:
            if decision.get("declined_by"):
                st.markdown(f'<div class="final">Declined by <b>{e(decision["declined_by"])}</b>.<br>'
                            f'<span class="why">Reason: {e(decision["decline_reason"])}</span></div>',
                            unsafe_allow_html=True)
            else:
                extra = (" Possible omissions were reviewed before signing."
                         if decision.get("omissions_acknowledged") else "")
                if decision.get("alerts_acknowledged"):
                    extra += " Record conflicts were acknowledged before signing."
                st.markdown(f'<div class="final">Signed by <b>{e(decision["signed_by"])}</b>. '
                            f'The note is final.{e(extra)}</div>', unsafe_allow_html=True)
                proposals = decision.get("proposed_updates") or []
                if decision.get("patient_id") and proposals:
                    st.markdown(f'<div class="section-head"><span>Update patient record</span>'
                                f'<em>Nothing changes until you approve it</em></div>', unsafe_allow_html=True)
                    if ss.applied is not None:
                        done = "<br>".join(e(describe_update(u)) for u in ss.applied) or "No changes approved."
                        st.markdown(f'<div class="final">Applied to {e(decision["patient_id"])} by '
                                    f'<b>{e(decision["signed_by"])}</b>:<br>{done}</div>', unsafe_allow_html=True)
                    else:
                        picked = [u for i, u in enumerate(proposals)
                                  if st.checkbox(describe_update(u), key=f"upd_{ss.version}_{i}")]
                        if st.button("Apply approved updates to the record", type="primary"):
                            store.apply_updates(decision["patient_id"], ss.encounter_id, picked,
                                                approved_by=decision["signed_by"])
                            ss.applied = picked
                            log_event("record_updated", ss.encounter_id,
                                      {**decision, "applied_updates": picked}, source="web")
                            st.rerun()
        else:
            clinician = st.text_input("Clinician name", placeholder="Name of the reviewing clinician")
            acknowledged = False
            if omissions:
                acknowledged = st.checkbox(
                    f"I reviewed the {len(omissions)} possibly missing item"
                    f"{'s' if len(omissions) != 1 else ''} and they are not needed in this note.",
                    key=f"ack_{ss.version}")
            alerts_ack = False
            if blocking:
                alerts_ack = st.checkbox(
                    f"I have reviewed the {len(blocking)} record conflict{'s' if len(blocking) != 1 else ''} "
                    "above and still want to sign this note.", key=f"alerts_ack_{ss.version}")
            reason = st.text_input("Reason for declining", placeholder="Required only to decline",
                                   key=f"reason_{ss.version}")

            sign_block = ("the unsupported statements are corrected" if res.get("flags") else
                          "the edited note is re-checked" if has_edits else
                          "the record conflicts are acknowledged" if blocking and not alerts_ack else
                          "the possibly missing items are reviewed" if omissions and not acknowledged else
                          "the clinician name is entered" if not clinician.strip() else None)
            decline_block = ("enter the clinician name" if not clinician.strip() else
                             "enter a reason" if not reason.strip() else None)

            b1, b2 = st.columns(2)
            with b1:
                if st.button("Sign note", type="primary", disabled=sign_block is not None,
                             use_container_width=True):
                    ss.decision = sign_note(res, clinician=clinician.strip(),
                                            acknowledge_omissions=acknowledged, acknowledge_alerts=alerts_ack)
                    log_event("signed" if ss.decision["finalized"] else "sign_refused",
                              ss.encounter_id, ss.decision, source="web")
                    if ss.decision["finalized"] and res.get("patient_id"):
                        store.save_encounter(res["patient_id"], ss.encounter_id, "signed",
                                             clinician.strip(), ss.decision["soap"])
                    st.rerun()
            with b2:
                if st.button("Decline draft", disabled=decline_block is not None,
                             use_container_width=True):
                    ss.decision = decline_note(res, clinician=clinician.strip(), reason=reason)
                    log_event("declined", ss.encounter_id, ss.decision, source="web")
                    if res.get("patient_id"):
                        store.save_encounter(res["patient_id"], ss.encounter_id, "declined",
                                             None, ss.decision["soap"])
                    st.rerun()
            if sign_block:
                st.markdown(f'<p class="note-line">Signing is unavailable until {e(sign_block)}. '
                            'Declining is always available with a name and a reason.</p>',
                            unsafe_allow_html=True)

# --- audit trail -------------------------------------------------------------------------
st.markdown("<br>", unsafe_allow_html=True)
with st.expander("Audit trail and system status"):
    events = read_events()
    signed = sum(ev["event"] == "signed" for ev in events)
    declined = sum(ev["event"] == "declined" for ev in events)
    check = verify_log()
    integrity = ("Intact. No saved record has been changed." if check["ok"]
                 else f"TAMPERED at line {check['problem'][0]}: {check['problem'][1]}")
    st.markdown(f'<div class="trace">Encounter      {e(ss.encounter_id or "none")}\n'
                f'Drafting model {e(model_label("EXTRACT"))}\n'
                f'Checking model {e(model_label("JUDGE"))}\n\n'
                f'Audit log      records/notes.jsonl\n'
                f'Integrity      {e(integrity)}\n'
                f'Records        {len(events)} events, {signed} signed, {declined} declined\n'
                f'Head hash      {e(check["head_hash"][:16])}</div>', unsafe_allow_html=True)
    if res is not None:
        final = ss.decision or res
        st.markdown('<p class="label" style="margin-top:14px">This encounter</p>', unsafe_allow_html=True)
        st.markdown(f'<div class="trace">{e(chr(10).join(final["trace"]))}</div>', unsafe_allow_html=True)
