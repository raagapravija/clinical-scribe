"""A clinical documentation assistant as a LangGraph state machine.

This is example code for the case study: ingest an encounter transcript, extract a structured
SOAP note, run a faithfulness check that flags any statement the transcript does not support,
and hold the note as a DRAFT that a clinician must review and sign before it is final. It is
deliberately small and runs offline (see llm.py). The path to real scale and production
(streaming ASR, terminology grounding, EHR write-back, Arize observability, evaluation gates)
is described in the case study writeup, not coded here.

    START -> ingest -> extract -> faithfulness -> completeness -> reconcile -> review_gate -> END
                          |            |               |                |
              (offline: grounded   anything in    anything critical   flags?     -> blocked
               extraction)         the note NOT   in the transcript   omissions? -> review them
                                   in transcript? MISSING from note?  clean?     -> ready

reconcile (only when a patient is selected): pull structured items out of the note (working
memory), look up the patient's record (long-term memory), and raise alerts in plain code:
a drug the patient is allergic to BLOCKS signing until the clinician acknowledges it.

The graph NEVER marks a note final. Finalization happens only in sign_note(), which represents
a human clinician reviewing and signing. A note with open faithfulness flags cannot be signed,
and a note with possible omissions can only be signed once the clinician confirms they
reviewed them.

ALL DATA IS SYNTHETIC. No real protected health information is used anywhere.

Run:  python run.py
"""
from typing import TypedDict, List, Optional

from langgraph.graph import StateGraph, START, END

from llm import extract_soap, check_faithfulness, check_completeness, split_utterances, SECTIONS


class State(TypedDict, total=False):
    transcript: str
    draft: Optional[dict]        # a note produced elsewhere (e.g. a vendor model) to verify
    soap: dict
    flags: List[dict]
    evidence: List[dict]         # supported statements + the transcript quote that proves each
    omissions: List[dict]        # critical transcript facts possibly missing from the note
    completeness_checked: bool   # False when no model was available (offline)
    omissions_acknowledged: bool # the clinician confirmed they reviewed the possible omissions
    patient_id: Optional[str]    # selected patient (long-term memory); None = no patient context
    entities: Optional[dict]     # working memory: structured meds / allergies / conditions in the note
    alerts: List[dict]           # reconciliation against the patient record (block / warn / info)
    proposed_updates: List[dict] # record changes this note implies, applied only after approval
    alerts_acknowledged: bool    # the clinician acknowledged blocking alerts before signing
    declined_by: Optional[str]   # clinician who declined the note (it can then never be signed)
    decline_reason: Optional[str]
    status: str
    review_required: bool
    finalized: bool
    signed_by: Optional[str]
    model_path: List[str]        # which path each model step took (model / offline / FALLBACK)
    degraded: bool               # True if a CONFIGURED model failed and a step fell back offline
    trace: List[str]


def _trace(state, msg):
    return state.get("trace", []) + [msg]


def _record_path(state, events):
    """Merge model-path events into state, and mark the run degraded on any FALLBACK."""
    path = state.get("model_path", []) + events
    degraded = state.get("degraded", False) or any("FALLBACK" in e for e in events)
    return {"model_path": path, "degraded": degraded}


def n_ingest(state: State):
    # In production this is streaming speech-to-text with speaker diarization. Here the
    # transcript arrives as text, so ingest just records that the encounter was received.
    n = len(split_utterances(state["transcript"]))
    return {"trace": _trace(state, f"ingest: {n} utterance(s)")}


def n_extract(state: State):
    # If a draft note was supplied, verify THAT note (a common deployment: a vendor model
    # writes the note, and your pipeline is the safety check). Otherwise extract one here.
    if state.get("draft") is not None:
        soap = {s: list(state["draft"].get(s, [])) for s in SECTIONS}
        return {"soap": soap, "trace": _trace(state, "extract: using supplied draft note")}
    events = []
    soap = extract_soap(state["transcript"], events)
    counts = ", ".join(f"{s}={len(soap[s])}" for s in SECTIONS)
    return {"soap": soap, **_record_path(state, events),
            "trace": _trace(state, f"extract: SOAP drafted ({counts}) [{'; '.join(events)}]")}


def n_faithfulness(state: State):
    events, evidence = [], []
    flags = check_faithfulness(state["transcript"], state["soap"], events, evidence)
    return {"flags": flags, "evidence": evidence, **_record_path(state, events),
            "trace": _trace(state, f"faithfulness: {len(flags)} unsupported statement(s) [{'; '.join(events)}]")}


def n_completeness(state: State):
    events = []
    missing = check_completeness(state["transcript"], state["soap"], events)
    checked = missing is not None
    msg = (f"completeness: {len(missing)} critical fact(s) possibly missing" if checked
           else "completeness: not checked")
    return {"omissions": missing or [], "completeness_checked": checked,
            **_record_path(state, events), "trace": _trace(state, f"{msg} [{'; '.join(events)}]")}


def n_reconcile(state: State):
    pid = state.get("patient_id")
    if not pid:
        return {"entities": None, "alerts": [], "proposed_updates": [],
                "trace": _trace(state, "reconcile: skipped (no patient selected)")}
    import store, memory   # imported here so the pipeline still runs without them
    events = []
    entities = memory.extract_entities(state["soap"], events)
    if entities is None:
        return {"entities": None, "alerts": [], "proposed_updates": [], **_record_path(state, events),
                "trace": _trace(state, f"reconcile: NOT CHECKED against {pid} [{'; '.join(events)}]")}
    record = store.get_record(pid)
    alerts = memory.reconcile(entities, record)
    proposals = memory.propose_updates(entities, record)
    counts = {k: sum(a["severity"] == k for a in alerts) for k in ("block", "warn", "info")}
    return {"entities": entities, "alerts": alerts, "proposed_updates": proposals,
            **_record_path(state, events),
            "trace": _trace(state, f"reconcile: {pid}: {counts['block']} blocking, {counts['warn']} warning, "
                                   f"{counts['info']} info alert(s); {len(proposals)} proposed record update(s) "
                                   f"[{'; '.join(events)}]")}


def n_review_gate(state: State):
    flags = state.get("flags", [])
    if flags:
        status = "blocked_unsupported_statements"
    elif any(a["severity"] == "block" for a in state.get("alerts", [])):
        status = "blocked_record_conflict"
    elif state.get("omissions"):
        status = "draft_needs_review_possible_omissions"
    else:
        status = "draft_ready_for_clinician_review"
    msg = f"review_gate: {status}"
    if state.get("degraded"):
        # A configured model failed and a step ran on the offline policy instead. The note is
        # still held for review, but the reviewer must know the checks ran in degraded mode.
        msg += " (WARNING: degraded, a configured model failed and a step fell back to offline)"
    # A clinician always reviews. The pipeline never produces a final note on its own.
    return {"status": status, "review_required": True, "finalized": False,
            "signed_by": None, "trace": _trace(state, msg)}


def build():
    g = StateGraph(State)
    for name, fn in [("ingest", n_ingest), ("extract", n_extract),
                     ("faithfulness", n_faithfulness), ("completeness", n_completeness),
                     ("reconcile", n_reconcile), ("review_gate", n_review_gate)]:
        g.add_node(name, fn)
    g.add_edge(START, "ingest")
    g.add_edge("ingest", "extract")
    g.add_edge("extract", "faithfulness")
    g.add_edge("faithfulness", "completeness")
    g.add_edge("completeness", "reconcile")
    g.add_edge("reconcile", "review_gate")
    g.add_edge("review_gate", END)
    return g.compile()


APP = build()


def run_scribe(transcript: str, draft: Optional[dict] = None, patient_id: Optional[str] = None) -> State:
    """Run one encounter through the pipeline and return the DRAFT note state.

    The result is always a draft that requires clinician review. Pass `draft` to verify a note
    that was produced elsewhere instead of extracting a fresh one.
    """
    init: State = {"transcript": transcript, "trace": [], "model_path": [], "degraded": False,
                   "patient_id": patient_id}
    if draft is not None:
        init["draft"] = draft
    return APP.invoke(init)


def sign_note(state: State, clinician: str, acknowledge_omissions: bool = False,
              acknowledge_alerts: bool = False) -> State:
    """Human sign-off. This is the only path to a final note.

    - Refused while any statement is unsupported, so a fabricated symptom or dose can never
      reach a signed record unreviewed.
    - Refused while there are possible omissions, unless the clinician confirms they reviewed
      them (added them, or decided they are not needed). That confirmation is recorded.
    """
    if not clinician:
        raise ValueError("a clinician identity is required to sign a note")
    if state.get("declined_by"):
        return {**state, "status": "unsigned_note_was_declined", "finalized": False,
                "signed_by": None,
                "trace": _trace(state, "sign_note: REFUSED, this note was declined; generate a new draft")}
    if state.get("flags"):
        return {**state, "status": "unsigned_needs_correction", "finalized": False,
                "signed_by": None,
                "trace": _trace(state, f"sign_note: REFUSED, {len(state['flags'])} unsupported statement(s) must be corrected first")}
    blocking = [a for a in state.get("alerts", []) if a["severity"] == "block"]
    if blocking and not acknowledge_alerts:
        return {**state, "status": "unsigned_record_conflict_not_acknowledged", "finalized": False,
                "signed_by": None,
                "trace": _trace(state, f"sign_note: REFUSED, {len(blocking)} blocking record conflict(s) not acknowledged")}
    omissions = state.get("omissions", [])
    if omissions and not acknowledge_omissions:
        return {**state, "status": "unsigned_omissions_not_reviewed", "finalized": False,
                "signed_by": None,
                "trace": _trace(state, f"sign_note: REFUSED, {len(omissions)} possible omission(s) not yet reviewed")}
    note = f", after reviewing {len(omissions)} possible omission(s)" if omissions else ""
    if blocking:
        note += f", after acknowledging {len(blocking)} record conflict(s)"
    return {**state, "status": "final_signed", "finalized": True, "signed_by": clinician,
            "omissions_acknowledged": bool(omissions), "alerts_acknowledged": bool(blocking),
            "trace": _trace(state, f"sign_note: reviewed and signed by {clinician}{note}")}


def decline_note(state: State, clinician: str, reason: str) -> State:
    """Clinician declines the draft. Always allowed, whatever the checks found.

    A reason is required, so the record says WHY the AI draft was not accepted (wrong patient,
    too many errors, poor quality, the visit needs a hand-written note...). A declined note is
    never final and can never be signed; the clinician starts again from a new draft.
    """
    if not clinician:
        raise ValueError("a clinician identity is required to decline a note")
    if not reason or not reason.strip():
        raise ValueError("a reason is required to decline a note")
    return {**state, "status": "declined_by_clinician", "finalized": False, "signed_by": None,
            "declined_by": clinician, "decline_reason": reason.strip(),
            "trace": _trace(state, f"decline_note: declined by {clinician}: {reason.strip()}")}
