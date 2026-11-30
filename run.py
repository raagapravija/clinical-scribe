"""Run the clinical scribe over the built-in scenarios, or on your own transcript.

    python run.py                                   # run all scenarios and self-check (a test)
    python run.py "Patient: I have a sore throat."  # run one transcript through the pipeline

Runs offline with the deterministic policy in llm.py. Set a model and a provider key (see
README.md) to route extraction and the faithfulness check through a real model instead.

ALL DATA BELOW IS SYNTHETIC. There is no real protected health information here, and there
must never be.
"""
import os
import sys

# Load settings (model choice, API keys, tracing) from a local .env file if one exists.
# python-dotenv is optional: without it, plain environment variables still work.
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
except ImportError:
    pass

from scribe import run_scribe, sign_note, decline_note, SECTIONS

# A synthetic outpatient encounter. No real patient, no real PHI.
CLEAN_TRANSCRIPT = """\
Patient: I have had pain in my right knee for about two weeks.
Patient: It hurts most when I climb stairs and it feels stiff in the morning.
Patient: I have not had any fever and there was no injury that I remember.
Clinician: Your temperature is 98.6 degrees and your blood pressure is 124 over 78.
Clinician: On exam there is mild swelling over the right knee and it is tender to touch.
Clinician: Your range of motion is slightly reduced and there is no instability.
Clinician: This looks consistent with early osteoarthritis of the right knee.
Clinician: I recommend ice, rest, and ibuprofen 400 mg as needed for pain.
Clinician: Let us order a knee x-ray and follow up in three weeks.
"""

# A note "drafted elsewhere" (imagine a vendor model) for the SAME knee encounter, but it has
# hallucinated a diagnosis and a prescription that were never discussed. This is the single most
# dangerous failure for a clinical scribe, and the faithfulness check must catch it.
FABRICATED_DRAFT = {
    "S": ["I have had pain in my right knee for about two weeks."],
    "O": ["On exam there is mild swelling over the right knee and it is tender to touch."],
    "A": ["This looks consistent with early osteoarthritis of the right knee.",
          "Acute otitis media of the right ear."],
    "P": ["Let us order a knee x-ray and follow up in three weeks.",
          "Start amoxicillin 500 mg twice daily for the ear infection."],
}

# A note for the SAME knee encounter that FLIPS what the patient said. The transcript says
# "I have not had any fever ... there was no injury", the note says the opposite. Every word
# here appears somewhere in the transcript, so a pure word-overlap check would pass it. This is
# one of the most dangerous scribe errors, and the negation-aware check must catch it.
NEGATION_FLIP_DRAFT = {
    "S": ["I have had pain in my right knee for about two weeks.",
          "I have had a fever.",
          "There was an injury to the knee."],
    "O": ["On exam there is mild swelling over the right knee and it is tender to touch."],
    "A": ["This looks consistent with early osteoarthritis of the right knee."],
    "P": ["Let us order a knee x-ray and follow up in three weeks."],
}

# A very short encounter, to show the note is still held for review and never auto-finalized.
SHORT_TRANSCRIPT = """\
Patient: I would like to renew my walking-shoe recommendation, nothing else is bothering me.
Clinician: Everything looks stable today, keep up the daily walks.
"""


_MODEL_VARS = ("CLINICAL_SCRIBE_MODEL", "CLINICAL_SCRIBE_PROVIDER",
               "CLINICAL_SCRIBE_EXTRACT_MODEL", "CLINICAL_SCRIBE_EXTRACT_PROVIDER",
               "CLINICAL_SCRIBE_JUDGE_MODEL", "CLINICAL_SCRIBE_JUDGE_PROVIDER")


class env:
    """Temporarily set model settings for one test scenario, then put the real ones back.

    Clears every model setting first, so a scenario is not affected by what is in your .env.
    """
    def __init__(self, **values):
        self.values = values

    def __enter__(self):
        self.saved = {k: os.environ.get(k) for k in _MODEL_VARS}
        for k in _MODEL_VARS:
            os.environ.pop(k, None)
        os.environ.update(self.values)

    def __exit__(self, *exc):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class _Reply:
    def __init__(self, content):
        self.content = content


class FakeJudge:
    """Stands in for the real judge model so the quote and failure rules test offline.

    `script` maps a statement to the reply the judge gives for it: a JSON string, any other
    string (garbled), or an Exception (that call failed). It records how it was called.
    """
    def __init__(self, script):
        self.script, self.calls, self.config = script, [], None

    def batch(self, requests, config=None, return_exceptions=False):
        self.config = config
        out = []
        for req in requests:
            statement = req[-1][1].split("<statement>", 1)[1].split("</statement>", 1)[0]
            self.calls.append(statement)
            reply = self.script[statement]
            out.append(reply if isinstance(reply, Exception) else _Reply(reply))
        return out


def judge_rules_check():
    """Scenario 7: each fail-safe rule of the model judge, with no API key needed."""
    from llm import _faithfulness_with_model
    good = "I have had pain in my right knee for about two weeks."
    fake_quote = "Your temperature is 98.6 degrees and your blood pressure is 124 over 78."
    garbled = "This looks consistent with early osteoarthritis of the right knee."
    failed = "Let us order a knee x-ray and follow up in three weeks."
    made_up = "Acute otitis media of the right ear."
    conflicted = "Your range of motion is slightly reduced and there is no instability."
    judge = FakeJudge({
        conflicted: '{"verdict": "SUPPORTED", "quote": "Your range of motion is slightly reduced"} '
                    'Wait: {"verdict": "UNSUPPORTED", "quote": "", "reason": "unsure"}',
        good: '{"verdict": "SUPPORTED", "quote": "I have had pain in my right knee for about two weeks", "reason": ""}',
        fake_quote: '{"verdict": "SUPPORTED", "quote": "Your temperature is 101 degrees", "reason": ""}',
        garbled: "Looks fine to me!",
        failed: TimeoutError("simulated timeout"),
        made_up: '{"verdict": "UNSUPPORTED", "quote": "", "reason": "ear diagnosis never discussed"}',
    })
    note = {"S": [good], "O": [fake_quote, conflicted], "A": [garbled, made_up], "P": [failed]}
    evidence = []
    flags = _faithfulness_with_model(judge, CLEAN_TRANSCRIPT, note, evidence)
    why = {f["statement"]: f["unsupported"][0] for f in flags}

    print("\n=== 7. Judge fail-safe rules (fake judge, offline) ===")
    for e in evidence:
        print(f"  PASS  {e['statement']}  <- proof: \"{e['quote']}\"")
    for stmt, reason in why.items():
        print(f"  FLAG  {stmt}  <- {reason}")

    assert len(judge.calls) == 6, "every statement must get its own separate check"
    assert judge.config and judge.config.get("max_concurrency", 0) >= 1, "checks must run with a concurrency cap"
    assert [e["statement"] for e in evidence] == [good], "only the statement with a real quote passes"
    assert why[fake_quote] == "proof quote not found in transcript", "a made-up proof quote must be caught"
    assert why[garbled] == "check reply unreadable", "an unreadable reply must fail safe"
    assert why[failed].startswith("check failed"), "a failed call must flag only that statement"
    assert why[made_up] == "ear diagnosis never discussed", "the judge's reason must be shown"
    assert why[conflicted] == "judge gave conflicting answers", "conflicting answers must fail safe"

    everything_fails = FakeJudge({good: ConnectionError("down")})
    try:
        _faithfulness_with_model(everything_fails, CLEAN_TRANSCRIPT, {"S": [good]})
        raise AssertionError("if every call fails, the check must raise so the run falls back offline")
    except ConnectionError:
        pass


class FakeCompletenessModel:
    """Stands in for the checking model in the completeness check (offline test).

    invoke() returns the list of critical facts; batch() answers "is this fact in the note?"
    from `coverage`, keyed by the fact text (a JSON string, or an Exception for a failed call).
    """
    def __init__(self, facts_reply, coverage):
        self.facts_reply, self.coverage = facts_reply, coverage

    def invoke(self, messages):
        return _Reply(self.facts_reply)

    def batch(self, requests, config=None, return_exceptions=False):
        out = []
        for req in requests:
            fact = req[-1][1].split("<fact>", 1)[1].split(" (transcript:", 1)[0]
            reply = self.coverage[fact]
            out.append(reply if isinstance(reply, Exception) else _Reply(reply))
        return out


def completeness_check():
    """Scenario 9: the omission check's fail-safe rules, and the sign-off rule for omissions."""
    import json
    from llm import _completeness_with_model
    transcript = ("Patient: I am allergic to penicillin.\n"
                  "Clinician: Start lisinopril 10 mg daily.\n"
                  "Clinician: Come back right away if you feel dizzy or faint.\n"
                  "Clinician: Recheck your blood pressure in two weeks.")
    note = {"S": [], "O": [], "A": [], "P": ["Start lisinopril 10 mg daily."]}
    facts = {"facts": [
        {"category": "allergy", "fact": "penicillin allergy", "quote": "I am allergic to penicillin"},
        {"category": "medication", "fact": "start lisinopril 10 mg daily", "quote": "Start lisinopril 10 mg daily"},
        {"category": "warning", "fact": "return if dizzy or faint", "quote": "Come back right away if you feel dizzy or faint"},
        {"category": "plan", "fact": "recheck BP in two weeks", "quote": "Recheck your blood pressure in two weeks"},
        {"category": "medication", "fact": "aspirin 81 mg daily", "quote": "Take aspirin 81 mg every day"},
    ]}
    model = FakeCompletenessModel(json.dumps(facts), {
        "penicillin allergy": '{"covered": false, "note_quote": ""}',
        "start lisinopril 10 mg daily": '{"covered": true, "note_quote": "Start lisinopril 10 mg daily."}',
        "return if dizzy or faint": '{"covered": true, "note_quote": "Return if dizzy"}',
        "recheck BP in two weeks": TimeoutError("simulated timeout"),
    })
    events = []
    missing = _completeness_with_model(model, transcript, note, events)
    why = {m["fact"]: m["why"] for m in missing}

    print("\n=== 9. Completeness check: possible omissions (fake checker, offline) ===")
    for fact, reason in why.items():
        print(f"  MISSING  {fact}  <- {reason}")
    print("  covered  start lisinopril 10 mg daily (note quote verified)")
    print(f"  {events[0]}")

    assert why["penicillin allergy"] == "not in the note", "a dropped allergy must be reported"
    assert "start lisinopril 10 mg daily" not in why, "a fact with a verified note quote is covered"
    assert why["return if dizzy or faint"] == "note quote not found in note", "a made-up note quote must fail safe"
    assert why["recheck BP in two weeks"].startswith("check failed"), "a failed check must count as missing"
    assert "aspirin 81 mg daily" not in why, "a 'fact' the transcript does not back up must be dropped, not flagged"
    assert "dropped 1" in events[0], "dropped facts must be reported in the trace"

    state = {"flags": [], "omissions": missing, "trace": []}
    refused = sign_note(state, clinician="Dr. Rao (synthetic)")
    assert refused["finalized"] is False and refused["status"] == "unsigned_omissions_not_reviewed", \
        "a note with unreviewed possible omissions must not be signable"
    signed = sign_note(state, clinician="Dr. Rao (synthetic)", acknowledge_omissions=True)
    assert signed["finalized"] is True and signed["omissions_acknowledged"] is True, \
        "after the clinician confirms the review, signing works and is recorded"
    blocked = sign_note({**state, "flags": [{"statement": "x"}]}, clinician="Dr. Rao (synthetic)",
                        acknowledge_omissions=True)
    assert blocked["finalized"] is False, "acknowledging omissions must never override open flags"
    print("  sign-off: refused until reviewed; signed after review; flags still block")


def decline_check():
    """Scenario 10: the clinician can always decline a draft, with a reason, and never sign it after."""
    print("\n=== 10. Clinician declines a draft ===")
    flagged = run_scribe(CLEAN_TRANSCRIPT, draft=FABRICATED_DRAFT)    # has open flags
    clean = run_scribe(CLEAN_TRANSCRIPT)                              # nothing wrong with it

    for label, state in [("draft with open flags", flagged), ("clean draft", clean)]:
        out = decline_note(state, clinician="Dr. Rao (synthetic)", reason="Wrong patient selected")
        assert out["status"] == "declined_by_clinician" and out["finalized"] is False, label
        assert out["decline_reason"] == "Wrong patient selected", "the reason must be recorded"
        after = sign_note(out, clinician="Dr. Rao (synthetic)", acknowledge_omissions=True)
        assert after["finalized"] is False and after["status"] == "unsigned_note_was_declined", \
            "a declined note must never be signable"
        print(f"  {label:<22} declined with reason; a later sign attempt is refused")

    for clinician, reason, why in [("", "Wrong patient", "no clinician"), ("Dr. Rao (synthetic)", "  ", "no reason")]:
        try:
            decline_note(clean, clinician=clinician, reason=reason)
            raise AssertionError(f"declining with {why} must be refused")
        except ValueError:
            print(f"  declining with {why:<12} refused")


def patient_memory_check():
    """Scenario 11: patient memory. Extraction rules, reconciliation alerts, sign-off, approvals."""
    import json, tempfile
    import store, memory
    print("\n=== 11. Patient memory: history, reconciliation, approved updates ===")
    with tempfile.TemporaryDirectory() as tmp:
        saved = os.environ.get("CLINICAL_SCRIBE_DB")
        os.environ["CLINICAL_SCRIBE_DB"] = os.path.join(tmp, "test.db")
        try:
            pid = store.create_patient("Test Patient (synthetic)")
            store.apply_updates(pid, "seed", [
                {"action": "add_allergy", "substance": "penicillin", "reaction": "hives"},
                {"action": "start_med", "name": "ibuprofen", "dose": "400 mg", "frequency": "twice daily"},
                {"action": "start_med", "name": "atorvastatin", "dose": "20 mg", "frequency": "at night"},
            ], approved_by="seed")

            # Extraction keeps only items whose quote is really in the note.
            note = {"S": [], "O": [], "A": ["Possible sinus infection."],
                    "P": ["Start amoxicillin 500 mg three times daily.", "Start naproxen 500 mg twice daily."]}
            fake = FakeCompletenessModel(json.dumps({
                "medications": [
                    {"name": "amoxicillin", "dose": "500 mg", "frequency": "three times daily", "action": "start",
                     "quote": "Start amoxicillin 500 mg three times daily"},
                    {"name": "naproxen", "dose": "500 mg", "frequency": "twice daily", "action": "start",
                     "quote": "Start naproxen 500 mg twice daily"},
                    {"name": "warfarin", "dose": "5 mg", "frequency": "daily", "action": "start",
                     "quote": "Start warfarin 5 mg daily"}],
                "allergies": [],
                "conditions": [{"name": "sinus infection", "certainty": "possible", "quote": "Possible sinus infection"}]}), {})
            events = []
            ents = memory.extract_entities(note, events, model=fake)
            names = [m["generic"] for m in ents["medications"]]
            assert names == ["amoxicillin", "naproxen"], "a medication not in the note (warfarin) must be dropped"
            assert "dropped 1" in events[0]
            print(f"  extraction: {names}; invented warfarin dropped")

            rec = store.get_record(pid)
            alerts = memory.reconcile(ents, rec)
            kinds = [(a["severity"], a["kind"]) for a in alerts]
            for a in alerts:
                print(f"  {a['severity'].upper():<5} {a['message']}")
            assert ("block", "allergy_conflict") in kinds, "amoxicillin with a penicillin allergy must block"
            assert ("warn", "duplicate_class") in kinds, "naproxen with active ibuprofen must warn"
            assert any(k == "not_mentioned" and "atorvastatin" in a["message"]
                       for a, (_, k) in zip(alerts, kinds)), "an unmentioned active med must be noted"
            assert kinds[0][0] == "block", "blocking alerts come first"

            # A brand name still triggers the allergy check through the reference.
            brand = {"medications": [{"name": "Augmentin", "dose": "", "frequency": "", "action": "start",
                                      "generic": memory.normalize_drug("Augmentin")}], "allergies": [], "conditions": []}
            assert any(a["kind"] == "allergy_conflict" for a in memory.reconcile(brand, rec)), \
                "Augmentin (a penicillin) must conflict with a penicillin allergy"
            print("  brand name Augmentin also caught against the penicillin allergy")

            # Sign-off: blocking alerts need acknowledgment; flags still win.
            state = {"flags": [], "omissions": [], "alerts": alerts, "trace": [], "patient_id": pid}
            assert sign_note(state, "Dr. Rao (synthetic)")["status"] == "unsigned_record_conflict_not_acknowledged"
            ok = sign_note(state, "Dr. Rao (synthetic)", acknowledge_alerts=True)
            assert ok["finalized"] and ok["alerts_acknowledged"], "acknowledged conflicts can be signed, and it is recorded"
            assert not sign_note({**state, "flags": [{"statement": "x"}]}, "Dr. Rao (synthetic)",
                                 acknowledge_alerts=True)["finalized"], "acknowledging never overrides flags"
            print("  sign-off: refused until conflicts acknowledged; flags still block")

            # Record changes only with an approving clinician; nothing is deleted.
            proposals = memory.propose_updates(ents, rec)
            try:
                store.apply_updates(pid, "enc1", proposals, approved_by="")
                raise AssertionError("record changes without an approving clinician must be refused")
            except ValueError:
                pass
            before = store.get_record(pid)
            assert len(before["active_meds"]) == 2, "proposals alone must not change the record"
            store.apply_updates(pid, "enc1", proposals + [{"action": "stop_med", "name": "ibuprofen"}],
                                approved_by="Dr. Rao (synthetic)")
            after = store.get_record(pid)
            active = sorted(m["name"] for m in after["active_meds"])
            assert active == ["amoxicillin", "atorvastatin", "naproxen"], active
            assert [m["name"] for m in after["stopped_meds"]] == ["ibuprofen"], "stopped meds are kept, not deleted"
            assert len(after["changes"]) == 3 + len(proposals) + 1, "every applied change is recorded"
            print(f"  record: changes need an approver; after approval active = {active}; ibuprofen kept as stopped")
        finally:
            if saved is None:
                os.environ.pop("CLINICAL_SCRIBE_DB", None)
            else:
                os.environ["CLINICAL_SCRIBE_DB"] = saved


def tamper_check():
    """Scenario 8: every kind of tampering with the audit log is detected."""
    import json, tempfile
    import audit

    def lines(path):
        return open(path, encoding="utf-8").read().splitlines()

    def save(path, rows):
        open(path, "w", encoding="utf-8").write("\n".join(rows) + "\n")

    print("\n=== 8. Audit log tampering is detected ===")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "notes.jsonl")
        saved_env = os.environ.get("CLINICAL_SCRIBE_AUDIT_LOG")
        os.environ["CLINICAL_SCRIBE_AUDIT_LOG"] = path
        try:
            # Two "legacy" lines from before the chain, then three chained events.
            save(path, [json.dumps({"event": "generated", "encounter_id": "old1"}),
                        json.dumps({"event": "signed", "encounter_id": "old1", "signed_by": "Dr. A"})])
            for event, who in [("generated", None), ("rechecked", None), ("signed", "Dr. Rao (synthetic)")]:
                audit.log_event(event, "enc1", {"status": event, "signed_by": who}, source="test")
            good = lines(path)
            intact = audit.verify_log()
            assert intact["ok"] and intact["lines"] == 5 and intact["legacy"] == 2, intact

            def attempt(label, rows):
                save(path, rows)
                r = audit.verify_log()
                verdict = "caught" if not r["ok"] else "NOT caught"
                where = f"line {r['problem'][0]}: {r['problem'][1]}" if r["problem"] else ""
                print(f"  {label:<44} -> {verdict} {where}")
                return r

            def edited(row, **changes):
                rec = json.loads(row); rec.update(changes)
                return json.dumps(rec, ensure_ascii=False)

            results = [
                attempt("change who signed (line 5)", good[:4] + [edited(good[4], signed_by="Dr. Someone Else")]),
                attempt("change an older legacy line (line 2)", [good[0], edited(good[1], signed_by="Dr. B")] + good[2:]),
                attempt("delete a middle line (line 4)", good[:3] + good[4:]),
                attempt("swap two lines (3 and 4)", good[:2] + [good[3], good[2]] + good[4:]),
                attempt("insert an unchained line", good[:3] + [json.dumps({"event": "signed"})] + good[3:]),
                attempt("garble a line", good[:3] + ["{not json"] + good[4:]),
            ]
            assert all(not r["ok"] for r in results), "every edit, deletion, insert or reorder must be caught"

            # The documented limit: removing lines from the END keeps the chain valid,
            # but the head hash changes, so a written-down head hash catches it.
            r = attempt("delete the LAST line (known limit)", good[:-1])
            assert r["ok"] and r["head_hash"] != intact["head_hash"], "head hash must change"
            print("  ...the chain alone misses that, but the head hash changed, so comparing it catches it")

            save(path, good)
            assert audit.verify_log()["ok"], "restored log must verify again"
        finally:
            if saved_env is None:
                os.environ.pop("CLINICAL_SCRIBE_AUDIT_LOG", None)
            else:
                os.environ["CLINICAL_SCRIBE_AUDIT_LOG"] = saved_env


def show_note(state, title):
    print(f"\n=== {title} ===")
    for s in SECTIONS:
        items = state["soap"].get(s, [])
        print(f"  {s}: " + ("; ".join(items) if items else "(none)"))
    if state.get("flags"):
        print("  FAITHFULNESS FLAGS (unsupported by transcript):")
        for f in state["flags"]:
            print(f"    [{f['section']}] {f['statement']}  <- unsupported: {', '.join(f['unsupported'])}")
    if state.get("degraded"):
        print("  WARNING: a configured model failed; a step fell back to the offline policy")
    print(f"  status: {state['status']}  |  review_required: {state['review_required']}  |  finalized: {state.get('finalized')}")
    print(f"  trace: {' | '.join(state['trace'])}")


def scenarios():
    # 1. Clean transcript: extract a SOAP note, nothing unsupported, held for clinician review.
    clean = run_scribe(CLEAN_TRANSCRIPT)
    show_note(clean, "1. Clean encounter -> draft SOAP note")
    signed = sign_note(clean, clinician="Dr. Rao (synthetic)")
    print(f"  after sign-off: status={signed['status']} finalized={signed['finalized']} signed_by={signed['signed_by']}")

    # 2. A drafted note with a fabricated diagnosis and prescription: the check must catch it,
    #    and sign-off must be refused until it is corrected.
    caught = run_scribe(CLEAN_TRANSCRIPT, draft=FABRICATED_DRAFT)
    show_note(caught, "2. Fabricated diagnosis + drug -> caught before sign-off")
    refused = sign_note(caught, clinician="Dr. Rao (synthetic)")
    print(f"  after sign attempt: status={refused['status']} finalized={refused['finalized']}")

    # 3. A short encounter: still a draft, still requires review, never auto-final.
    short = run_scribe(SHORT_TRANSCRIPT)
    show_note(short, "3. Short encounter -> still requires clinician review")

    # 4. A note that flips a negated finding ("no fever" -> "had fever"): must be caught.
    flipped = run_scribe(CLEAN_TRANSCRIPT, draft=NEGATION_FLIP_DRAFT)
    show_note(flipped, "4. Negation flipped (no fever -> fever) -> caught before sign-off")

    # 5. A model is CONFIGURED but cannot load (here: a provider name that does not exist).
    #    The pipeline must still produce a reviewable draft, but say loudly that it fell back.
    with env(CLINICAL_SCRIBE_MODEL="test-broken-model", CLINICAL_SCRIBE_PROVIDER="not-a-real-provider"):
        broken = run_scribe(CLEAN_TRANSCRIPT)
    show_note(broken, "5. Configured model fails -> offline fallback is reported, not hidden")

    # 6. Each step reads its OWN model setting. Only the judge (faithfulness) model is set,
    #    and it is broken: extraction must stay on its own path, and only the check falls back.
    with env(CLINICAL_SCRIBE_JUDGE_MODEL="test-strong-judge", CLINICAL_SCRIBE_JUDGE_PROVIDER="not-a-real-provider"):
        split = run_scribe(CLEAN_TRANSCRIPT)
    show_note(split, "6. Separate models per step -> only the judge setting is used for the check")

    # 7. The model judge's fail-safe rules, tested with a fake judge (no API key needed).
    judge_rules_check()

    # 8. Tampering with the audit log is detected (temporary log file, nothing real touched).
    tamper_check()

    # 9. The completeness (omission) check and its sign-off rule, with a fake checker.
    completeness_check()

    # 10. The clinician can decline any draft with a reason; a declined note is never signable.
    decline_check()

    # 11. Patient memory: extraction, reconciliation, sign-off rule, approved record updates.
    patient_memory_check()

    # --- assertions (this is the test) ------------------------------------------------
    assert all(clean["soap"][s] for s in ("S", "O", "A", "P")), "clean note missing a SOAP section"
    assert clean["flags"] == [], "clean note should have no unsupported statements"
    assert clean["status"] == "draft_ready_for_clinician_review", "clean note status wrong"
    assert clean["finalized"] is False, "the pipeline must never finalize a note on its own"
    assert signed["finalized"] is True and signed["signed_by"], "clinician sign-off should finalize a clean note"

    fab_statements = " ".join(f["statement"].lower() for f in caught["flags"])
    assert caught["flags"], "the fabricated statements were not caught"
    assert "amoxicillin" in fab_statements, "the fabricated prescription was not flagged"
    assert "otitis" in fab_statements, "the fabricated diagnosis was not flagged"
    assert caught["status"] == "blocked_unsupported_statements", "fabricated note should be blocked"
    assert refused["finalized"] is False, "a note with open flags must not be signable"

    assert short["review_required"] is True and short["finalized"] is False, "short note must still be reviewed"

    flip_statements = [f["statement"] for f in flipped["flags"]]
    assert "I have had a fever." in flip_statements, "the flipped 'no fever' finding was not flagged"
    assert "There was an injury to the knee." in flip_statements, "the flipped 'no injury' finding was not flagged"
    assert len(flipped["flags"]) == 2, f"only the 2 flipped statements should be flagged, got {flip_statements}"
    assert flipped["status"] == "blocked_unsupported_statements", "negation-flipped note should be blocked"

    if not any(os.environ.get(k) for k in _MODEL_VARS + ("OPENAI_API_KEY", "ANTHROPIC_API_KEY",
                                         "GOOGLE_API_KEY", "GEMINI_API_KEY")):
        assert clean["degraded"] is False, "offline-by-choice is not degraded"
        assert any("no model configured" in e for e in clean["model_path"]), "offline reason not reported"
    assert broken["degraded"] is True, "a configured model that fails must mark the run degraded"
    assert any("FALLBACK" in e for e in broken["model_path"]), "the fallback was not reported"
    assert "degraded" in broken["trace"][-1], "the review gate must warn about the fallback"
    assert broken["status"] == "draft_ready_for_clinician_review" and broken["finalized"] is False, \
        "a degraded run still yields a reviewable draft, never a final note"

    extract_path = [e for e in split["model_path"] if e.startswith("extract")]
    judge_path = [e for e in split["model_path"] if e.startswith("faithfulness")]
    assert not any("test-strong-judge" in e for e in extract_path), "extraction must not use the judge model"
    assert any("test-strong-judge" in e and "FALLBACK" in e for e in judge_path), \
        "the faithfulness check must use its own judge model setting"
    assert split["degraded"] is True, "a broken judge model must mark the run degraded"

    print("\nAll scenario checks passed.")


def main():
    if len(sys.argv) > 1:  # a transcript was passed on the command line
        from audit import log_event, new_encounter_id
        state = run_scribe(" ".join(sys.argv[1:]))
        show_note(state, "your transcript")
        rec = log_event("generated", new_encounter_id(), state, source="cli")
        print(f"  saved to audit log: records/notes.jsonl (encounter {rec['encounter_id']})")
        return
    scenarios()


if __name__ == "__main__":
    main()
