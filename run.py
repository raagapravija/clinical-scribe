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

from scribe import run_scribe, sign_note, SECTIONS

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
            statement = req[-1][1].split("STATEMENT: ", 1)[1]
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
    judge = FakeJudge({
        good: '{"verdict": "SUPPORTED", "quote": "I have had pain in my right knee for about two weeks", "reason": ""}',
        fake_quote: '{"verdict": "SUPPORTED", "quote": "Your temperature is 101 degrees", "reason": ""}',
        garbled: "Looks fine to me!",
        failed: TimeoutError("simulated timeout"),
        made_up: '{"verdict": "UNSUPPORTED", "quote": "", "reason": "ear diagnosis never discussed"}',
    })
    note = {"S": [good], "O": [fake_quote], "A": [garbled, made_up], "P": [failed]}
    evidence = []
    flags = _faithfulness_with_model(judge, CLEAN_TRANSCRIPT, note, evidence)
    why = {f["statement"]: f["unsupported"][0] for f in flags}

    print("\n=== 7. Judge fail-safe rules (fake judge, offline) ===")
    for e in evidence:
        print(f"  PASS  {e['statement']}  <- proof: \"{e['quote']}\"")
    for stmt, reason in why.items():
        print(f"  FLAG  {stmt}  <- {reason}")

    assert len(judge.calls) == 5, "every statement must get its own separate check"
    assert judge.config and judge.config.get("max_concurrency", 0) >= 1, "checks must run with a concurrency cap"
    assert [e["statement"] for e in evidence] == [good], "only the statement with a real quote passes"
    assert why[fake_quote] == "proof quote not found in transcript", "a made-up proof quote must be caught"
    assert why[garbled] == "check reply unreadable", "an unreadable reply must fail safe"
    assert why[failed].startswith("check failed"), "a failed call must flag only that statement"
    assert why[made_up] == "ear diagnosis never discussed", "the judge's reason must be shown"

    everything_fails = FakeJudge({good: ConnectionError("down")})
    try:
        _faithfulness_with_model(everything_fails, CLEAN_TRANSCRIPT, {"S": [good]})
        raise AssertionError("if every call fails, the check must raise so the run falls back offline")
    except ConnectionError:
        pass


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
