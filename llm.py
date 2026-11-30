"""The model layer, provider-agnostic, plus the two clinical operations built on it.

A clinical scribe needs the model to do two jobs:

- EXTRACT a structured SOAP note (Subjective, Objective, Assessment, Plan) from an
  encounter transcript, and
- CHECK FAITHFULNESS: decide whether every statement in that note is supported by the
  transcript, so a fabricated symptom, diagnosis, or dose is caught before a clinician sees it.

This file gives you two implementations behind each function:

- a deterministic OFFLINE policy so the whole pipeline runs with no API key, which is what
  makes this example runnable and testable in CI, and
- a real path that works with ANY provider through LangChain's init_chat_model. Set a model
  and a key and it uses OpenAI, Anthropic, Gemini, or any supported provider. You do not
  change the graph to change the model.

ALL DATA HERE IS SYNTHETIC. There is no real protected health information anywhere in this
example, and there must never be.

Selecting a model (any one of these):
    export CLINICAL_SCRIBE_MODEL="gpt-4o-mini"        + OPENAI_API_KEY
    export CLINICAL_SCRIBE_MODEL="claude-sonnet-5"    + ANTHROPIC_API_KEY
    export CLINICAL_SCRIBE_MODEL="gemini-3.6-flash"   + GOOGLE_API_KEY
If CLINICAL_SCRIBE_MODEL is unset, the provider is auto-detected from whichever key is present.

Different model per step (optional). Extraction runs once per note, so a FAST model is fine.
The faithfulness check is the safety net, where a miss lets a made-up statement through, so
give it the STRONGER model:
    export CLINICAL_SCRIBE_EXTRACT_MODEL="gpt-4o-mini"      (+ optional _EXTRACT_PROVIDER)
    export CLINICAL_SCRIBE_JUDGE_MODEL="claude-opus-5-5"    (+ optional _JUDGE_PROVIDER)
A step without its own setting uses CLINICAL_SCRIBE_MODEL, then auto-detect, then offline.
Install the matching integration: langchain-openai, langchain-anthropic, or
langchain-google-genai.
"""
import json
import os
import re

SECTIONS = ("S", "O", "A", "P")  # Subjective, Objective, Assessment, Plan

# Keywords that route a transcript line into a SOAP section. Order is checked P, A, O, then
# Subjective as the default, because a plan or assessment line is the more specific signal.
_PLAN_CUES = ("recommend", "prescrib", "order ", "let us order", "follow up", "refer",
              "ice", "rest", "take ", " mg", "x-ray", "return in", "start ")
_ASSESS_CUES = ("consistent with", "looks like", "this looks", "diagnosis", "assessment",
                "likely", "impression", "suggests")
_OBJECTIVE_CUES = ("exam", "temperature", "blood pressure", "swelling", "tender",
                   "range of motion", "instability", "degrees", "vital", "on examination")

# Auto-detect: (env key that must be present) -> (default model, provider)
_AUTODETECT = [
    ("OPENAI_API_KEY", "gpt-4o-mini", "openai"),
    ("ANTHROPIC_API_KEY", "claude-sonnet-5", "anthropic"),
    ("GOOGLE_API_KEY", "gemini-3.6-flash", "google_genai"),
    ("GEMINI_API_KEY", "gemini-3.6-flash", "google_genai"),
]


def _get_model(role):
    """Return (model, reason) for one step. role is "extract" or "judge".

    model is a provider-agnostic chat model, or None to run offline. reason says WHY, so the
    pipeline can report it instead of silently degrading: "no model configured" is expected,
    but a configured model that fails to load is a problem the operator must see.

    Lookup order: the step's own setting (CLINICAL_SCRIBE_EXTRACT_MODEL or
    CLINICAL_SCRIBE_JUDGE_MODEL), then the shared CLINICAL_SCRIBE_MODEL, then auto-detect.
    """
    prefix = f"CLINICAL_SCRIBE_{role.upper()}"
    model = os.environ.get(f"{prefix}_MODEL")
    provider = os.environ.get(f"{prefix}_PROVIDER")
    if not model:  # no step-specific model: use the shared one (and its provider)
        model = os.environ.get("CLINICAL_SCRIBE_MODEL")
        provider = os.environ.get("CLINICAL_SCRIBE_PROVIDER")
    if not model:
        for key, m, p in _AUTODETECT:
            if os.environ.get(key):
                model, provider = m, p
                break
    if not model:
        return None, "no model configured"
    try:
        from langchain.chat_models import init_chat_model
        # A time limit and few retries, so an overloaded provider fails fast (and is reported
        # as a FALLBACK) instead of hanging the pipeline while the library retries quietly.
        limits = {"timeout": float(os.environ.get("CLINICAL_SCRIBE_TIMEOUT", "60")),
                  "max_retries": int(os.environ.get("CLINICAL_SCRIBE_MAX_RETRIES", "2"))}
        kwargs = {"model_provider": provider} if provider else {}
        try:
            chat = init_chat_model(model, **kwargs, **limits)
        except Exception:
            chat = init_chat_model(model, **kwargs)  # provider does not accept these options
        return chat, f"model {model}"
    except Exception as e:
        return None, f"FALLBACK: model {model} failed to load ({_err(e)})"


def _err(e):
    """One short line for an exception, so traces stay readable."""
    first = (str(e).strip().splitlines() or [""])[0]
    return f"{type(e).__name__}: {first[:120]}"


def _note(events, msg):
    if events is not None:
        events.append(msg)


# --- shared tokenizer -----------------------------------------------------------------

_STOP = {"the", "a", "an", "and", "or", "of", "to", "for", "in", "on", "is", "are", "was",
         "it", "you", "your", "my", "i", "me", "we", "us", "there", "with", "as", "at",
         "that", "this", "not", "no", "any", "had", "has", "have", "been", "about", "over",
         "most", "when", "but", "let", "us", "per", "am", "pm", "he", "she", "they"}


def _tokens(text):
    """Normalized token set: lowercase words and numbers, punctuation stripped, dots kept."""
    text = text.lower()
    raw = re.split(r"[^a-z0-9.]+", text)
    return {t.strip(".") for t in raw if t.strip(".")}


def _salient(statement):
    """The tokens in a statement that carry clinical meaning and must be grounded."""
    out = []
    for t in _tokens(statement):
        if t in _STOP:
            continue
        if len(t) > 2 or any(c.isdigit() for c in t):
            out.append(t)
    return out


# --- EXTRACT: transcript -> SOAP note -------------------------------------------------

def extract_soap(transcript, events=None):
    """Return a SOAP note as {"S":[...], "O":[...], "A":[...], "P":[...]}. Provider-agnostic.

    If `events` is a list, a line describing which path ran (model, offline, or a FALLBACK
    after a model failure) is appended to it, so the caller can surface it in the trace.
    """
    model, reason = _get_model("extract")
    if model is not None:
        try:
            result = _extract_with_model(model, transcript)
            _note(events, f"extract via {reason}")
            return result
        except Exception as e:
            _note(events, f"extract FALLBACK to offline: model call failed ({_err(e)})")
            return _extract_offline(transcript)
    _note(events, f"extract offline ({reason})")
    return _extract_offline(transcript)


_SPEAKERS = ("Patient", "Clinician", "Doctor", "Nurse", "Provider")


def _lines(transcript):
    """Split a 'Speaker: text' transcript into (speaker, text) utterances.

    Handles both one-utterance-per-line transcripts and a single line with inline speaker
    labels (e.g. 'Patient: ... Clinician: ...'), by breaking before each known speaker label.
    """
    for name in _SPEAKERS:
        transcript = re.sub(rf"\s+({name}:)", r"\n\1", transcript)
    out = []
    for raw in transcript.splitlines():
        raw = raw.strip()
        if not raw:
            continue
        if ":" in raw:
            speaker, text = raw.split(":", 1)
            out.append((speaker.strip(), text.strip()))
        else:
            out.append(("", raw))
    return out


def _classify(text):
    t = " " + text.lower() + " "
    if any(cue in t for cue in _PLAN_CUES):
        return "P"
    if any(cue in t for cue in _ASSESS_CUES):
        return "A"
    if any(cue in t for cue in _OBJECTIVE_CUES):
        return "O"
    return "S"


def split_utterances(transcript):
    """Public helper: the (speaker, text) utterances the pipeline will read."""
    return _lines(transcript)


def _extract_offline(transcript):
    """Grounded extraction: each SOAP statement is a verbatim utterance from the transcript.

    Because every statement is copied from the transcript, the faithfulness check below finds
    all of them supported. A real model can paraphrase and summarize, which is exactly why the
    faithfulness check exists: to catch the statements a model invents.
    """
    soap = {s: [] for s in SECTIONS}
    for _speaker, text in _lines(transcript):
        soap[_classify(text)].append(text)
    return soap


# --- CHECK FAITHFULNESS: is every statement supported by the transcript? --------------

def check_faithfulness(transcript, soap, events=None, evidence=None):
    """Return the list of statements NOT supported by the transcript (candidate fabrications).

    Each item is {"section", "statement", "unsupported"} where unsupported lists the reasons
    (missing words offline; the judge's reason, a failed check, or a quote that could not be
    found, with a model). An empty list means every statement is grounded.

    If `evidence` is a list, the model path appends {"section", "statement", "quote"} for
    every statement it found supported: the exact transcript line that proves it.
    """
    model, reason = _get_model("judge")
    if model is not None:
        try:
            result = _faithfulness_with_model(model, transcript, soap, evidence)
            _note(events, f"faithfulness via {reason}")
            return result
        except Exception as e:
            _note(events, f"faithfulness FALLBACK to offline: model call failed ({_err(e)})")
            return _faithfulness_offline(transcript, soap)
    _note(events, f"faithfulness offline ({reason})")
    return _faithfulness_offline(transcript, soap)


# Words that negate what follows them in the same clause ("no fever", "denies pain").
_NEGATIONS = {"no", "not", "never", "denies", "denied", "deny", "without", "negative", "none"}
# A negation's scope ends at punctuation or at a word that starts a new clause.
_CLAUSE_BREAK = re.compile(r"[.,;:!?]|\b(?:and|but|however|although|though)\b")


def _polarity(text):
    """Map each token to the set of polarities it appears with: "+" asserted, "-" negated.

    Deliberately simple: a negation word negates every token after it until the clause ends.
    "I have not had any fever and there was no injury" -> fever "-", injury "-".
    It is good enough to catch a flipped finding ("no fever" in the transcript, "had fever"
    in the note), which pure word overlap misses because the word "fever" appears in both.
    """
    seen = {}
    text = re.sub(r"n't\b", " not", text.lower())
    for clause in _CLAUSE_BREAK.split(text):
        negated = False
        # Ordered words (not the _tokens set), so "no" applies only to the words AFTER it.
        for tok in (t.strip(".") for t in re.split(r"[^a-z0-9.]+", clause)):
            if not tok:
                continue
            if tok in _NEGATIONS:
                negated = True
                continue
            seen.setdefault(tok, set()).add("-" if negated else "+")
    return seen


def _faithfulness_offline(transcript, soap):
    """Flag statements with words the transcript never says, or whose negation is flipped."""
    source = _tokens(transcript)
    source_pol = _polarity(transcript)
    flags = []
    for section in SECTIONS:
        for statement in soap.get(section, []):
            salient = sorted(_salient(statement))
            missing = [tok for tok in salient if tok not in source]
            stmt_pol = _polarity(statement)
            flipped = []
            for tok in salient:
                if tok in missing or tok not in stmt_pol or tok not in source_pol:
                    continue
                # The statement uses this word with a polarity the transcript never uses it with.
                for pol in stmt_pol[tok] - source_pol[tok]:
                    said = "negated" if pol == "+" else "asserted"
                    flipped.append(f"{tok} (only {said} in transcript)")
            if missing or flipped:
                flags.append({"section": section, "statement": statement,
                              "unsupported": missing + flipped})
    return flags


# --- real path: any provider via init_chat_model --------------------------------------

_EXTRACT_SYSTEM = (
    "You are a clinical scribe. Read the encounter transcript and write a SOAP note. "
    "Use ONLY information stated in the transcript. Never add a symptom, finding, diagnosis, "
    "medication, or dose that is not in the transcript. Return STRICT JSON with keys "
    "S, O, A, P, each a list of short statement strings. No prose outside the JSON.\n"
    "S = Subjective (what the patient reports). O = Objective (exam findings, vitals). "
    "A = Assessment (the clinician's impression or diagnosis). P = Plan (next steps)."
)

_JUDGE_SYSTEM = (
    "You are a strict faithfulness checker for clinical notes. You get a transcript and ONE "
    "statement from a draft note. Decide whether the transcript directly supports the "
    "statement. If the statement adds anything not present in the transcript (a symptom, "
    "finding, diagnosis, drug, dose, number, side, or a flipped negation), it is UNSUPPORTED. "
    "When in doubt, answer UNSUPPORTED.\n"
    "Reply with STRICT JSON only, no other text:\n"
    '{"verdict": "SUPPORTED" or "UNSUPPORTED", '
    '"quote": "the exact words copied from the transcript that prove it, or empty if unsupported", '
    '"reason": "a few words, only if unsupported"}\n'
    "The quote must be copied character for character from the transcript."
)


def _text(resp):
    """The reply as plain text. Some providers (e.g. newer Gemini) return a list of content
    parts instead of a string, so join the text parts."""
    content = getattr(resp, "content", "") or ""
    if isinstance(content, list):
        content = "".join(p if isinstance(p, str) else p.get("text", "")
                          for p in content if isinstance(p, (str, dict)))
    return str(content)


def _extract_with_model(model, transcript):
    resp = model.invoke([("system", _EXTRACT_SYSTEM), ("human", f"TRANSCRIPT:\n{transcript}")])
    content = _text(resp).strip()
    content = re.sub(r"^```(json)?|```$", "", content, flags=re.MULTILINE).strip()
    data = json.loads(content)
    return {s: [str(x) for x in data.get(s, [])] for s in SECTIONS}


def _norm(text):
    """Lowercase, straighten quotes, collapse spaces: for checking a quote is really there."""
    text = text.lower().replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", text).strip(" .,;:\"'")


def _quote_in(quote, source):
    """True if every part of the quote (parts may be joined with "...") is in the transcript."""
    parts = [_norm(p) for p in re.split(r"\.\.\.|\u2026", quote)]
    parts = [p for p in parts if p]
    return bool(parts) and all(p in source for p in parts)


def _parse_verdict(raw):
    """Read the judge's JSON reply. Returns (verdict, quote, reason) or None if unreadable."""
    raw = re.sub(r"^```(json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    verdict = str(data.get("verdict", "")).strip().upper()
    if verdict not in ("SUPPORTED", "UNSUPPORTED"):
        return None
    return verdict, str(data.get("quote") or "").strip(), str(data.get("reason") or "").strip()


def _faithfulness_with_model(model, transcript, soap, evidence=None):
    """Check every statement ON ITS OWN, as separate calls run in parallel.

    One call per statement keeps each check isolated: the judge sees only the transcript and
    that one claim. Running them in parallel only changes the waiting time, not the checks.

    Fail-safe rules (each one blocks signing for that statement):
    - the call for that statement failed            -> "check failed"
    - the reply could not be read                    -> "check reply unreadable"
    - the judge said UNSUPPORTED                     -> the judge's reason
    - the judge said SUPPORTED but its quote is not
      really in the transcript (a made-up quote)     -> "proof quote not found in transcript"
    If EVERY call fails (bad key, provider down), raise, so the caller falls back offline and
    reports it, instead of flagging every statement.
    """
    items = [(section, statement) for section in SECTIONS for statement in soap.get(section, [])]
    if not items:
        return []
    requests = [[("system", _JUDGE_SYSTEM),
                 ("human", f"TRANSCRIPT:\n{transcript}\n\nSTATEMENT: {statement}")]
                for _section, statement in items]
    workers = int(os.environ.get("CLINICAL_SCRIBE_JUDGE_CONCURRENCY", "5"))
    replies = model.batch(requests, config={"max_concurrency": workers}, return_exceptions=True)

    failures = [r for r in replies if isinstance(r, Exception)]
    if len(failures) == len(replies):
        raise failures[0]

    source = _norm(transcript)
    flags = []
    for (section, statement), reply in zip(items, replies):
        def flag(why):
            flags.append({"section": section, "statement": statement, "unsupported": [why]})
        if isinstance(reply, Exception):
            flag(f"check failed ({_err(reply)})")
            continue
        parsed = _parse_verdict(_text(reply))
        if parsed is None:
            flag("check reply unreadable")
            continue
        verdict, quote, why = parsed
        if verdict == "UNSUPPORTED":
            flag(why or "judged unsupported")
        elif not _quote_in(quote, source):
            flag("proof quote not found in transcript")
        elif evidence is not None:
            evidence.append({"section": section, "statement": statement, "quote": quote})
    return flags
