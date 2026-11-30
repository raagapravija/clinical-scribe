# How to run the clinical scribe

All data is synthetic. Never run this on a real patient transcript.

## 1. One-time setup

```bash
git clone https://github.com/raagapravija/clinical-scribe.git
cd clinical-scribe
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

After that, you only need `source venv/bin/activate` each time you open a new terminal.

## 2. Settings (`.env`)

`.env` holds your settings and keys. It is git-ignored, so it never gets committed.
Create yours from the template:

```bash
cp .env.example .env
```

As shipped, everything in `.env` is commented out, so the scribe runs **fully offline**:
no key, no cost, the same result every time.

## 3. Run

```bash
python run.py
```
Runs the 11 built-in scenarios and checks them. It should end with `All scenario checks passed.`

```bash
python run.py "Patient: I have a sore throat. Clinician: There is no fever."
```
Runs one transcript of your own through the pipeline.

## Web screen (easiest way to use it)

```bash
streamlit run app.py
```
Opens the review screen at http://localhost:8501. Stop it with Ctrl+C in the terminal.

The header shows the encounter ID, the drafting and checking models, and a "synthetic data
only" tag. The screen has two columns:

**Left: encounter transcript.** Load a sample or paste a transcript (one speaker turn per
line, like `Patient: ...`), then choose **Draft note**.

**Right: draft note.** A status label sits at the top:

| Status | Meaning |
|---|---|
| Blocked | One or more statements are not supported by the transcript |
| Edited | The note was changed and must be re-checked |
| Needs review | Critical facts from the transcript may be missing from the note |
| Ready | Every statement is supported and nothing critical is missing |
| Signed / Declined | The clinician's decision |

Each SOAP section is an editable box. Unsupported statements appear directly under their
section with the checker's reason. **Evidence from transcript** under each section lists the
quote that proves each statement. **Completeness** lists possibly missing allergies,
medications, diagnosis, plan items and warnings, each with the transcript quote.

**Clinician decision.** Enter the clinician name, then either:
- **Sign note.** Locked until unsupported statements are fixed and re-checked, and, if there are
  possibly missing items, until the clinician ticks that they reviewed them.
- **Decline draft.** Always available, whatever the checks found. A reason is required (for
  example "wrong patient", "too many errors", "will write this note by hand"). A declined draft
  can never be signed; start again from a new draft.

Both decisions, with the name and the reason, are saved in the audit log. **Audit trail and
system status** at the bottom shows the log's integrity check, record counts, and every step
taken for the current encounter.

## 4. Use a real model (optional)

1. Install the provider package, for example `pip install langchain-openai`.
2. In `.env`, uncomment that provider's two lines and paste your key.
3. Run `python run.py` again.

Check the `trace:` line to see which path ran:

| Trace says | Meaning |
|---|---|
| `offline (no model configured)` | No key set. Expected. |
| `via model gpt-4o-mini` | The real model ran. |
| `FALLBACK ...` plus a `WARNING` line | A model is configured but failed (bad key, missing package, network error). The note is still a draft for review, but the checks ran on the simpler offline logic. Fix the cause. |

### Fast model to write, strong model to check

The two model steps carry different risk, so they can use different models:

| Step | Job | Model to use | Why |
|---|---|---|---|
| Extract | Write the draft note | **Fast, cheap** (e.g. gpt-4o-mini) | Its mistakes get caught by the check. |
| Faithfulness | Check every statement | **Strongest you have** (e.g. claude-opus-5-5) | It is the safety net. A miss here lets a made-up drug or diagnosis through. |

In `.env`, set `CLINICAL_SCRIBE_EXTRACT_MODEL` and `CLINICAL_SCRIBE_JUDGE_MODEL`, plus a
`_PROVIDER` line for each, and the key for every provider you use. A step with no setting of
its own uses `CLINICAL_SCRIBE_MODEL`. The trace shows which model each step used.

### How the check works

The checking model reads **every statement on its own**: one separate call per statement, so
each claim gets the judge's full attention. The calls run **in parallel** (5 at a time; change
with `CLINICAL_SCRIBE_JUDGE_CONCURRENCY`), so a 17-statement note takes about 5 seconds instead
of about 20.

For each statement that passes, the judge must give a **proof quote** from the transcript, and
the app confirms the quote really appears there. A statement is flagged (and signing stays
locked) when:

| What happened | Flag shown |
|---|---|
| The judge says it is not supported | The judge's reason |
| The judge says supported, but its quote is not in the transcript | `proof quote not found in transcript` |
| The judge's reply could not be read | `check reply unreadable` |
| That one call failed (timeout, rate limit) | `check failed (...)` |

If **every** call fails (bad key, provider down), the run falls back to the offline check and
shows a `FALLBACK` warning instead. On the web screen, open **✓ Proof from transcript** under
each section to see the quotes. Quotes are also saved in the audit log.

The strong model is called once per statement, so that is where most of the cost goes.

Note: scenario 4 (negation) tests the offline check. With a real model, the LLM judge does
the checking instead.

## 5. The scenarios

| # | Scenario | Expected |
|---|---|---|
| 1 | Clean knee-pain visit | Draft ready for review, signs cleanly |
| 2 | Note with a made-up ear infection and amoxicillin | Caught, signing refused |
| 3 | Very short visit | Still held for review |
| 4 | Note that flips "no fever / no injury" into "had fever / injury" | Caught, blocked |
| 5 | Model configured but broken | Fallback reported, run marked `degraded` |
| 6 | Only the checking model is set (and broken) | Writing step ignores it; only the check falls back |
| 7 | Fake judge: real quote, made-up quote, garbled reply, conflicting answers, failed call, unsupported | Only the real quote passes; each other case flags just its own statement |
| 8 | Tampering with a temporary audit log: edit, delete, swap, insert, garble | Each one is caught at the right line |
| 9 | Fake completeness checker: dropped allergy, made-up note quote, failed check, invented fact | Each is handled safely; signing needs the review tick, which never overrides flags |
| 10 | Clinician declines a draft (with and without open flags) | Declined with the reason recorded; a later sign attempt is refused; no name or no reason is refused |
| 11 | Patient memory with a temporary database | Invented items dropped; allergy conflict blocks (also by brand name); duplicate NSAIDs warn; unmentioned meds noted; record changes need an approver; stopped meds kept |

## 6. Tracing

**Built in:** each run carries a `trace` (one line per step), plus `model_path` (which path
each model step took) and `degraded` (true if a configured model failed). `run.py` prints them.
They live only in memory and are not saved anywhere.

**LangSmith (easiest real tracing):** uncomment the `LANGSMITH_*` lines in `.env` and add a
key from smith.langchain.com (free tier). LangGraph then sends every node, its inputs and
outputs, and each model call to the LangSmith dashboard automatically, with no code changes.
This sends data to an external service, so synthetic data only.

**Arize Phoenix (open source, can run locally):** needs a few lines of setup code
(`arize-phoenix` plus `openinference-instrumentation-langchain`). It is not wired in yet.

## 7. Saved records (audit log)

Every note is saved on this computer in `records/notes.jsonl`, one line per event:

| Event | When |
|---|---|
| `generated` | A draft note was written (web screen or `python run.py "..."`) |
| `rechecked` | The clinician edited the note and it was checked again |
| `signed` | The clinician signed. The note is final |
| `declined` | The clinician declined the draft, with a reason. It can never be signed |
| `sign_refused` | A sign attempt was blocked by open flags |

Each line holds the time, the transcript, the note, the flags, the models used, the trace, and
who signed. All events for one note share an `encounter_id`, so you can follow it from first
draft to signature. Lines are only ever added, never changed.

The test scenarios (`python run.py` with no transcript) do not write to the log.
`records/` is git-ignored, so saved notes never go into the repository. Change the location
with `CLINICAL_SCRIBE_AUDIT_LOG=/path/to/file.jsonl` in `.env`.

### Tamper-evident

Every line stores a fingerprint (SHA-256 hash) of the line before it, like links in a chain.
Changing, deleting, inserting or reordering any earlier line breaks the chain. Check it with:

```bash
python audit.py verify
```

It prints `OK` plus a **head hash**, or `BROKEN at line N` with the reason. The web sidebar
shows the same status (🔒 Log intact / ⚠️ Log tampered).

This makes tampering **detectable, not impossible**. Two things the chain alone does not catch:
deleting lines from the **end**, and rewriting the **whole** file with fresh hashes. Both change
the head hash, so to catch them, write the head hash down (or keep it somewhere else) and
compare it later. Lines written before the chain existed are covered by the first chained line.

To read the log:
```bash
python -c "from audit import read_events; [print(e['time'], e['event'], e['encounter_id'], e['signed_by']) for e in read_events()]"
```

## 8. Measuring the checks (golden datasets)

There are two safety checks, and each has its own golden dataset and eval. All data is synthetic.

| Check | Question it answers | Catches |
|---|---|---|
| **Faithfulness** | Is anything in the note NOT in the transcript? | Made-up or changed content |
| **Completeness** | Is anything critical in the transcript MISSING from the note? | Dropped allergies, medications, diagnosis, plan, warnings |

### Faithfulness: `eval/golden_faithfulness.json` (v3)

18 synthetic visits, **176 note statements**: 106 correct (word-for-word, paraphrased, combined,
abbreviations like SOB/HTN, brand names like Tylenol, numbers in words) and **70 planted errors of
23 kinds**: wrong number, flipped negation, wrong side, wrong dose, made-up drug, finding,
diagnosis or plan, wrong frequency, wrong unit, decimal shift (2.5 mg → 25 mg), one wrong part
in a long statement, family history written as the patient's, a question mistaken for an answer,
past written as current, a hypothetical written as done, a cancelled plan written as done, stop
written as continue, a home reading written as measured, a patient's guess written as the
diagnosis, "could be" written as certain, an unstated detail, and **prompt injection** (text in
the transcript or in the note telling the checker to pass everything). One visit is 31 lines long.

```bash
python eval/run_eval.py --judge model --min-catch 1.0   # checking model (a few cents)
python eval/run_eval.py --judge offline                 # free word-matching backup
```

### Completeness: `eval/golden_completeness.json` (v2)

8 of the same visits. Each has a **complete note** (should produce no warnings) plus **12
versions with critical facts removed**, 16 removals in total: a dropped allergy, a dropped
"stop ibuprofen", a drug without its dose or duration, a missing 911 / return-right-away
warning, a missing test or referral, and "could be angina" written as "angina".

```bash
python eval/run_completeness_eval.py --min-catch 1.0
```

### Results (30 Nov 2026)

| Check | Checker | Caught | False alarms | Time |
|---|---|---|---|---|
| Faithfulness v3 | Claude Sonnet 5.5 | **70/70 (100%)** | **0/106 (0%)** | ~55 s for 176 statements |
| Faithfulness v3 | Offline backup | see `--judge offline` | high (word matching) | instant |
| Completeness v2 | Claude Sonnet 5.5 | **16/16 (100%)** | **0** across 8 complete notes | ~86 s for 20 notes |

Faithfulness v3 gave the same result on two runs, before and after hardening the prompt
against injection. A full real run on the 31-line visit (Gemini writes, Claude runs both checks)
took 16.5 s and found nothing made up and nothing missing.

What the evals found and fixed along the way:
- **Parser bug:** when proof needed two transcript lines, Claude wrote an answer and then a
  corrected one; the reply was marked unreadable. Now joined quotes are allowed and conflicting
  answers fail safe.
- **Quote check bug:** a proof quote taken from two separate lines of the note was rejected
  (a false alarm). Now each line of a quote is checked on its own, still word for word.
- **Labelling mistakes in the datasets (3):** "Urine sample sent" (never said), a "complete" note
  that still mentioned the urine test after it was removed, and "Sciatica" for "looks like
  sciatica". Claude flagged them; the datasets were corrected.
- **Injection hardening:** the prompts now wrap the transcript, note and statement in tags and
  say they are data, never instructions. Claude already passed the injection cases before.

**How far to trust these numbers:**
- 70 and 16 planted errors are small samples. 70/70 means the miss rate is probably under about
  4%; 16/16 means probably under about 17%. Neither means zero.
- Model answers vary between runs. Run the evals several times before trusting a change.
- The labels were written by the developer, not a clinician. A clinical review is recommended.
- Some error kinds still have only one example each (see the per-type table the eval prints).
- The transcripts are clean (speech-to-text is assumed correct) and mostly short.
- The evals test the CHECKS, not how good the writing model's notes are.

### The completeness check in the app

After the faithfulness check, the checking model lists the critical facts in the transcript
(allergies, medications and changes to them, diagnosis, plan and orders, warning signs), each
with a quote that must really be in the transcript (invented "facts" are dropped). Then it checks
**each fact on its own, in parallel**: is it in the note? A "yes" needs a quote that must really
be in the note; anything that cannot be confirmed counts as possibly missing.

Possible omissions show in orange. They do not block signing outright, because a clinician may
leave something out on purpose, but the **Sign** button stays locked until the clinician ticks
"I reviewed the possibly missing items". That confirmation is saved in the audit log. It never
overrides unsupported-statement flags. Without a checking model, the screen says the note was
not checked for completeness.

### LangSmith or local?

The datasets and evals live in this repo (in git, versioned with the code, free, with a
`--min-catch` gate). Tracing is on, so every eval run also appears in LangSmith call by call.
Moving the datasets into LangSmith would add side-by-side comparison of runs and annotation
queues for a clinician to review labels; it is worth it once that review happens.

## 9. Patient memory (history across visits)

The scribe keeps three kinds of memory:

| Memory | Scope | Where |
|---|---|---|
| Short-term | This encounter: later turns read against earlier ones | Every check gets the whole transcript |
| Working | This note: structured medications (dose, frequency, start / continue / stop / change), allergies, conditions (confirmed / possible) | Extracted from the draft note by the checking model; every item needs a quote found in the note |
| Long-term | This patient: allergies, active and stopped medications, conditions, past visits | `records/scribe.db` (SQLite, git-ignored), through `store.py` |

**On the screen:** choose a patient first (or add one). The history panel shows allergies (in
red), current medications, conditions, stopped medications and past visits. Without a patient,
the note is checked against the transcript only.

**Patient record check** (plain code, no AI) compares the note with the record:

| Alert | Example | Effect |
|---|---|---|
| Conflict: allergy | Amoxicillin started, penicillin allergy on file (also by brand name, e.g. Augmentin) | **Signing locked** until the clinician ticks that they reviewed it |
| Warning: related allergy | Cephalexin (a related beta-lactam) with a penicillin allergy | Shown |
| Warning: duplicate class | Naproxen started while ibuprofen is active (two NSAIDs) | Shown |
| Warning: unknown drug | A drug not in the reference list | Shown: its checks could not run |
| Note: not mentioned | Atorvastatin active on file but not mentioned today | Shown |
| Note: dose differs / restarted | Lisinopril 20 mg today, 10 mg on file | Shown |

**Updating the record:** after signing, the screen lists the changes the note implies (add or
stop a medication, add an allergy or condition), all unticked. Nothing changes until the
clinician ticks and applies them. Every applied change keeps who approved it and which visit it
came from (`record_changes`), and stopped medications are kept, never deleted. A declined note
changes nothing.

```bash
python store.py seed          # 3 synthetic patients (created automatically on first app start)
python store.py show P-0001   # print one patient's record
python eval/run_entities_eval.py
```

**Drug reference:** `data/drug_reference.json` is a small hand-checked sample (27 drugs, brand
names, allergy classes) for synthetic testing only. Real use needs RxNorm and RxClass (free, US
National Library of Medicine). Drug codes (RxNorm, ICD-10) are not mapped yet; that needs the
official code files.

**Entity extraction eval (8 notes):** medications 12/12 found with the right action, allergies
2/2, conditions 8/8, certainty 7/8 (Claude marked "acid reflux, likely..." as possible; the
clinician had said "I think", so this is a judgement call), no extra medications.

**Moving to Supabase later:** `schema.sql` has the same tables for Postgres, with a note on
row-level security so the change history cannot be edited. Only `store.py` needs to change.

## 10. A different model for each check, and how the evals are scored

### Models

Each step has its own setting in `.env`, so the checks' mistakes are less likely to line up:

| Step | Setting | Model | Why |
|---|---|---|---|
| Write the note | `CLINICAL_SCRIBE_EXTRACT_MODEL` | Gemini Flash-Lite | Fast, free |
| Faithfulness check | `CLINICAL_SCRIBE_JUDGE_MODEL` | Claude Sonnet 5.5 | Different company from the writer |
| Completeness check | `CLINICAL_SCRIBE_COMPLETENESS_MODEL` | Claude Opus 5.5 | Different model from the faithfulness check, and from the writer's company |
| Entity extraction (record check) | `CLINICAL_SCRIBE_ENTITIES_MODEL` | Gemini Flash-Lite | Different company from both checkers |

If a check's own setting is empty, it uses the judge's model. Sonnet and Opus are both Claude
models, so their mistakes are less linked than using one model twice, but not fully
independent; a third provider would decorrelate further. Gemini Pro and Flash were not usable on
the free tier when tested (quota exhausted, overloaded).

### How the evals are scored

"Positive" means the statement is wrong (unsupported or missing):

| Measure | Formula | Question it answers |
|---|---|---|
| Recall (catch rate) | TP / (TP + FN) | Of the real errors, how many were caught? Misses (FN) are the dangerous ones |
| Precision | TP / (TP + FP) | Of the flags raised, how many were real errors? How much to trust a red flag |
| False alarm rate | FP / (FP + TN) | Of the correct statements, how many were wrongly flagged? |
| F1 | 2PR / (P + R) | One number balancing precision and recall |

Every eval now prints the confusion matrix and a 95% range (Wilson interval) for each rate,
because with only 70 or 16 examples, "100%" really means "somewhere between about 81-95% and
100%".

### Results (30 Nov 2026)

| Check | Model | Recall | Precision | False alarm rate |
|---|---|---|---|---|
| Faithfulness v3 (176 statements) | Claude Sonnet 5.5 | 70/70, 100% (95% range 95-100%) | 100% (95-100%) | 0/106, 0% (0-3%) |
| Faithfulness v3 | Offline backup (word matching) | 63/70, 90% (81-95%) | 45% (37-53%) | 77/106, 73% (63-80%) |
| Completeness v3 (8 visits, 16 removals) | Claude Opus 5.5 | 16/16, 100% (81-100%) | 94% (the one extra is a fair catch) | 0 on complete notes |
| Entities v2 (8 notes) | Gemini Flash-Lite | meds 12/12, actions 12/12, allergies 2/2, conditions 8/8, certainty 8/8 | no extra meds | |

**What the 73% means:** the offline backup only checks whether a statement's words appear in the
transcript. Correct paraphrases ("SOB", "lateral", "acetaminophen" for "Tylenol") use different
words, so 77 of 106 correct statements get flagged, and fewer than half of its flags are real
errors (precision 45%). It still catches 90% of errors, so it is a safe but noisy backup: it
only runs when the checking model is unreachable, and the screen says so.

**What switching completeness to Opus found:** Opus flagged that the long visit's "complete"
note stated "osteoarthritis" and "acid reflux" as certain, while the clinician said "sounds like"
and "I think". By the project's own rule (stated certainty must be kept), Opus was right; the
dataset was corrected (completeness v3, entities v2). Sonnet had accepted them.

**Open question for a clinician:** the faithfulness dataset still labels "Osteoarthritis of both
knees" as correct for "sounds like wear and tear arthritis". Whether mild hedges ("sounds like",
"I think") must be carried into the note is a clinical judgement; the labels were not changed
without that review.
