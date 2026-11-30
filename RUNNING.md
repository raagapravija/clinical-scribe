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
Runs the 7 built-in scenarios and checks them. It should end with `All scenario checks passed.`

```bash
python run.py "Patient: I have a sore throat. Clinician: There is no fever."
```
Runs one transcript of your own through the pipeline.

## Web screen (easiest way to use it)

```bash
streamlit run app.py
```
Opens a page in your browser (http://localhost:8501). On it you can:

1. Pick a sample or paste your own transcript, then click **Generate note**.
2. See the draft SOAP note. Statements the check could not find in the transcript show in **red**.
3. Fix or delete those lines in the boxes, then click **Re-check edited note**.
4. Enter a clinician name and click **Sign note**. The button stays **locked** while there are
   red flags or edits that have not been re-checked, so nothing unsupported gets signed.
5. Open **Trace** at the bottom to see what each step did and which model it used.

Every note is saved to the audit log (see "Saved records" below). The left sidebar shows which
models are in use and how many notes have been saved. Change them in `.env` and restart the app.
Stop the app with Ctrl+C in the terminal.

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
| 7 | Fake judge: real quote, made-up quote, garbled reply, failed call, unsupported | Only the real quote passes; each other case flags just its own statement |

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
| `sign_refused` | A sign attempt was blocked by open flags |

Each line holds the time, the transcript, the note, the flags, the models used, the trace, and
who signed. All events for one note share an `encounter_id`, so you can follow it from first
draft to signature. Lines are only ever added, never changed.

The test scenarios (`python run.py` with no transcript) do not write to the log.
`records/` is git-ignored, so saved notes never go into the repository. Change the location
with `CLINICAL_SCRIBE_AUDIT_LOG=/path/to/file.jsonl` in `.env`.

To read the log:
```bash
python -c "from audit import read_events; [print(e['time'], e['event'], e['encounter_id'], e['signed_by']) for e in read_events()]"
```
