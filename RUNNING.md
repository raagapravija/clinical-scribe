# How to run the clinical scribe

All data is synthetic. Never run this on a real patient transcript.

## 1. One-time setup

```bash
cd Clinicalscribe
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

`venv` is already created and installed on this machine, so here you only need
`source venv/bin/activate` each time you open a new terminal.

## 2. Settings (`.env`)

`.env` holds your settings and keys. It is git-ignored, so it never gets committed.
`.env.example` is the safe template to share.

As shipped, everything in `.env` is commented out, so the scribe runs **fully offline**:
no key, no cost, the same result every time.

## 3. Run

```bash
python run.py
```
Runs the 6 built-in scenarios and checks them. It should end with `All scenario checks passed.`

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

The left sidebar shows which models are in use. Change them in `.env` and restart the app.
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

The check makes one call per statement, so the strong model is called about 10 times per note.
That is where most of the cost goes.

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
