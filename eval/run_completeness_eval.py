"""Measure the completeness (omission) check against its golden dataset.

    python eval/run_completeness_eval.py
    python eval/run_completeness_eval.py --min-catch 1.0   # exit code 1 if any omission is missed

For each visit in eval/golden_completeness.json it runs the check on:
  - the COMPLETE note: anything reported missing is a false alarm
  - each VARIANT with critical facts removed: each removed fact should be reported missing

It needs the checking model (there is no offline version of this check). Results are saved in
eval/results/ (git-ignored). ALL DATA IS SYNTHETIC.
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(ROOT, ".env"))
except ImportError:
    pass

from llm import _completeness_with_model, _get_model  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "eval"))
from metrics import wilson  # noqa: E402

DATASET = os.path.join(ROOT, "eval", "golden_completeness.json")
TRANSCRIPTS = os.path.join(ROOT, "eval", "golden_faithfulness.json")
RESULTS = os.path.join(ROOT, "eval", "results")


def matches(item, reported):
    """Does this reported missing fact correspond to the expected omission?"""
    text = f"{reported['fact']} {reported['quote']}".lower()
    return any(phrase.lower() in text for phrase in item["any_of"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min-catch", type=float, default=None)
    args = ap.parse_args()

    model, reason = _get_model("completeness")
    if model is None:
        sys.exit(f"The completeness check needs a checking model: {reason}")
    data = json.load(open(DATASET, encoding="utf-8"))
    transcripts = {c["id"]: "\n".join(c["transcript"])
                   for c in json.load(open(TRANSCRIPTS, encoding="utf-8"))["cases"]}
    print(f"Completeness dataset v{data['version']}: {len(data['cases'])} visits")
    print(f"Checker: {reason}\n")

    expected_total = caught_total = 0
    false_alarms, misses, extras, failures, rows = [], [], [], 0, []
    started = time.time()
    for case in data["cases"]:
        transcript = transcripts[case["transcript_id"]]
        runs = [("complete", case["complete_note"], [])] + \
               [(v["id"], v["note"], v["expected_missing"]) for v in case["variants"]]
        for run_id, note, expected in runs:
            events = []
            reported = _completeness_with_model(model, transcript, note, events)
            failures += sum(r["why"].startswith(("check failed", "check reply unreadable")) for r in reported)
            used = set()
            caught = []
            for item in expected:
                hit = next((i for i, r in enumerate(reported) if i not in used and matches(item, r)), None)
                if hit is None:
                    misses.append((case["transcript_id"], run_id, item["label"]))
                else:
                    used.add(hit)
                    caught.append(item["label"])
            leftover = [r for i, r in enumerate(reported) if i not in used]
            if run_id == "complete":
                false_alarms += [(case["transcript_id"], r) for r in leftover]
            else:
                extras += [(case["transcript_id"], run_id, r) for r in leftover]
            expected_total += len(expected)
            caught_total += len(caught)
            rows.append({"visit": case["transcript_id"], "note": run_id, "expected": [e["label"] for e in expected],
                         "caught": caught, "reported": reported, "events": events})
            tag = "complete note" if run_id == "complete" else f"variant {run_id}"
            print(f"  {case['transcript_id']:<22} {tag:<34} "
                  + (f"{len(leftover)} false alarm(s)" if run_id == "complete"
                     else f"{len(caught)}/{len(expected)} omissions caught"))
    elapsed = time.time() - started
    catch = caught_total / expected_total if expected_total else 1.0
    complete_notes = len(data["cases"])

    flagged_total = caught_total + len(false_alarms) + len(extras)
    precision = caught_total / flagged_total if flagged_total else float("nan")
    rlo, rhi = wilson(caught_total, expected_total)
    plo, phi = wilson(caught_total, flagged_total)
    print("\n=== Results ===")
    print(f"  Recall (catch rate): {caught_total}/{expected_total} removed critical facts reported missing "
          f"({catch:.0%}, 95% range {rlo:.0%}-{rhi:.0%})")
    print(f"  Precision:           {caught_total}/{flagged_total} of all items reported missing were real removals "
          f"({precision:.0%}, 95% range {plo:.0%}-{phi:.0%})")
    print("                       (strict: counts every extra item as wrong, even fair ones)")
    print(f"  False alarms: {len(false_alarms)} reported missing across {complete_notes} COMPLETE notes")
    print(f"  Other extra items reported in the variants: {len(extras)} (review them: some may be fair)")
    print(f"  Checks that failed or were unreadable: {failures} (these count as missing, the safe side)")
    print(f"  Time: {elapsed:.1f}s")

    print(f"\n  MISSED OMISSIONS ({len(misses)}) - the note would be signed without these:")
    for visit, run_id, label in misses:
        print(f"    [{visit} / {run_id}] {label}")
    if not misses:
        print("    none")
    print(f"\n  FALSE ALARMS ON COMPLETE NOTES ({len(false_alarms)}):")
    for visit, r in false_alarms:
        print(f"    [{visit}] {r['category']}: {r['fact']}  <- {r['why']}")
    if not false_alarms:
        print("    none")
    if extras:
        print(f"\n  EXTRA ITEMS IN VARIANTS ({len(extras)}):")
        for visit, run_id, r in extras:
            print(f"    [{visit} / {run_id}] {r['category']}: {r['fact']}  <- {r['why']}")

    os.makedirs(RESULTS, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out = os.path.join(RESULTS, f"{stamp}-completeness.json")
    json.dump({"time": stamp, "checker": reason, "dataset_version": data["version"], "catch_rate": catch,
               "false_alarms": len(false_alarms), "extras": len(extras), "seconds": round(elapsed, 1),
               "rows": rows}, open(out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"\nSaved: {os.path.relpath(out, ROOT)}")
    if args.min_catch is not None and catch < args.min_catch:
        print(f"FAIL: catch rate {catch:.0%} is below the required {args.min_catch:.0%}")
        sys.exit(1)


if __name__ == "__main__":
    main()
