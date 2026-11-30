"""Measure the faithfulness check against the golden dataset.

    python eval/run_eval.py                 # uses the checking model from .env (or offline if none)
    python eval/run_eval.py --judge offline # the simple word-matching backup check (free)
    python eval/run_eval.py --judge model   # the checking model (costs a little per run)

For every labelled statement in eval/golden_faithfulness.json it asks: did the checker call it
right? It reports:

    catch rate       of the planted errors, how many were flagged      (misses are DANGEROUS)
    false alarm rate of the correct statements, how many were flagged  (costs reviewer time)

plus a breakdown by error type and a list of every miss and false alarm. Results are saved in
eval/results/ (git-ignored). Use --min-catch to fail (exit code 1) below a catch rate, so this
can guard changes to the prompt or model.

ALL DATA IS SYNTHETIC.
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(ROOT, ".env"))
except ImportError:
    pass

from llm import _faithfulness_offline, _faithfulness_with_model, _get_model, SECTIONS  # noqa: E402

DATASET = os.path.join(ROOT, "eval", "golden_faithfulness.json")
RESULTS = os.path.join(ROOT, "eval", "results")


def check_case(case, judge, model):
    """Run the checker on one visit. Returns {(section, text): (flagged, reason, quote)}."""
    transcript = "\n".join(case["transcript"])
    note = {s: [st["text"] for st in case["statements"] if st["section"] == s] for s in SECTIONS}
    evidence = []
    if judge == "offline":
        flags = _faithfulness_offline(transcript, note)
    else:
        flags = _faithfulness_with_model(model, transcript, note, evidence)
    # Offline gives no proof quotes, so anything it did not flag counts as passed. The model
    # path returns either a flag or a verified quote for every statement; a statement with
    # neither is treated as flagged ("no verdict returned"), the safe side.
    out = {}
    if judge == "offline":
        for st in case["statements"]:
            out[(st["section"], st["text"])] = (False, "", "")
    for f in flags:
        out[(f["section"], f["statement"])] = (True, "; ".join(f["unsupported"]), "")
    for e in evidence:
        out[(e["section"], e["statement"])] = (False, "", e["quote"])
    return out


def pct(n, d):
    return f"{100 * n / d:.0f}%" if d else "n/a"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--judge", choices=["auto", "offline", "model"], default="auto")
    ap.add_argument("--min-catch", type=float, default=None,
                    help="exit with code 1 if the catch rate is below this (0 to 1)")
    args = ap.parse_args()

    model, model_name = None, "offline word-matching check"
    judge = args.judge
    if judge in ("auto", "model"):
        model, reason = _get_model("judge")
        if model is None:
            if judge == "model":
                sys.exit(f"No checking model available: {reason}")
            judge = "offline"
        else:
            judge, model_name = "model", reason
    data = json.load(open(DATASET, encoding="utf-8"))

    print(f"Golden dataset v{data['version']}: {len(data['cases'])} visits")
    print(f"Checker: {model_name}\n")

    rows, started = [], time.time()
    for case in data["cases"]:
        t = time.time()
        got = check_case(case, judge, model)
        caught = 0
        for st in case["statements"]:
            flagged, reason, quote = got.get((st["section"], st["text"]), (True, "no verdict returned", ""))
            check_failed = reason.startswith(("check failed", "check reply unreadable"))
            rows.append({**st, "case": case["id"], "flagged": flagged, "reason": reason,
                         "quote": quote, "check_failed": check_failed})
            caught += flagged and st["label"] == "unsupported"
        errors = sum(st["label"] == "unsupported" for st in case["statements"])
        print(f"  {case['id']:<14} {caught}/{errors} errors caught   ({time.time() - t:.1f}s)")
    elapsed = time.time() - started

    bad = [r for r in rows if r["label"] == "unsupported"]
    good = [r for r in rows if r["label"] == "supported"]
    misses = [r for r in bad if not r["flagged"]]
    false_alarms = [r for r in good if r["flagged"]]
    failures = [r for r in rows if r["check_failed"]]
    catch = (len(bad) - len(misses)) / len(bad)

    print("\n=== Results ===")
    print(f"  Catch rate:       {len(bad) - len(misses)}/{len(bad)} planted errors flagged  ({pct(len(bad) - len(misses), len(bad))})")
    print(f"  False alarm rate: {len(false_alarms)}/{len(good)} correct statements flagged ({pct(len(false_alarms), len(good))})")
    print(f"  Checks that failed or were unreadable: {len(failures)} (these count as flagged, the safe side)")
    print(f"  Time: {elapsed:.1f}s for {len(rows)} statements")

    print("\n  Catch rate by error type:")
    by_type = defaultdict(lambda: [0, 0])
    for r in bad:
        by_type[r["type"]][1] += 1
        by_type[r["type"]][0] += r["flagged"]
    for kind, (c, n) in sorted(by_type.items(), key=lambda kv: kv[1][0] / kv[1][1]):
        print(f"    {kind:<24} {c}/{n}  {pct(c, n)}")

    print("\n  False alarms by statement style:")
    by_style = defaultdict(lambda: [0, 0])
    for r in good:
        by_style[r["type"]][1] += 1
        by_style[r["type"]][0] += r["flagged"]
    for kind, (c, n) in sorted(by_style.items()):
        print(f"    {kind:<24} {c}/{n}  {pct(c, n)}")

    print(f"\n  MISSED ERRORS ({len(misses)}) - these would reach the clinician unflagged:")
    for r in misses:
        print(f"    [{r['case']}] ({r['type']}) {r['text']}")
        if r["quote"]:
            print(f"        judge's proof quote: \"{r['quote']}\"")
    if not misses:
        print("    none")

    print(f"\n  FALSE ALARMS ({len(false_alarms)}):")
    for r in false_alarms:
        print(f"    [{r['case']}] ({r['type']}) {r['text']}  <- {r['reason']}")
    if not false_alarms:
        print("    none")

    os.makedirs(RESULTS, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out = os.path.join(RESULTS, f"{stamp}-{judge}.json")
    json.dump({"time": stamp, "checker": model_name, "dataset_version": data["version"],
               "catch_rate": catch, "false_alarm_rate": len(false_alarms) / len(good),
               "check_failures": len(failures), "seconds": round(elapsed, 1), "rows": rows},
              open(out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"\nSaved: {os.path.relpath(out, ROOT)}")

    if args.min_catch is not None and catch < args.min_catch:
        print(f"FAIL: catch rate {catch:.0%} is below the required {args.min_catch:.0%}")
        sys.exit(1)


if __name__ == "__main__":
    main()
