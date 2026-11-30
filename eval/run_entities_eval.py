"""Measure entity extraction (working memory) on the 8 complete notes.

    python eval/run_entities_eval.py

For each note it checks: every expected medication found (by generic name) with an acceptable
action (start / continue / stop / change / current), every allergy, every condition with the
right certainty, and counts medications extracted that should not be there. ALL DATA IS SYNTHETIC.
"""
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(ROOT, ".env"))
except ImportError:
    pass

from llm import _get_model  # noqa: E402
from memory import extract_entities  # noqa: E402


def main():
    model, reason = _get_model("entities")
    if model is None:
        sys.exit(f"Entity extraction needs a checking model: {reason}")
    notes = {c["transcript_id"]: c["complete_note"]
             for c in json.load(open(os.path.join(ROOT, "eval", "golden_completeness.json")))["cases"]}
    expected = json.load(open(os.path.join(ROOT, "eval", "golden_entities.json")))["expected"]
    print(f"Entity extraction: {len(expected)} notes, checker {reason}\n")
    tot = {"med": 0, "med_ok": 0, "action_ok": 0, "allergy": 0, "allergy_ok": 0,
           "cond": 0, "cond_ok": 0, "certainty_ok": 0, "extra_meds": 0}
    problems, started = [], time.time()
    for visit, exp in expected.items():
        ents = extract_entities(notes[visit], [], model=model) or {"medications": [], "allergies": [], "conditions": []}
        by_generic = {}
        for m in ents["medications"]:
            by_generic.setdefault(m["generic"], []).append(m["action"])
        for generic, ok_actions in exp["meds"].items():
            tot["med"] += 1
            if generic in by_generic:
                tot["med_ok"] += 1
                if any(a in ok_actions for a in by_generic[generic]):
                    tot["action_ok"] += 1
                else:
                    problems.append(f"[{visit}] {generic}: action {by_generic[generic]}, expected {ok_actions}")
            else:
                problems.append(f"[{visit}] MISSED medication {generic}")
        for g in by_generic:
            if g not in exp["meds"]:
                tot["extra_meds"] += 1
                problems.append(f"[{visit}] EXTRA medication {g} {by_generic[g]}")
        found_allergies = " ".join(a["substance"].lower() for a in ents["allergies"])
        for a in exp["allergies"]:
            tot["allergy"] += 1
            if a in found_allergies:
                tot["allergy_ok"] += 1
            else:
                problems.append(f"[{visit}] MISSED allergy {a}")
        for word, certainty in exp["conditions"]:
            tot["cond"] += 1
            hit = [c for c in ents["conditions"] if word in c["name"].lower()]
            if hit:
                tot["cond_ok"] += 1
                if any(c["certainty"] == certainty for c in hit):
                    tot["certainty_ok"] += 1
                else:
                    problems.append(f"[{visit}] {word}: certainty {[c['certainty'] for c in hit]}, expected {certainty}")
            else:
                problems.append(f"[{visit}] MISSED condition {word}")
        print(f"  {visit:<22} meds {sorted(by_generic)}")
    pct = lambda a, b: f"{a}/{b} ({100 * a / b:.0f}%)" if b else "n/a"
    print("\n=== Results ===")
    print(f"  Medications found:      {pct(tot['med_ok'], tot['med'])}")
    print(f"  Correct action:         {pct(tot['action_ok'], tot['med'])}")
    print(f"  Allergies found:        {pct(tot['allergy_ok'], tot['allergy'])}")
    print(f"  Conditions found:       {pct(tot['cond_ok'], tot['cond'])}")
    print(f"  Correct certainty:      {pct(tot['certainty_ok'], tot['cond'])}")
    print(f"  Extra medications:      {tot['extra_meds']}")
    print(f"  Time: {time.time() - started:.1f}s")
    print(f"\n  PROBLEMS ({len(problems)}):")
    for p in problems:
        print(f"    {p}")
    if not problems:
        print("    none")


if __name__ == "__main__":
    main()
