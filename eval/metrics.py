"""Shared metrics for the evals: confusion matrix, precision, recall, and 95% ranges.

Positive = "this statement is wrong" (unsupported / missing). So:
  TP  a real error that was flagged          FN  a real error that was MISSED (dangerous)
  FP  a correct statement wrongly flagged     TN  a correct statement left alone

  recall (catch rate)  = TP / (TP + FN)   of the real errors, how many were caught
  precision            = TP / (TP + FP)   of the flags raised, how many were real errors
  false alarm rate     = FP / (FP + TN)   of the correct statements, how many were flagged
  specificity          = TN / (TN + FP)   = 1 - false alarm rate
  F1                   = harmonic mean of precision and recall

The 95% range (Wilson score interval) shows how sure we can be with this few examples:
36/36 caught is "somewhere between about 90% and 100%", not a guaranteed 100%.
"""
import math


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def summarize(tp, fn, fp, tn):
    rate = lambda a, b: a / b if b else float("nan")
    recall, precision = rate(tp, tp + fn), rate(tp, tp + fp)
    return {
        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
        "recall": recall, "recall_95": wilson(tp, tp + fn),
        "precision": precision, "precision_95": wilson(tp, tp + fp),
        "false_alarm_rate": rate(fp, fp + tn), "false_alarm_95": wilson(fp, fp + tn),
        "specificity": rate(tn, tn + fp),
        "f1": (2 * precision * recall / (precision + recall)) if tp else 0.0,
    }


def print_report(m, positive="planted errors", negative="correct statements"):
    pct = lambda x: "n/a" if x != x else f"{100 * x:.0f}%"
    rng = lambda r: f"{100 * r[0]:.0f}-{100 * r[1]:.0f}%"
    print("  Confusion matrix:")
    print(f"                         flagged    not flagged")
    print(f"    {positive:<20} TP {m['tp']:>4}     FN {m['fn']:>4}   (FN = missed, dangerous)")
    print(f"    {negative:<20} FP {m['fp']:>4}     TN {m['tn']:>4}")
    print(f"  Recall (catch rate): {pct(m['recall'])}   95% range {rng(m['recall_95'])}")
    print(f"  Precision:           {pct(m['precision'])}   95% range {rng(m['precision_95'])}"
          "   (of the flags raised, how many were real errors)")
    print(f"  False alarm rate:    {pct(m['false_alarm_rate'])}   95% range {rng(m['false_alarm_95'])}"
          "   (of the correct statements, how many were flagged)")
    print(f"  Specificity:         {pct(m['specificity'])}")
    print(f"  F1:                  {m['f1']:.2f}")
