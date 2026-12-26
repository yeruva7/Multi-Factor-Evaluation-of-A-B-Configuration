#!/usr/bin/env python3
"""
Recompute the primary endpoint of Table 6 from per-change trial records.

This utility calculates the released-defect rates and their ratio from an
input CSV. The distributed CSV is synthetic demonstration data, not the
original trial records, and cannot independently verify the study.

The CSV contains NO user data and NO change content: only the arm, the
randomization stratum, a defect indicator, and a latency. See
data/trial_records.SCHEMA.md for the column contract and the extraction
query, and data/trial_records.EXAMPLE.csv for a synthetic file in the
right shape.

Usage
-----
    python3 reproduce_table_v.py data/trial_records.csv

Reported aggregate values in Table 6 (original records are not included):

    control  813 changes   26 defects   3.20 per 100
    gate     813 changes    8 defects   0.98 per 100
    RR 0.31  (95% CI 0.14 to 0.68)
"""

from __future__ import annotations

import csv
import math
import sys
from collections import defaultdict

REQUIRED = {"change_id", "arm", "released_defect"}
ARMS = ("control", "gate")


def load(path: str) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        sys.exit(f"{path}: no data rows")
    missing = REQUIRED - set(rows[0])
    if missing:
        sys.exit(f"{path}: missing required column(s): {', '.join(sorted(missing))}")

    seen: set[str] = set()
    for i, r in enumerate(rows, start=2):
        if r["arm"] not in ARMS:
            sys.exit(f"{path}:{i}: arm must be one of {ARMS}, got {r['arm']!r}")
        if r["released_defect"] not in ("0", "1"):
            sys.exit(f"{path}:{i}: released_defect must be 0 or 1, "
                     f"got {r['released_defect']!r}")
        if r["change_id"] in seen:
            sys.exit(f"{path}:{i}: duplicate change_id {r['change_id']!r}; "
                     "each change must appear exactly once")
        seen.add(r["change_id"])
    return rows


def wald_log_ci(d_gate: int, n_gate: int, d_ctrl: int, n_ctrl: int,
                z: float = 1.959963985) -> tuple[float, float, float]:
    """Ratio of two binomial proportions with a log-Wald interval (Table 6).

    The log scale is used because the ratio is bounded below by zero and
    its sampling distribution is badly skewed on the natural scale.
    """
    if not (0 <= d_gate <= n_gate and 0 <= d_ctrl <= n_ctrl) or min(n_gate, n_ctrl) <= 0:
        raise ValueError("counts must satisfy 0 <= defects <= changes, with positive totals")
    if min(d_gate, d_ctrl) == 0:
        sys.exit("a zero defect count makes the log-scale interval undefined; "
                 "use an appropriate alternative interval method")
    rr = (d_gate / n_gate) / (d_ctrl / n_ctrl)
    se = math.sqrt(1 / d_gate - 1 / n_gate + 1 / d_ctrl - 1 / n_ctrl)
    return rr, rr * math.exp(-z * se), rr * math.exp(z * se)


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    if "EXAMPLE" in argv[1].upper():
        print("SYNTHETIC DEMONSTRATION DATA: output is not independent study evidence.")
    rows = load(argv[1])

    n: dict[str, int] = defaultdict(int)
    d: dict[str, int] = defaultdict(int)
    for r in rows:
        n[r["arm"]] += 1
        d[r["arm"]] += int(r["released_defect"])

    print(f"\nPrimary endpoint: released defects per 100 changes "
          f"({len(rows)} records)\n")
    for arm in ARMS:
        if not n[arm]:
            sys.exit(f"no records for arm {arm!r}")
        rate = d[arm] / n[arm] * 100
        print(f"  {arm:<8} {n[arm]:>5} changes  {d[arm]:>3} defects  "
              f"{rate:>5.2f} per 100")

    if abs(n["control"] - n["gate"]) > 0.05 * max(n.values()):
        print("\n  WARNING: arms differ in size by more than 5%; the trial "
              "randomized 813 per arm.")

    rr, lo, hi = wald_log_ci(d["gate"], n["gate"], d["control"], n["control"])
    print(f"\n  RR {rr:.2f}  (95% CI {lo:.2f} to {hi:.2f})")
    if hi < 1.0:
        print("  Interval excludes 1.0: the reduction is statistically significant.")
    else:
        print("  Interval includes 1.0: not statistically significant.")

    # Secondary endpoint, if the optional column is present
    if "detection_hours" in rows[0]:
        print("\nSecondary endpoint: mean detection time (hours)\n")
        for arm in ARMS:
            vals = [float(r["detection_hours"]) for r in rows
                    if r["arm"] == arm and r["detection_hours"] not in ("", "NA")]
            if vals:
                print(f"  {arm:<8} n={len(vals):<4} mean {sum(vals)/len(vals):.1f}")

    # Stratum balance check, if present
    if "risk_stratum" in rows[0]:
        print("\nRandomization balance by stratum (should be near 50/50)\n")
        cells: dict[tuple[str, str], int] = defaultdict(int)
        for r in rows:
            cells[(r["risk_stratum"], r["arm"])] += 1
        for s in sorted({k[0] for k in cells}):
            c, g = cells[(s, "control")], cells[(s, "gate")]
            tot = c + g
            share = f"{g / tot * 100:.0f}%" if tot else "n/a"
            print(f"  stratum {s:<12} control {c:>4}  gate {g:>4}  "
                  f"({share} gated)")

    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
