"""
Reference implementation of the metrics defined in
"Beyond Model Audits: Multi-Factor Evaluation of A/B Configuration
Integrity in AI Systems".

Each function names the paper equation or section it implements. No
dependencies outside the standard library, so this runs anywhere.

Definitions implemented
-----------------------
  flag_value_coverage      Definition 1, Eq. (1)   C_fv
  pairwise_coverage        Definition 1 (second part)  C_pair
  configuration_outcome_grade   Eq. (2)            q(s, phi)
  spr                      Eq. (3)                 SPR
  spr_calibrated           Eq. (4)                 SPR-dagger
  rpr                      Eq. (5)                 RPR
  v_pass / v_auto          Definition 2, Eq. (6)   gate predicates
  risk_score               Section 3.4.1             R(f_i)
  ced                      Eq. (7)                 Coverage Equity Deficit
  ced_bootstrap_ci         Appendix A              percentile CI for CED
"""

from __future__ import annotations

import random
import statistics
from dataclasses import dataclass, field
from typing import Callable, Hashable, Iterable, Mapping, Sequence

Flag = Hashable
Value = Hashable
Segment = Hashable


# ---------------------------------------------------------------- coverage

def flag_value_coverage(
    exercised: Iterable[tuple[Flag, Value]],
    in_experiment: Iterable[tuple[Flag, Value]],
) -> float:
    """C_fv = |X(T) intersect D| / |D|   -- Definition 1, Eq. (1).

    `exercised`     pairs (f_i, v) that some test in T exercises -> X(T)
    `in_experiment` pairs (f_i, v) with v in V_i^exp             -> D

    Only pairs that appear in D count toward the numerator: exercising a
    value no live experiment uses does not improve coverage of D.
    """
    D = set(in_experiment)
    if not D:
        raise ValueError("D is empty: no flag values are in active experiments")
    X = set(exercised) & D
    return len(X) / len(D)


def pairwise_coverage(
    exercised_pairs: Iterable[tuple[Flag, Flag, Value, Value]],
    mined_pairs: Iterable[tuple[Flag, Flag]],
    in_experiment: Iterable[tuple[Flag, Value]],
) -> float:
    """C_pair -- Definition 1, second part.

    Fraction of flag-value pairs (f_i, f_j, v_i, v_j) with (f_i, f_j) in I
    that some test exercises jointly. The denominator is built from the
    mined interacting pairs I crossed with each flag's in-experiment
    values, which is what makes C_pair tractable: the paper mines 1,436
    pairs out of 57,630 possible (Section 3.4.2).
    """
    values: dict[Flag, set[Value]] = {}
    for f, v in in_experiment:
        values.setdefault(f, set()).add(v)

    denom: set[tuple[Flag, Flag, Value, Value]] = set()
    for fi, fj in mined_pairs:
        for vi in values.get(fi, ()):
            for vj in values.get(fj, ()):
                denom.add((fi, fj, vi, vj))

    if not denom:
        raise ValueError("no mined pair has in-experiment values on both flags")
    return len(set(exercised_pairs) & denom) / len(denom)


# ------------------------------------------------------- quality and parity

def configuration_outcome_grade(
    graded_queries: Sequence[Sequence[int]],
    k: int | None = None,
    max_grade: int = 3,
) -> float:
    """q(s, phi) in [0, 1] -- Eq. (2).

    `graded_queries` is one list of top-k integer grades per query in Q_s.
    Normalizes by max_grade and averages over |Q_s| * k. Ratios require
    positive denominators; their interpretation depends on calibration.
    """
    if not graded_queries:
        raise ValueError("Q_s is empty")
    if k is None:
        k = len(graded_queries[0])
    if k <= 0:
        raise ValueError("k must be positive")
    for row in graded_queries:
        if len(row) != k:
            raise ValueError(f"expected {k} grades per query, got {len(row)}")
        for g in row:
            if not 0 <= g <= max_grade:
                raise ValueError(f"grade {g} outside 0..{max_grade}")
    total = sum(g / max_grade for row in graded_queries for g in row)
    return total / (len(graded_queries) * k)


def spr(q_by_segment: Mapping[Segment, float]) -> float:
    """SPR = min_s q / max_s q -- Eq. (3). Fails the screen below tau_s.

    Compares ACROSS segments, so it inherits both their query difficulty
    and their grader scale bias b_s; the paper therefore routes a failing
    SPR to review rather than blocking (Section 3.5.2).
    """
    vals = list(q_by_segment.values())
    if not vals:
        raise ValueError("no segments")
    hi = max(vals)
    if hi <= 0:
        raise ValueError("max q must be positive to form a ratio")
    return min(vals) / hi


def spr_calibrated(
    q_by_segment: Mapping[Segment, float],
    bias_by_segment: Mapping[Segment, float],
) -> float:
    """SPR-dagger -- Eq. (4): SPR on bias-corrected q/b_s.

    Requires a b_s estimate for every segment passed in. The paper could
    only estimate b_s in four of 27 locales, which is why the DEPLOYED gate
    used the uncalibrated Eq. (3) (Section 3.5.2).
    """
    missing = set(q_by_segment) - set(bias_by_segment)
    if missing:
        raise ValueError(f"no scale-bias estimate for segments: {sorted(map(str, missing))}")
    adjusted = {}
    for s, q in q_by_segment.items():
        b = bias_by_segment[s]
        if b <= 0:
            raise ValueError(f"bias for {s} must be positive")
        adjusted[s] = q / b
    return spr(adjusted)


def rpr(q_treatment: float, q_control: float) -> float:
    """RPR = q(s, treatment) / q(s, control) -- Eq. (5).

    Within-segment, so the evaluation set and grader stay fixed and a stable multiplicative
    scale bias b_s cancels in the absence of additive noise. Validity instead depends on the grading noise
    eps_s being small against the margin -- see `mdr_matched_tau_r`.
    """
    if q_control <= 0:
        raise ValueError("control q must be positive to form a ratio")
    return q_treatment / q_control


def mdr_matched_tau_r(mdr_points: float, control_grade_points: float) -> float:
    """tau_r set from a segment's own minimum detectable regression.

    Converts an absolute planning margin to a relative threshold.
    The manuscript MDR is an approximate planning quantity, not an
    empirical estimate of noise for paired ordinal scores. Use consistent
    units for mdr_points and control_grade_points.
    """
    if control_grade_points <= 0:
        raise ValueError("control grade points must be positive")
    if mdr_points < 0:
        raise ValueError("MDR cannot be negative")
    return max(0.0, 1.0 - mdr_points / control_grade_points)


# ------------------------------------------------------------- the gate

@dataclass(frozen=True)
class GateOutcome:
    """Result of evaluating Definition 2."""
    v_pass: bool
    v_auto: bool
    decision: str                      # "deploy" | "review" | "block"
    failures: tuple[str, ...] = ()     # which conjuncts failed


@dataclass
class GateConfig:
    """Parameters of Definition 2, Eq. (6).

    tau_s         SPR threshold (deployed: 0.85)
    tau_r         RPR threshold, per segment or a constant (deployed: 0.95)
    blocking_set  S_block; segments where RPR BLOCKS rather than routes.

    The deployed study used blocking_set = all segments with a constant
    tau_r, which the paper argues against. `restricted()` builds the
    retrospectively assessed alternative configuration.
    """
    tau_s: float = 0.85
    tau_r: float | Mapping[Segment, float] = 0.95
    blocking_set: frozenset[Segment] | None = None   # None = every segment

    @classmethod
    def restricted(
        cls,
        validated: Iterable[Segment],
        tau_s: float = 0.85,
        tau_r: float | Mapping[Segment, float] = 0.95,
        nonlocale_segments: Iterable[Segment] = (),
    ) -> "GateConfig":
        """Restrict locale blocking; retain explicitly supplied non-locale blocks.

        Non-locale membership is a policy choice, not grader validation.
        """
        return cls(tau_s=tau_s, tau_r=tau_r,
                   blocking_set=frozenset(validated) | frozenset(nonlocale_segments))

    def tau_r_for(self, segment: Segment) -> float:
        if isinstance(self.tau_r, Mapping):
            if segment not in self.tau_r:
                raise ValueError(f"no tau_r for segment {segment!r}")
            return self.tau_r[segment]
        return float(self.tau_r)

    def blocks_in(self, segment: Segment) -> bool:
        return self.blocking_set is None or segment in self.blocking_set


def evaluate_gate(
    *,
    tests_pass: bool,
    guardrails_pass: bool,
    perf_within_budget: bool,
    rpr_by_segment: Mapping[Segment, float],
    spr_value: float,
    config: GateConfig | None = None,
) -> GateOutcome:
    """Definition 2: compute V_pass and V_auto, then route.

    V_pass is true exactly when no hard-block condition fails; a change is
    blocked when V_pass is false. (The paper renames this from V_block so
    the predicate matches the condition it asserts.)

    Routing: block on any hard failure; otherwise review an SPR failure
    or an RPR failure outside the blocking set; deploy only if neither
    a hard failure nor a review condition is present.
    """
    cfg = config or GateConfig()
    failures: list[str] = []

    if not tests_pass:
        failures.append("Correct(phi)")
    if not guardrails_pass:
        failures.append("guardrails")
    if not perf_within_budget:
        failures.append("performance")

    review_failures: list[str] = []
    for seg, value in rpr_by_segment.items():
        if value < cfg.tau_r_for(seg):
            if cfg.blocks_in(seg):
                failures.append(f"RPR[{seg}]")
            else:
                review_failures.append(f"RPR-review[{seg}]")

    v_pass = not failures
    spr_ok = spr_value >= cfg.tau_s
    v_auto = v_pass and spr_ok and not review_failures

    if v_auto:
        decision = "deploy"
    elif not v_pass:
        decision = "block"
    else:
        decision = "review"          # SPR or nonblocking RPR failure

    failures.extend(review_failures)
    if v_pass and not spr_ok:
        failures.append("SPR")

    return GateOutcome(v_pass, v_auto, decision, tuple(failures))


# --------------------------------------------------------------- risk score

def risk_score(
    behavioral_impact: int,
    segment_scope: int,
    confirmed_interactions: int,
    alpha: float = 0.4,
    beta: float = 0.4,
    gamma: float = 0.2,
) -> float:
    """R(f_i) = a*R_b + b*R_s + g*R_x -- Section 3.4.1.

    Deployed weights are 0.4/0.4/0.2 by judgment; the in-sample fit gives
    0.45/0.35/0.20 and the paper reports neither as validated out of
    sample. Setting gamma=0 removes the endogeneity of R_x (a pair enters
    I+ only after testing that R helps allocate) and still misses none of
    the 38 defects.
    """
    for name, v in (("behavioral_impact", behavioral_impact),
                    ("segment_scope", segment_scope)):
        if v not in (1, 2, 3):
            raise ValueError(f"{name} must be 1, 2 or 3; got {v}")
    if not 0 <= confirmed_interactions <= 3:
        raise ValueError("confirmed_interactions (R_x) is capped at 0..3")
    return alpha * behavioral_impact + beta * segment_scope + gamma * confirmed_interactions


def takes_full_path(score: float, cutoff: float = 2.0) -> bool:
    """Flags at or above the cutoff get module and end-to-end testing."""
    return score >= cutoff


# ------------------------------------------------------------------- CED

def ced(coverage_by_locale: Mapping[Segment, float], reference: str = "frontier") -> float:
    """Coverage Equity Deficit -- Eq. (7).

    CED = 1 - mean(C_fv) / C_ref, the average shortfall below the
    reference locale. 0 when every locale is tested equally.

    reference="frontier"  the best-covered locale (the paper's choice:
                          the question is whether a locale is tested as
                          well as this organization has SHOWN it can
                          test one, not whether it is typical)
    reference="median"    the median locale (reported for comparison;
                          necessarily small even if all locales are
                          poorly covered, since the median moves with
                          the distribution)
    """
    vals = list(coverage_by_locale.values())
    if not vals:
        raise ValueError("no locales")
    if reference == "frontier":
        ref = max(vals)
    elif reference == "median":
        ref = statistics.median(vals)
    else:
        raise ValueError("reference must be 'frontier' or 'median'")
    if ref <= 0:
        raise ValueError("reference coverage must be positive")
    return 1.0 - (sum(vals) / len(vals)) / ref


def ced_bootstrap_ci(
    coverage_by_locale: Mapping[Segment, float],
    reference: str = "frontier",
    resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int | None = 20261112,
) -> tuple[float, float]:
    """Percentile bootstrap CI for CED, resampling LOCALES -- Appendix A.

    With |L| = 27 a point estimate invites over-reading, so the paper
    reports an interval. Note the reference is recomputed within each
    resample, which is what propagates uncertainty in the frontier
    itself; holding it fixed would understate the interval.
    """
    vals = list(coverage_by_locale.values())
    if len(vals) < 2:
        raise ValueError("need at least 2 locales to bootstrap")
    pick: Callable[[Sequence[float]], float] = (
        max if reference == "frontier" else statistics.median
    )
    if reference not in ("frontier", "median"):
        raise ValueError("reference must be 'frontier' or 'median'")

    rng = random.Random(seed)
    stats: list[float] = []
    n = len(vals)
    for _ in range(resamples):
        sample = [vals[rng.randrange(n)] for _ in range(n)]
        ref = pick(sample)
        if ref > 0:
            stats.append(1.0 - (sum(sample) / n) / ref)
    if not stats:
        raise RuntimeError("no valid bootstrap resamples")
    stats.sort()
    lo_i = int((1 - confidence) / 2 * len(stats))
    hi_i = int((1 + confidence) / 2 * len(stats)) - 1
    return stats[lo_i], stats[max(hi_i, lo_i)]


# ------------------------------------------------- reported manuscript values

#: Per-locale C_fv(s) printed in Section 4.9. Reported in the manuscript, so
#: every CED figure and Fig. 4 are recomputable from the artifact alone.
PAPER_COVERAGE: dict[str, float] = {
    "es_MX": 0.871, "pt_BR": 0.860, "fi_FI": 0.860, "en_US": 0.856,
    "it_IT": 0.852, "en_GB": 0.843, "ko_KR": 0.842, "ro_RO": 0.836,
    "ja_JP": 0.832, "id_ID": 0.827, "he_IL": 0.826, "el_GR": 0.822,
    "hi_IN": 0.820, "hu_HU": 0.818, "nl_NL": 0.818, "da_DK": 0.816,
    "tr_TR": 0.804, "de_DE": 0.798, "cs_CZ": 0.791, "bg_BG": 0.790,
    "sv_SE": 0.790, "fr_FR": 0.789, "pl_PL": 0.786, "es_ES": 0.778,
    "th_TH": 0.719, "ar_SA": 0.704, "zh_CN": 0.690,
}

#: tau_s sweep from Appendix A: threshold -> SPR flags over 847 experiments.
PAPER_TAU_S_SWEEP: dict[float, int] = {0.80: 19, 0.85: 31, 0.90: 52, 0.95: 89}

# Explicit denominator-matched subset from the retained locale analysis.
PAPER_MATCHED_LOCALES = ("en_US", "de_DE", "fr_FR", "es_ES", "it_IT",
    "nl_NL", "ko_KR", "sv_SE", "fi_FI", "hu_HU", "ro_RO", "el_GR",
    "bg_BG", "he_IL", "zh_CN")
