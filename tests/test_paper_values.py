"""
Tests that reproduce the selected reported values and metric behavior.

These checks cover selected manuscript arithmetic and synthetic unit
examples. They do not independently validate the empirical observations. Run with:

    python3 -m pytest -q          (or)      python3 tests/test_paper_values.py
"""

import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from configgate.metrics import (  # noqa: E402
    PAPER_COVERAGE, PAPER_TAU_S_SWEEP, GateConfig, ced, ced_bootstrap_ci,
    configuration_outcome_grade, evaluate_gate, flag_value_coverage,
    mdr_matched_tau_r, pairwise_coverage, risk_score, rpr, spr,
    spr_calibrated, takes_full_path,
)

APPROX = 5e-4   # paper reports 3 decimals


def _close(a, b, tol=APPROX):
    assert abs(a - b) <= tol, f"expected {b}, got {a} (tol {tol})"


# ------------------------------------------------- Section 4.9: CED

def test_locale_count_matches_paper():
    """Section 4.9: 27 locales with sustained live traffic."""
    assert len(PAPER_COVERAGE) == 27


def test_ced_frontier_is_0071():
    """Section 4.9: CED was 0.071 against the frontier locale."""
    _close(ced(PAPER_COVERAGE, "frontier"), 0.071)


def test_ced_median_is_0011():
    """Section 4.9: 0.011 when the median locale is the reference."""
    _close(ced(PAPER_COVERAGE, "median"), 0.011)


def test_frontier_is_es_MX_and_gap_is_126x():
    """Section 4.9: coverage 87.1% to 69.0%, a 1.26x gap."""
    hi = max(PAPER_COVERAGE, key=PAPER_COVERAGE.get)
    assert hi == "es_MX"
    _close(max(PAPER_COVERAGE.values()), 0.871)
    _close(min(PAPER_COVERAGE.values()), 0.690)
    _close(max(PAPER_COVERAGE.values()) / min(PAPER_COVERAGE.values()), 1.26, 5e-3)


def test_three_lowest_locales_are_30pct_of_shortfall():
    """Section 4.9: the three lowest-covered locales are 30% of it."""
    ref = max(PAPER_COVERAGE.values())
    short = sorted(ref - v for v in PAPER_COVERAGE.values())
    _close(sum(short[-3:]) / sum(short), 0.30, 5e-3)
    lowest = sorted(PAPER_COVERAGE, key=PAPER_COVERAGE.get)[:3]
    assert set(lowest) == {"zh_CN", "ar_SA", "th_TH"}


def test_ced_bootstrap_cis_match_table_vii():
    """Table 9: (0.047, 0.088) frontier and (-0.008, 0.026) median."""
    lo, hi = ced_bootstrap_ci(PAPER_COVERAGE, "frontier", seed=20261112)
    _close(lo, 0.047, 1e-3)
    _close(hi, 0.088, 1e-3)
    lo, hi = ced_bootstrap_ci(PAPER_COVERAGE, "median", seed=20261112)
    _close(lo, -0.008, 1e-3)
    _close(hi, 0.026, 1e-3)


def test_ced_is_zero_when_coverage_is_equal():
    """CED is 0 when every locale is tested equally (Section 4.9)."""
    _close(ced({"a": 0.8, "b": 0.8, "c": 0.8}), 0.0)


# -------------------------------------- Appendix A: tau_s sweep / Fig. 3

def test_tau_s_sweep_percentages():
    """Appendix A: 19/31/52/89 flags are 2.2/3.7/6.1/10.5% of 847."""
    expected = {0.80: 2.2, 0.85: 3.7, 0.90: 6.1, 0.95: 10.5}
    for tau, flags in PAPER_TAU_S_SWEEP.items():
        _close(round(flags / 847 * 100, 1), expected[tau], 1e-9)


def test_deployed_tau_s_matches_reported_spr_flags():
    """Section 4.3 reports 31 SPR flags at the deployed tau_s = 0.85."""
    assert PAPER_TAU_S_SWEEP[0.85] == 31


def test_alarm_volume_grows_superlinearly():
    """Section 4.3: the sweep measures alarm volume, not confirmed-defect yield."""
    taus = sorted(PAPER_TAU_S_SWEEP)
    deltas = [PAPER_TAU_S_SWEEP[b] - PAPER_TAU_S_SWEEP[a]
              for a, b in zip(taus, taus[1:])]
    assert deltas == sorted(deltas), "increments should be non-decreasing"
    _close(PAPER_TAU_S_SWEEP[0.95] / PAPER_TAU_S_SWEEP[0.85], 2.87, 5e-3)


# ------------------------------------------ Definition 1: coverage metrics

def test_flag_value_coverage_basic():
    D = [("f1", True), ("f1", False), ("f2", 10), ("f2", 20)]
    _close(flag_value_coverage([("f1", True), ("f2", 10)], D), 0.5)
    _close(flag_value_coverage(D, D), 1.0)


def test_coverage_ignores_values_outside_D():
    """Exercising a value no live experiment uses must not inflate C_fv."""
    D = [("f1", True), ("f1", False)]
    _close(flag_value_coverage([("f1", True), ("f1", "unused")], D), 0.5)


def test_pairwise_coverage_uses_mined_pairs_only():
    in_exp = [("f1", True), ("f1", False), ("f2", 1), ("f3", 9)]
    # I = {(f1,f2)} -> denominator is 2 x 1 = 2 combinations, not f3's
    _close(pairwise_coverage([("f1", True, 1)][:0], [("f1", "f2")], in_exp), 0.0)
    _close(pairwise_coverage([("f1", "f2", True, 1)], [("f1", "f2")], in_exp), 0.5)


# ------------------------------------------- Eq. (2): quality metric q

def test_q_is_bounded_and_has_true_zero():
    _close(configuration_outcome_grade([[0, 0], [0, 0]]), 0.0)
    _close(configuration_outcome_grade([[3, 3], [3, 3]]), 1.0)
    _close(configuration_outcome_grade([[3, 0]]), 0.5)


# --------------------------------------- Eqs. (3)-(5): parity ratios

def test_spr_and_threshold():
    """Section 3.5.2: an experiment fails if SPR < 0.85."""
    _close(spr({"a": 0.85, "b": 1.0}), 0.85)
    assert spr({"a": 0.80, "b": 1.0}) < 0.85     # fails
    assert spr({"a": 0.90, "b": 1.0}) >= 0.85    # passes


def test_scale_bias_cancels_in_rpr_but_not_spr():
    """Section 3.5.2: b_s cancels in RPR, not in SPR."""
    # Same true quality, different graders -> SPR sees a gap that is not real
    assert spr({"en": 1.0 * 1.00, "th": 1.0 * 0.85}) < 1.0
    # RPR holds the grader fixed, so the bias divides out exactly
    b = 0.85
    _close(rpr(0.90 * b, 1.00 * b), 0.90)


def test_spr_calibrated_removes_bias_gap():
    """Eq. (4): with b_s known, equal true quality gives SPR-dagger = 1."""
    q = {"en": 1.00, "th": 0.85}
    _close(spr_calibrated(q, {"en": 1.00, "th": 0.85}), 1.0)


def test_spr_calibrated_requires_every_estimate():
    """The paper could not calibrate 20 of 31 SPR flags for this reason."""
    try:
        spr_calibrated({"en": 1.0, "th": 0.9}, {"en": 1.0})
    except ValueError as e:
        assert "th" in str(e)
    else:
        raise AssertionError("expected ValueError for a missing b_s estimate")


def test_constant_tau_r_is_smaller_than_illustrative_planning_margin():
    """Section 3.5.2, a threshold-resolution illustration.

    For an illustrative MDR of 5.1 grade points; a 5% relative margin is 3.5-4.5 points.
    So an MDR-matched threshold is strictly more permissive than 0.95 --
    this comparison is a planning illustration, not a measured noise estimate.
    """
    for control_points in (70.0, 90.0):      # 5% = 3.5 and 4.5 points
        matched = mdr_matched_tau_r(5.1, control_points)
        assert matched < 0.95, (
            f"MDR-matched tau_r {matched:.3f} should be below the deployed 0.95"
        )


# --------------------------------------- Definition 2: the gate predicates

def test_gate_deploys_when_everything_passes():
    out = evaluate_gate(tests_pass=True, guardrails_pass=True,
                        perf_within_budget=True,
                        rpr_by_segment={"en_US": 1.01}, spr_value=0.95)
    assert (out.v_pass, out.v_auto, out.decision) == (True, True, "deploy")


def test_spr_only_failure_routes_to_review_not_block():
    """Definition 2: SPR never blocks; it routes to human review."""
    out = evaluate_gate(tests_pass=True, guardrails_pass=True,
                        perf_within_budget=True,
                        rpr_by_segment={"en_US": 1.0}, spr_value=0.80)
    assert out.v_pass is True and out.v_auto is False
    assert out.decision == "review"
    assert "SPR" in out.failures


def test_failing_test_blocks():
    out = evaluate_gate(tests_pass=False, guardrails_pass=True,
                        perf_within_budget=True,
                        rpr_by_segment={"en_US": 1.0}, spr_value=0.95)
    assert out.decision == "block" and "Correct(phi)" in out.failures


def test_gate_is_conjunctive():
    """Section 3.5.3: strong performance must not offset a parity violation."""
    out = evaluate_gate(tests_pass=True, guardrails_pass=True,
                        perf_within_budget=True,
                        rpr_by_segment={"th_TH": 0.90}, spr_value=0.99)
    assert out.decision == "block", "a low RPR must not be offset by a high SPR"


def test_restricted_rule_blocks_only_inside_s_val():
    """Section 3.5.2: the restricted rule routes unvalidated locales.

    Same RPR failure, two configurations: the deployed rule blocks, the
    restricted rule routes to review because th_TH is not validated.
    """
    kwargs = dict(tests_pass=True, guardrails_pass=True,
                  perf_within_budget=True,
                  rpr_by_segment={"th_TH": 0.90}, spr_value=0.99)
    assert evaluate_gate(**kwargs, config=GateConfig()).decision == "block"
    restricted = GateConfig.restricted(validated={"en_US"})
    out = evaluate_gate(**kwargs, config=restricted)
    assert (out.v_pass, out.v_auto, out.decision) == (True, False, "review")
    assert "RPR-review[th_TH]" in out.failures


def test_restricted_rule_still_blocks_inside_s_val():
    """The restricted rule must not weaken blocking where it is valid."""
    out = evaluate_gate(tests_pass=True, guardrails_pass=True,
                        perf_within_budget=True,
                        rpr_by_segment={"en_US": 0.90}, spr_value=0.99,
                        config=GateConfig.restricted(validated={"en_US"}))
    assert out.decision == "block"


def test_restricted_rule_deploys_at_threshold():
    out = evaluate_gate(tests_pass=True, guardrails_pass=True,
                        perf_within_budget=True,
                        rpr_by_segment={"en_US": 0.95, "th_TH": 0.95},
                        spr_value=0.85,
                        config=GateConfig.restricted(validated={"en_US"}))
    assert (out.v_pass, out.v_auto, out.decision) == (True, True, "deploy")


def test_hard_failure_takes_precedence_over_rpr_review():
    out = evaluate_gate(tests_pass=True, guardrails_pass=True,
                        perf_within_budget=True,
                        rpr_by_segment={"en_US": 0.90, "th_TH": 0.90},
                        spr_value=0.99,
                        config=GateConfig.restricted(validated={"en_US"}))
    assert (out.v_pass, out.v_auto, out.decision) == (False, False, "block")
    assert "RPR[en_US]" in out.failures


def test_restricted_rule_handles_segment_specific_thresholds():
    cfg = GateConfig.restricted(validated={"en_US"},
                                tau_r={"en_US": 0.95, "th_TH": 0.90})
    out = evaluate_gate(tests_pass=True, guardrails_pass=True,
                        perf_within_budget=True,
                        rpr_by_segment={"en_US": 0.96, "th_TH": 0.89},
                        spr_value=0.99, config=cfg)
    assert out.decision == "review" and not out.v_auto


# ---------------------------------------------- Section 3.4.1: risk score

def test_risk_score_deployed_weights():
    _close(risk_score(3, 3, 0), 2.4)
    _close(risk_score(1, 1, 0), 0.8)
    _close(risk_score(3, 3, 3), 3.0)   # maximum


def test_interaction_term_only_matters_at_the_margin():
    """Section 3.4.1: 0.2*R_x <= 0.6 changes routing only when R_b+R_s = 4."""
    # R_b + R_s = 4 -> base 1.6, below the 2.0 cutoff; R_x >= 2 lifts it over
    assert not takes_full_path(risk_score(2, 2, 0))
    assert not takes_full_path(risk_score(2, 2, 1))
    assert takes_full_path(risk_score(2, 2, 2))
    # Already above the cutoff: R_x cannot change the decision
    assert takes_full_path(risk_score(3, 3, 0))


def test_gamma_zero_specification():
    """Appendix A: gamma = 0 with alpha = beta = 0.5 removes R_x endogeneity."""
    _close(risk_score(2, 2, 3, alpha=0.5, beta=0.5, gamma=0.0), 2.0)


def test_risk_score_rejects_out_of_range_axes():
    for bad in ((0, 2, 0), (4, 2, 0), (2, 2, 4)):
        try:
            risk_score(*bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {bad}")


def test_restricted_rule_retains_explicit_nonlocale_block():
    cfg = GateConfig.restricted(validated={"en_US"}, nonlocale_segments={"device_phone"})
    out = evaluate_gate(tests_pass=True, guardrails_pass=True, perf_within_budget=True,
                        rpr_by_segment={"device_phone": 0.90, "th_TH": 0.90},
                        spr_value=0.99, config=cfg)
    assert out.decision == "block" and "RPR[device_phone]" in out.failures


def test_denominator_matched_subset():
    from configgate.metrics import PAPER_MATCHED_LOCALES
    assert len(set(PAPER_MATCHED_LOCALES)) == 15
    assert "zh_CN" in PAPER_MATCHED_LOCALES
    _close(ced({k: PAPER_COVERAGE[k] for k in PAPER_MATCHED_LOCALES}), 0.057)


def test_trial_interval_uses_binomial_sampling_variance():
    import math
    from reproduce_table_v import wald_log_ci
    # Non-rare outcomes distinguish the binomial formula from Poisson.
    rr, lo, hi = wald_log_ci(40, 100, 80, 100)
    _close(rr, 0.5, 1e-12)
    expected_se = math.sqrt(0.6 / 40 + 0.2 / 80)
    _close(math.log(hi / rr) / 1.959963985, expected_se, 1e-12)
    _close(math.log(rr / lo) / 1.959963985, expected_se, 1e-12)


# --------------------------------------------------------------- runner

if __name__ == "__main__":
    fns = {k: v for k, v in sorted(globals().items()) if k.startswith("test_")}
    failed = []
    for name, fn in fns.items():
        try:
            fn()
            print(f"  PASS  {name}")
        except Exception as e:                      # noqa: BLE001
            failed.append((name, e))
            print(f"  FAIL  {name}: {e}")
    print(f"\n{len(fns) - len(failed)}/{len(fns)} passed")
    if failed:
        sys.exit(1)
    print("Selected metric and arithmetic checks passed; empirical provenance is not verified.")
