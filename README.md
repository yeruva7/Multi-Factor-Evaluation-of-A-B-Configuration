# Configuration Evaluation Reference Implementation

Version 1.0.0

Reference software accompanying the manuscript **Beyond Model Audits:
Multi-Factor Evaluation of A/B Configuration Integrity in AI Systems**, by
Joseph Sukanth Yeruva. 

## Contents

- `configgate/metrics.py`: coverage, quality and parity metrics, risk scores,
  deployment-gate predicates, and Coverage Equity Deficit calculations.
- `tests/test_paper_values.py`: selected reported arithmetic and synthetic
  metric-behavior checks.
- `reproduce_table_v.py`: a CSV utility for the randomized-trial 
- `LICENSE`: existing Apache License 2.0.

## Run

Python 3.10 or newer is recommended. No third-party packages are required.
From the extracted `reference_implementation` directory:

```sh
python3 -B tests/test_paper_values.py
python3 -B reproduce_table_v.py data/trial_records.EXAMPLE.csv
```

The example contains 1,626 synthetic rows arranged to illustrate the
reported aggregate endpoint. Its output is not independent evidence for
those results. The script uses the log-Wald interval for the ratio of two
binomial proportions, matching the analysis described in the manuscript.

## Scope

This is reference calculation software, not the production deployment
platform. It contains no production trial records, query corpus, human
annotations, proprietary grader, credentials, or configuration logs.
Tests cover selected arithmetic and metric behavior; they do not replicate
all experiments or independently validate the study. Grader agreement and
its confidence intervals cannot be recomputed from this package.

`evaluate_gate` accepts precomputed outcomes for correctness, guardrails,
and performance. Callers must supply all required measurements, compute
the six-run performance rule, and provide the appropriate segment set.
It is not a production enforcement service or missing-data policy.
The MDR-based threshold helper uses a planning margin, not an empirical
noise estimate. Restricted blocking is a retrospective policy alternative.

## License

The existing Apache-2.0 license is retained. See `LICENSE`.
