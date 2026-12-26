# Trial-record input schema

The supplied `trial_records.EXAMPLE.csv` is synthetic demonstration data.
No original production trial records are distributed.

| Column | Required | Meaning |
|---|---|---|
| change_id | Yes | Unique opaque identifier for a change. |
| arm | Yes | `control` or `gate`. |
| released_defect | Yes | `0` or `1`; whether a released defect was observed within the defined follow-up window. |
| risk_stratum | No | `high` or `low`; used for the displayed balance check. |
| reaches_non_en_us | No | `0` or `1`; retained descriptive field, not analyzed by this utility. |
| detection_hours | No | Hours from release to detection; blank or `NA` for changes without a released defect. |

The manuscript's ascertainment ended at the close of the sixty-day trial
window, so changes could have different follow-up durations. The utility
calculates unadjusted proportions; it does not implement survival analysis,
stratum adjustment, sequential monitoring, or secondary-endpoint intervals.

For the study's reported aggregate endpoint, the control and gate arms
have 813 changes each, with 26 and 8 released defects respectively.
Agreement of a synthetic file with these totals does not establish its
empirical provenance. Production records require their own authorized
extraction and access arrangements and are not included in this release.
