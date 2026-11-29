# Test fixtures

`bank_sample.csv` contains 25 invented records for automated tests. It uses the
original 17-column schema and semicolon delimiter, but it is **not UCI data** and
must never be used for the project's audit, split, or analysis.

The fixture deliberately includes literal `unknown` categories, the `pdays = -1`
sentinel, a negative balance, and both target labels.
