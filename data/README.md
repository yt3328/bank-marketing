# Data provenance and Phase 1 audit

## Source and preservation

The dataset is [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing).
The [official download](https://archive.ics.uci.edu/static/public/222/bank+marketing.zip)
was retrieved on **2026-11-29**, at 15:53:49 America/New_York (UTC-05:00).
The outer `bank+marketing.zip` contains `bank.zip` and `bank-additional.zip`.
Only `bank.csv` and `bank-names.txt` were extracted from the original `bank.zip`.
Neither `bank-full.csv` nor either bank-additional variant is used.

`raw/bank.csv` is the exact 461,474-byte archive member, with no rewriting,
filtering, deduplication, or line-ending conversion. Its SHA-256 is:

```text
dc8d576e9bda0f41ee891251bd84bab9a39ce576cba715aac08adc2374a01fde
```

`provenance.json` also records archive and dictionary checksums. The downloaded
archive was inspected in temporary storage; the extracted project files and
checksums are retained here. Preparation verifies the CSV against its recorded
provenance before generating outputs.

The accompanying `raw/bank-names.txt` identifies `bank.csv` as the random 10%
sample with 4,521 records and 16 inputs plus the target. It was read and checked
against the actual CSV header. The UCI webpage combines information about
several variants, so the original header and dictionary determine this schema.

The CSV uses UTF-8, semicolon delimiters, a header, and double-quote quoting:

```text
age;job;marital;education;default;balance;housing;loan;contact;day;month;duration;campaign;pdays;previous;poutcome;y
```

Numeric columns are parsed as integers; empty predictor cells are represented as
missing without imputation. Empty/whitespace targets and labels other than exact
`yes`/`no` are rejected. Only empty/whitespace cells count as missing; strings
such as `unknown` are kept as categories. `y` is encoded separately as yes=1 and
no=0. Source row IDs are zero-based data-record positions, excluding the header,
stored as the DataFrame index rather than a source/predictor column.

## Observed quality findings

The real-data audit observed **4,521 rows and 17 columns**, with **4,000 no
(88.4760%)** and **521 yes (11.5240%)**. These independently match the proposal's
counts. All seven numeric source columns parsed successfully; the other ten
columns, including the target, are strings.

| Check | Observed count |
| --- | ---: |
| Missing cells across all columns | 0 |
| `job == "unknown"` | 38 |
| `education == "unknown"` | 187 |
| `contact == "unknown"` | 1,324 |
| `poutcome == "unknown"` | 3,705 |
| `pdays == -1` | 3,705 |
| Exact duplicate rows across all 17 columns, beyond first occurrence | 0 |
| Additional rows repeating an existing combination of the eleven retained predictors | 24 |
| Distinct repeated combinations of the eleven retained predictors | 23 |
| Negative account balances | 366 |

All other categorical columns have zero literal `unknown` values. `pdays == -1`
means no previous contact; it is preserved and included in the raw numeric
summary. No sentinel/previous-count contradictions were found: sentinel rows
have `previous == 0`, and nonnegative `pdays` rows have nonzero `previous`.

All checked numeric-domain violation counts are zero, and no categories fall
outside the original dictionary's lists. This checks age > 0, day in 1..31,
duration >= 0, campaign >= 1, pdays >= -1, and previous >= 0. These checks do not
establish that every record describes a different client; the file contains no
client identifier.

Balances range from -3,313 to 71,188 euros (median 444; mean 1,422.66). Negative
balances are valid observations and are retained. Age ranges from 19 to 87,
campaign contacts from 1 to 50, and previous contacts from 0 to 25. The large
balance and contact-count ranges warrant training-set exploration later; no
data correction is justified by these ranges alone. Full numeric summaries are
in `outputs/data_audit.json` at the project root. This phase performs quality
checks only, with no feature/target relationship exploration.

## Predictors and split

The selection function returns exactly these source columns, in this order:

```text
age, job, marital, education, balance, default, housing, loan, pdays, previous, poutcome
```

`contact`, `day`, `month`, `duration`, and `campaign` are excluded. Target and row
identifiers remain separate from predictor columns. The full source frame stays
available for audit.

`split_indices.json` stores the stratified 80/20 split created with scikit-learn
`train_test_split`, `random_state=42`, and the source checksum above:

| Partition | Rows | no | yes |
| --- | ---: | ---: | ---: |
| Train | 3,616 | 3,199 | 417 |
| Test | 905 | 801 | 104 |

Validation checks unique IDs within each partition, no overlap, complete source
coverage, class counts, and exact reproduction from the source labels and seed.
Reusing a saved split with another checksum, seed, fraction, or partition fails.
The saved lists retain the split order for reproducibility.

There are no exact source duplicates, so record-level stratification is final
for this file. There are 24 additional rows that repeat an existing combination
of the eleven retained predictors, across 23 distinct repeated combinations.
These matches do not establish duplicate customers, and all records remain
retained. If a future source has exact duplicates, creation of a new split stops
until a grouping policy is documented and implemented; the program never silently
deduplicates.

## Citation

The original dictionary requests: S. Moro, R. Laureano, and P. Cortez (2011),
*Using Data Mining for Bank Direct Marketing: An Application of the CRISP-DM
Methodology*, Proceedings of ESM'2011, pp. 117-121.
[Paper](http://hdl.handle.net/1822/14838).

The UCI dataset citation is Moro, S., Rita, P., and Cortez, P. (2014),
*Bank Marketing*, UCI Machine Learning Repository,
[doi:10.24432/C5K306](https://doi.org/10.24432/C5K306), licensed CC BY 4.0.
