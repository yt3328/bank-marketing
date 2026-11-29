# Training-set exploratory notes

These observations use only the 3,616 records in the saved training partition.
The held-out test partition contributes no exploratory relationships or fitted
preprocessing values. The patterns below describe associations, not causal
effects or validated predictive performance.

1. **Subscribers are the minority.** There are 417 subscribers (11.53%) and
   3,199 non-subscribers (88.47%). Any later evaluation must account for this
   imbalance. Source: [target counts](../outputs/tables/eda_target_counts.csv).

2. **Recorded previous campaign success has a high subscription rate.** The
   success group has 65 subscribers among 99 records (65.66%), compared with
   268 among 2,947 records labeled `unknown` (9.09%). The success group is much
   smaller, and prior success does not establish that contacting those records
   causes a subscription. `unknown` remains an observed category. Source:
   [previous-outcome rates](../outputs/tables/eda_subscription_by_poutcome.csv).

3. **Job groups differ, with uneven sample sizes.** Students have 17 subscribers
   among 65 records (26.15%), retired clients 39 among 169 (23.08%), and
   blue-collar clients 55 among 773 (7.12%). The `unknown` job category has only
   28 records and six subscribers (21.43%), so its estimate is particularly
   sensitive to a few observations. These unadjusted rates do not control for
   other characteristics. Source: [job rates](../outputs/tables/eda_subscription_by_job.csv).

4. **Age distributions overlap substantially.** Both outcome groups have median
   age 39. Mean age is 42.36 among subscribers and 40.87 among non-subscribers;
   the subscriber age distribution also has a larger standard deviation
   (13.08 versus 10.06 years). The mean difference alone does not separate the
   outcomes. Source: [age summaries](../outputs/tables/eda_age_by_outcome.csv).

5. **Subscribers have a higher median balance, with broad ranges in both groups.**
   Median balance is EUR 674 among subscribers and EUR 427 among non-subscribers.
   All 302 negative training balances are retained: 25 subscribers and 277
   non-subscribers. Observed training balances span EUR -3,313 to EUR 42,045.
   Source: [balance summaries](../outputs/tables/eda_balance_by_outcome.csv).

The age and balance figures normalize histogram weights within each outcome
group, so unequal group sizes do not determine their heights. Balance uses a
symmetric-log x-axis with a linear region within +/- EUR 1,000 and unequal-width
bins. The y-axis is the proportion per bin, not a density per euro; no balances
are trimmed, clipped, or changed for plotting. Numeric imputation and scaling
apply only inside preprocessing, not to these observed-value EDA figures.
