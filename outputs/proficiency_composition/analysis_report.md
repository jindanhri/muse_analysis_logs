# Individual proficiency distribution and team composition

## Data integrity and scope

This descriptive report uses **29 rooms × 4 player slots =
116 proficiency-score records** from
`outputs/proficiency_gap/analytic_team_data.csv`. There are no missing scores
or duplicate room IDs, and `JM7dHcNmL` is absent. The four
stored composition metrics exactly match values recomputed from each room's
four scores. The source file was read only.

The analytic table does not retain participant IDs, so uniqueness of people
cannot be re-established from this file alone. It was established upstream
when the proficiency mapping was built.

## Assumptions and descriptive choices

No outcome model is fitted here. Scores are treated as comparable screening
game points, player-number columns are treated as unordered room-membership
slots, and rooms are the independent grouping units. Within-team SD is the
sample SD (`ddof = 1`). The score distribution is discrete and bounded, so
exact-value counts are more appropriate than a kernel density or a fitted
normal curve.

There are no externally validated cutoffs for "low," "medium," or "high"
proficiency similarity. Team SD is therefore retained as a continuous
composition measure. Sample-relative thirds are provided only as a descriptive
index and must not be described as randomized experimental conditions.

## Individual proficiency distribution

| Measure | Value |
|---|---:|
| Mean (SD) | 24.48 (26.97) |
| Median [Q1, Q3] | 20.00 [0.00, 42.50] |
| Observed range | 0–90 |
| Skewness | 1.04 |

The distribution is strongly floor-heavy and right-skewed:

- 41 of 116 scores (35.3%) are zero.
- 52 (44.8%) are 10 or below.
- 76 (65.5%) are 20 or below.
- 29 (25.0%) are 50 or above.
- The observed values are 0, 10, 20, 30, 40, 50, 60, 80, 90; no score of 70 occurs.

A Shapiro-Wilk test rejects a normal description, *W* =
0.829, *p* < .001. This is expected
for a discrete, bounded distribution and is not itself a data-quality failure.

## Team composition

| Team-level measure | Mean (SD) | Median [Q1, Q3] | Observed range |
|---|---:|---:|---:|
| Team mean | 24.48 (11.50) | 22.50 [17.50, 32.50] | 7.50–55.00 |
| Within-team SD | 26.23 (10.35) | 25.00 [20.62, 34.03] | 9.57–42.72 |
| Within-team range | 56.90 (23.32) | 60.00 [50.00, 80.00] | 20–90 |
| Mean pairwise gap | 31.03 (12.45) | 30.00 [25.00, 41.67] | 11.67–51.67 |

The realized rooms are predominantly mixed:

- 27/29 (93.1%) contain at least one zero score; 13/29 contain at least two.
- 23/29 (79.3%) contain at least one score of 50 or above.
- 21/29 (72.4%) contain both a zero and a score of 50 or above.
- 15/29 (51.7%) have a range of at least 60; only 6/29 have a range of 30 or less.
- 10/29 teams have a top player at least 40 points above the second-highest player.
- No room has four identical scores (0 observed); there are 24 distinct sorted compositions.

Composition extremes are:

- Lowest team mean: `mMXeND8_2` [0, 0, 10, 20], mean = 7.5.
- Highest team mean: `w0hvdqHSM` [0, 50, 80, 90], mean = 55.0.
- Smallest within-team SD: `GRnOcCOTe` [0, 10, 20, 20], `mMXeND8_2` [0, 0, 10, 20], SD = 9.57.
- Largest within-team SD: `jzQTUjbT6` [0, 0, 20, 90], SD = 42.72.
- Largest mean pairwise gap: `FJo7npG26` [0, 20, 60, 90], `TeDJgLdXM` [0, 20, 60, 90], gap = 51.67.

## Dependence among composition measures

Team mean and team SD are strongly related, Pearson *r* =
0.742, *p* < .001; Spearman
ρ = 0.758. This dependence is partly expected from the
bounded, floor-heavy score distribution: rooms with very low means have
little mathematical room for a large SD.

The alternative gap metrics are nearly redundant:

- Team SD versus range: *r* = 0.982.
- Team SD versus mean pairwise gap: *r* = 0.987.

Consequently, team mean should remain a covariate when estimating a
proficiency-gap association, and SD, range, and mean pairwise gap should not
be entered together in the same small-sample model. Team SD is the most
conventional continuous primary metric; range and pairwise gap are suitable
as separate sensitivity definitions.

## Descriptive grouping, if a table requires categories

Empirical team-SD thirds use cutpoints 21.79 and 31.34, producing:

- Lower sample third: 10 rooms.
- Middle sample third: 9 rooms.
- Upper sample third: 10 rooms.

These labels indicate relative position in this sample only. They do not mean
that the lower-third teams are substantively homogeneous, and they should not
replace continuous SD in the primary analysis.

## Random-assignment benchmark

The one-way grouping ICC is -0.090. A negative sample ICC
indicates no positive proficiency clustering and is conventionally interpreted
as approximately zero rather than as a meaningful negative population
correlation.

In 200,000 seeded random regroupings of the same
116 scores into 29 rooms of four:

- Observed mean team SD = 26.23; permutation mean = 24.37, two-sided *p* = 0.120.
- Observed mean team range = 56.90; permutation mean = 52.07, two-sided *p* = 0.071.
- Observed team-mean/SD correlation = 0.742; permutation mean = 0.687, two-sided *p* = 0.586.

There is no decisive departure from unrestricted random regrouping at
α = .05. This benchmark is not proof of successful randomization and assumes
there were no assignment blocks or constraints beyond four people per room.

## Figures

- [Individual distribution and metric dependence](figures/fig_proficiency_distribution_and_dependence.pdf)
  ([600-dpi PNG](figures/fig_proficiency_distribution_and_dependence.png))
- [All 29 team compositions](figures/fig_team_compositions.pdf)
  ([600-dpi PNG](figures/fig_team_compositions.png))

## Reproducibility

Run from the repository root:

```bash
python3 -m pip install -r requirements-proficiency-gap.txt
python3 scripts/summarize_proficiency_composition.py --overwrite
```

`run_metadata.json` records the software versions, source hash, seed, and
permutation count. `individual_proficiency_long.csv` and
`team_composition.csv` contain the complete derived records used here.
