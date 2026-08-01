# Handoff: combined team proficiency/performance analysis

## What is ready

The requested two proficiency mappings and two game-score files were validated,
combined by cohort plus exact room ID, and analyzed. `JM7dHcNmL` was
removed. The final sample is **57 teams / 228 people**, with **114 main-task
scores** (Grid 4 and Grid 5) and 57 descriptive Grid 6 practice scores.

Start with:

1. [`analysis_report.md`](analysis_report.md) for methods, results, caveats, and
   interpretation.
2. [`figures/fig_01_distributions.png`](figures/fig_01_distributions.png) for
   the requested proficiency and grid-grouped performance distributions.
3. [`figures/fig_02_proficiency_performance_associations.png`](figures/fig_02_proficiency_performance_associations.png)
   for the mean, SD, and mean×SD relationships.
4. [`tables/ols_and_cluster_model_coefficients.csv`](tables/ols_and_cluster_model_coefficients.csv)
   and [`tables/mixed_model_coefficients.csv`](tables/mixed_model_coefficients.csv)
   for exact estimates.
5. [`figures/fig_06_order_moderation.png`](figures/fig_06_order_moderation.png)
   and [`tables/order_moderation_tests.csv`](tables/order_moderation_tests.csv)
   for the explicit sequence- and position-moderation reanalysis.
6. [`tables/paired_order_moderation_room_bootstrap.csv`](tables/paired_order_moderation_room_bootstrap.csv)
   for stratified whole-room intervals on position and grid slope changes, and
   [`tables/order_scale_sensitivity_coefficients.csv`](tables/order_scale_sensitivity_coefficients.csv)
   for within-grid-standardized outcome checks.
7. [`data/combined_team_analysis.csv`](data/combined_team_analysis.csv) for the
   analysis-ready one-row-per-team dataset.
8. [`tables/matched_room_ids.csv`](tables/matched_room_ids.csv) for the exact
   57 matched room IDs and their cohort/order labels.

## Main takeaway to check

The primary additive HC3 model estimates:

- team mean: 145.5 (95% CI [109.7, 181.4], p < .001);
- within-team SD: -5.0 (95% CI [-39.3, 29.3], p = .771).

The secondary mean×SD term is
-17.9 (95% CI [-58.8, 23.0], p = .384), with stratified room
bootstrap interval [-64.6, 14.1].

Order was already included as a covariate in the original models. The expanded
tests found no clear joint sequence moderation
(p = .251) or earlier/later-position
moderation after separating grid-slope differences
(p = .356). The saturated crossover CR1
position test was p = .141. This is
distinct from the large adjusted later-versus-earlier score contrast,
95.5 (95% CI [75.3, 115.7], p < .001): order/period matters for score level, but there is not
clear evidence here that it changes the proficiency slopes. Compare the
sequence-specific intervals, mixed model, and grid/cohort sections before
making a claim.

There is an exploratory, covariance-sensitive grid-specific moderation signal:
the paired HC3 joint p = .055, versus p
= .011 under saturated CR1 and p
= .036 under REML. This concerns
Grid 4 versus Grid 5 slope heterogeneity, not sequence or earlier/later
moderation. It weakens to p
= .147 after standardizing outcomes
within grid in the preferred paired HC3 model, so it should not be promoted to
a primary finding.

## Things worth checking before publication

- Confirm that Grid 6 should remain labeled “practice” and outside primary
  inference. Repository conventions support this choice.
- Decide whether a smallest meaningful score difference can be specified. If
  so, an equivalence analysis could be added; ordinary non-significance does
  not establish no effect.
- Review the observed-support and diagnostics panels before describing the
  interaction, especially predictions at extreme mean/SD combinations.
- Treat the later-versus-earlier coefficient as a two-period order contrast,
  not a pure learning effect: practice, fatigue, elapsed time, intervening
  Grid 8, and carryover are not separately identified.
- Treat all effects as associations. Team composition was not manipulated and
  the retained sample was selected after allocation.
- Alternative min/max, range, pairwise-gap, zero-burden, rate, standardized
  outcome, and practice-adjusted models are explicitly exploratory.

## Folder map

- `data/`: individual-long, team-wide, and Grid 4/5/6 task-long clean datasets.
- `tables/`: matching audit, descriptive statistics, correlations, all model
  coefficients, order-specific effects and joint moderation tests,
  bootstrap/permutation/CV, diagnostics, and influence checks.
- `models/`: exact specifications plus REML variance-component summary.
- `figures/`: PDF and 300-dpi PNG figures.
- `run_metadata.json`: source hashes and computational provenance.

## Re-run

```bash
python3 scripts/analyze_combined_team_proficiency_performance.py --overwrite
```

No source CSV is modified.
