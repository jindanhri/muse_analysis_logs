# Model specifications

## Analysis unit and outcomes

- Independent unit: one four-person room/team (57 rooms).
- Primary outcome: the arithmetic mean of each room's Grid 4 and Grid 5
  performance scores.
- Repeated outcome: the two main-task scores in long format (114 rows nested in
  57 rooms).
- Grid 6 is a shorter practice task. It is described separately and appears
  only in a labeled sensitivity model. Grids 8 and 9 are omitted.

## Predictor scaling

Team mean proficiency and sample SD are centered and divided by their pooled
between-room sample SDs. One unit is therefore **14.082
proficiency points for team mean** and **10.229
points for team SD**. The interaction is the product of these centered z scores.

## Task-order treatment

The two observed sequences are Grid 4→Grid 5 (26 rooms) and Grid 5→Grid 4
(31 rooms). The declared sequence was checked against score timestamps for
every room. All baseline room-level models include sequence. Grid-specific
models include whether that grid was first or second. Repeated-grid models
include grid identity, sequence, and an earlier/later-main-task indicator.
Grid 8 occurs between the two main tasks, so “earlier/later main task” is more
literal than “consecutive first/second trial.”

The order follow-up adds three explicit moderation analyses:

1. Room-average HC3 models interact sequence with team mean, team SD, and
   mean×SD. These test whether the proficiency–performance relationship
   differs between Grid 4→5 and Grid 5→4 rooms; the preferred version includes
   the cohort-by-sequence block.
2. A paired HC3 model of later-minus-earlier score uses effect-coded sequence
   to decompose proficiency-slope changes into earlier/later and Grid 4/Grid 5
   components. A stratified whole-room bootstrap checks all six modifiers.
3. A saturated repeated-grid CR1/random-intercept crossover sensitivity
   simultaneously interacts proficiency mean, SD, and mean×SD with effect-coded
   sequence, grid, and earlier/later position. Cohort-by-sequence,
   cohort-by-grid, and cohort-by-position terms are also included.

The position coefficient is a two-period effect and may reflect practice,
fatigue, time, intervening Grid 8, or carryover. The crossover parameterization
separates additive grid and period contrasts, but unrestricted differential
carryover cannot also be identified without additional assumptions.

## Planned room-level models

The primary additive model is:

`mean(Grid 4, Grid 5) ~ z(team mean) + z(team SD) + cohort + sequence`

The secondary interaction model adds:

`z(team mean) × z(team SD)`

HC3 covariance is used because cohort-specific outcome variance differs and
there are only 57 independent rooms. Separate mean-only and SD-only models show
their marginal associations. Grid-specific models use the same composition
terms and adjust for cohort and whether that grid occurred second.

## Repeated-grid models

The random-intercept model is:

`score ~ z(mean) * z(SD) + cohort + sequence + grid + second-task + (1 | room)`

Mean-only, SD-only, and additive mean-plus-SD versions are also fit so the
predictors can be examined separately and jointly. REML likelihoods are not
compared across these differing fixed-effect specifications.

The simple order-sensitive mixed model additionally includes:

`z(mean) * second + z(SD) * second + z(mean)*z(SD) * second`

The saturated crossover sensitivity uses −0.5/+0.5 contrasts and includes the
corresponding three proficiency terms interacted with sequence, grid, and
earlier/later position. Including grid interactions is necessary to keep a
grid-specific slope difference from being attributed to position.

Because Grid 4 and Grid 5 have different raw-score dispersions, the preferred
room-level sequence and paired decomposition tests are also repeated after
standardizing scores within each grid. This changes coefficient units to grid
SDs and checks whether raw-point moderation is driven by scale.

It is a Gaussian random-intercept model fit by exact REML. For room `i`,
`V_i = sigma_e^2 I + sigma_room^2 J`. The two log variance components are
optimized with SciPy L-BFGS-B from three starts. Fixed-effect intervals use a
simple conservative room-count t approximation with
`rooms - fixed parameters` degrees of freedom; this is not a
Satterthwaite/Kenward–Roger correction and does not include variance-component
estimation uncertainty. The random-intercept model also assumes a common
within-grid residual variance and compound symmetry. The same fixed-effects
design is therefore fit with room-clustered CR1 covariance as a robustness
check.

## Resampling and exploratory analyses

- 20,000 whole-room bootstrap samples, stratified by
  cohort and sequence, provide percentile intervals for the interaction model.
- A second 20,000-sample stratified whole-room bootstrap
  provides percentile intervals for the three earlier/later and three
  grid-specific slope modifiers in the paired order decomposition.
- 20,000 Freedman–Lane residual permutations within
  cohort-by-sequence blocks provide an exchangeability-based sensitivity test.
  Because residual heteroskedasticity is plausible, HC3 and the stratified
  room bootstrap—not these classical partial-F permutations—anchor inference.
- Leave-one-room-out cross-validation compares incremental prediction.
- Alternative summaries (range, pairwise gap, min/max, and zero count) are
  exploratory and are never entered together with the nearly redundant SD
  metric.
