# Combined team proficiency and performance analysis

## Executive result

The analysis contains **57 independent four-person teams** (29 from 0717 and
28 from 0723), **228 unique participants**, and one exactly matched score per
room for Grids 4, 5, and 6. Room `JM7dHcNmL` was removed before matching.
The primary outcome uses only the two main tasks, Grids 4 and 5.

Average team proficiency showed a clear positive adjusted association with
mean main-task performance: **145.5 (95% CI [109.7, 181.4], p < .001)**
score points per one between-team SD (14.08
proficiency points). In the same model, within-team proficiency SD was
**-5.0 (95% CI [-39.3, 29.3], p = .771)** per one between-team SD
(10.23 proficiency points).

The secondary mean-by-SD interaction was
**-17.9 (95% CI [-58.8, 23.0], p = .384)**. Its stratified
whole-room bootstrap interval was **[-64.6, 14.1]**.
This estimates whether the mean-proficiency slope changes as within-team
dispersion changes; it is not evidence that dispersion has a uniform effect at
all team means.

The repeated-grid random-intercept model returned mean **141.9 (95% CI [98.6, 185.1], p < .001)**, SD
**-3.3 (95% CI [-45.5, 39.0], p = .878)**, and interaction **-17.9 (95% CI [-59.0, 23.2], p = .386)**. In this complete balanced
two-grid design, the team-composition point estimates are algebraically
equivalent to the room-average interaction model; the mixed model adds the
within-room covariance decomposition and grid/position effects rather than an
independent replication. Its room-level intraclass correlation was
**0.862**, confirming that the 114 task rows cannot be treated as
independent observations.

The original models already adjusted for task sequence and, where applicable,
earlier/later main-task position. The order-focused reanalysis additionally
tested whether the proficiency slopes themselves changed with order, while
separating grid-specific from position-specific slope changes. It found no
clear joint sequence moderation in the cohort-by-sequence-adjusted HC3 model
(F(3,
47) =
1.41,
p = .251) or earlier/later moderation in the
paired decomposition
(F(3,
47) =
1.11,
p = .356). This does **not** mean order was
irrelevant to score level: grid and task position had large adjusted main
effects. It means the data did not establish that order altered the estimated
relationship between team proficiency composition and performance.

These are associations, not causal effects. Team composition was not
experimentally manipulated, retained-room selection occurred after assignment,
and the proficiency measure is a discrete, bounded screening-game score.

## Data inspection and matching

| Cohort | Mapping rows before | Excluded | Retained/matched rooms | Participants | Main-task rows |
|---|---:|---:|---:|---:|---:|
| 0717 | 30 | 1 | 29 | 116 | 58 |
| 0723 | 28 | 0 | 28 | 112 | 56 |
| **Total** | **58** | **1** | **57** | **228** | **114** |

All retained proficiency rooms matched their cohort-specific game-score file.
Every retained room had exactly one row for each of Grids 4, 5, 6, 8, and 9.
There were no duplicate room-grid rows, missing values, cross-cohort room
overlap, or participant reuse in the combined retained sample. Game-score rows
from non-retained rooms were intentionally left unmatched and excluded.

The stored team SD is the **sample SD (`ddof=1`)** and all stored means, SDs,
and ranges recomputed from the four individual scores. Exact match counts are
in `tables/room_matching_audit.csv`; the complete 57-room ID list is in
`tables/matched_room_ids.csv`.

## Distribution summaries

Individual proficiency was discrete and floor-heavy: *n* =
228, mean = 25.83,
SD = 27.47, median =
20, IQR =
[0, 50], range =
[0, 90].
There were 75 zero scores
(32.9%).
The cohorts were descriptively similar: 0717 had *n* =
116, mean =
24.48, SD =
26.97, median =
20, and
35.3% zeros; 0723 had *n* =
112, mean =
27.23, SD =
28.04, median =
20, and
30.4% zeros.

| Grid | Role | N teams | Mean | SD | Median | IQR | Range |
|---|---|---:|---:|---:|---:|---:|---:|
| 4 | Main | 57 | 858.42 | 230.41 | 870 | [760, 1030] | [170, 1280] |
| 5 | Main | 57 | 723.33 | 180.65 | 730 | [640, 810] | [240, 1160] |
| 6 | Practice | 57 | 88.95 | 34.21 | 90 | [60, 120] | [0, 120] |

Grid 6 is kept on its own scale because it is shorter and has a much smaller
score range. It also has a ceiling pile-up: 25 of 57
teams (43.9%) scored 120. Raw scores are never pooled
across practice and main tasks.

## Why these models

The room is the independent unit: duplicating a shared team outcome onto 228
participant rows would be pseudoreplication. The room-average HC3 analysis uses
all independent information for team-level composition and is robust to
heteroskedasticity. Grid-specific regressions show task heterogeneity. The
random-intercept/clustered models retain both repeated scores, adjust for grid
and task position, and model the strong within-room dependence.

Team mean and SD were correlated (*r* = 0.447),
so an SD-only coefficient mixes proficiency level and dispersion. Mean and SD
are centered before interaction, and the joint additive coefficient is the
main interpretation. Grid 4 and Grid 5 scores were strongly correlated within
room (*r* = 0.862).

## Room-level results

| Model | Mean proficiency (per SD) | Team SD (per SD) | Mean × SD |
|---|---|---|---|
| Unadjusted separate models | 145.9 (95% CI [111.0, 180.7], p < .001) | 64.4 (95% CI [16.3, 112.6], p = .010) | — |
| Covariate-adjusted separate models | 143.3 (95% CI [106.6, 180.0], p < .001) | 58.8 (95% CI [7.9, 109.6], p = .024) | — |
| **Primary additive joint model** | 145.5 (95% CI [109.7, 181.4], p < .001) | -5.0 (95% CI [-39.3, 29.3], p = .771) | — |
| Secondary interaction model | 141.9 (95% CI [104.2, 179.5], p < .001) | -3.3 (95% CI [-41.7, 35.2], p = .866) | -17.9 (95% CI [-58.8, 23.0], p = .384) |

As an exchangeability-based sensitivity (not the primary heteroskedasticity-
robust inference), the blocked permutation p-values were
0.0000 for
mean adjusted for SD,
0.8012 for
SD adjusted for mean, and
0.3454
for the interaction beyond both main effects.

## Random-intercept mixed regressions

All mixed models adjust for cohort, task sequence, grid identity, and whether
the task occurred second, with a room random intercept.

| Mixed model | Mean proficiency (per SD) | Team SD (per SD) | Mean × SD |
|---|---|---|---|
| Mean only | 143.3 (95% CI [105.7, 180.9], p < .001) | — | — |
| SD only | — | 58.8 (95% CI [7.2, 110.4], p = .026) | — |
| Additive mean + SD | 145.5 (95% CI [103.2, 187.9], p < .001) | -5.0 (95% CI [-47.0, 37.0], p = .812) | — |
| Mean × SD interaction | 141.9 (95% CI [98.6, 185.1], p < .001) | -3.3 (95% CI [-45.5, 39.0], p = .878) | -17.9 (95% CI [-59.0, 23.2], p = .386) |

Because the data are complete and balanced (the same two grids for every
room), the mixed-model team-composition point estimates match the corresponding
room-average estimates algebraically. The mixed formulation is valuable for
the within-room correlation, grid, and task-position components—not as an
independent replication of the team-level slopes.

## Task order and order-moderation results

There were 26 rooms in the Grid 4→Grid 5 sequence (13 in each cohort) and 31
rooms in the Grid 5→Grid 4 sequence (16 in 0717 and 15 in 0723). Timestamp
ordering agreed with the declared sequence for every retained room. Thus, the
earlier analysis did consider ordering as an adjustment variable; this revised
analysis goes further by testing order as a moderator.

Team composition was not perfectly balanced across sequences: mean team
proficiency was
22.69 for
Grid 4→Grid 5 and
28.47 for
Grid 5→Grid 4; mean within-team SD was
23.42 and
26.85,
respectively. Because sequence is a between-room factor, the preferred model
includes cohort-by-sequence so baseline sequence contrasts may differ by
cohort; the proficiency terms and their sequence interactions explicitly
account for composition.

The unadjusted sequence-specific scores were:

| Sequence | First task, mean (SD) | Second task, mean (SD) | Mean within-room second − first |
|---|---:|---:|---:|
| Grid 4→Grid 5 | Grid 4: 756.92 (216.66) | Grid 5: 721.15 (177.50) | -35.77 |
| Grid 5→Grid 4 | Grid 5: 725.16 (186.15) | Grid 4: 943.55 (208.72) | +218.39 |

These raw changes combine task identity and period, so they are not themselves
estimates of a pure learning or fatigue effect. In the simpler room-clustered
repeated model, which adjusts the two simultaneously, Grid 5 versus Grid 4 was
-128.7 (95% CI [-150.2, -107.1], p < .001), and later versus earlier main-task position at centered
proficiency composition was 95.5 (95% CI [75.3, 115.7], p < .001). The latter is a two-period
contrast that may include practice, fatigue, elapsed time, the intervening
Grid 8, or carryover.

The preferred room-average HC3 sequence model allowed the team-mean, team-SD,
and mean×SD slopes to differ between sequences and included the
cohort-by-sequence block:

| Sequence | Team mean (per SD) | Team SD (per SD) | Mean × SD |
|---|---|---|---|
| Grid 4→Grid 5 | 212.1 (95% CI [113.9, 310.3], p < .001) | -51.1 (95% CI [-114.3, 12.0], p = .110) | -62.6 (95% CI [-145.2, 19.9], p = .134) |
| Grid 5→Grid 4 | 122.6 (95% CI [78.1, 167.0], p < .001) | 10.0 (95% CI [-42.5, 62.6], p = .703) | -8.3 (95% CI [-59.9, 43.4], p = .749) |

The three sequence-difference terms were jointly
F(3,
47) =
1.41, p
= .251. Individually, the Grid 5→Grid 4 minus
Grid 4→Grid 5 differences were mean
-89.5 (95% CI [-197.3, 18.3], p = .101), SD
61.2 (95% CI [-21.0, 143.3], p = .141), and mean×SD
54.4 (95% CI [-43.0, 151.8], p = .267). The simpler model
without the cohort-by-sequence block gave p
= .363; the additive-only joint mean/SD test
gave p = .559.

To avoid attributing a grid-specific slope difference to order position, the
paired HC3 model decomposed each room's later-minus-earlier score into a
position component and a Grid 5-minus-Grid 4 component. Its estimated changes
in proficiency slopes from earlier to later were mean
-23.4 (95% CI [-55.6, 8.8], p = .150), SD
8.7 (95% CI [-17.0, 34.4], p = .499), and mean×SD
-8.7 (95% CI [-35.7, 18.3], p = .521). Their joint position
test was F(3,
47) =
1.11, p
= .356. The stratified whole-room bootstrap
95% intervals were
[-50.3, 16.6] for
mean, [-17.0, 33.9] for
SD, and
[-30.0, 23.7] for
mean×SD.

The saturated crossover CR1 model simultaneously included sequence-, grid-,
and position-specific proficiency slopes. Its marginal position-specific
slopes were:

| Position | Team mean (per SD) | Team SD (per SD) | Mean × SD |
|---|---|---|---|
| Earlier main task | 179.0 (95% CI [128.5, 229.6], p < .001) | -24.9 (95% CI [-61.7, 11.9], p = .181) | -31.1 (95% CI [-77.3, 15.0], p = .182) |
| Later main task | 155.6 (95% CI [108.6, 202.6], p < .001) | -16.2 (95% CI [-55.3, 23.0], p = .411) | -39.8 (95% CI [-79.6, 0.1], p = .050) |

Its three position modifiers were jointly p
= .141, while the sequence modifiers
were jointly p = .156. The paired
grid-specific slope test was p = .055; in the
saturated CR1 and REML models the corresponding grid tests were p
= .011 and p
= .036, respectively. Grid-slope
heterogeneity is therefore reported as exploratory and covariance-sensitive.
All nine sequence, grid, and position modifiers were jointly p
= .003 under CR1 and p
= .091 under the random-intercept REML
sensitivity. REML's separate sequence and position joint p-values were
p = .309 and p
= .306.

On outcomes standardized separately within Grid 4 and Grid 5, the joint
sequence test was p = .247, the paired
earlier/later test was p
= .382, and the paired grid
test was p = .147. Thus, the
sequence and position conclusions are stable to outcome scale, while the
paired HC3 raw-point grid signal is not robust to within-grid standardization
and should remain exploratory.

The evidence therefore supports a substantial grid/period scoring pattern, but
does not provide statistically clear evidence that sequence or earlier/later
position modifies the proficiency slopes. The sequence-specific intervals are
wide, so this is absence of detectable moderation—not proof that the slopes
are equal. With only two main-task periods, unrestricted differential
carryover cannot be separated from all grid and period effects without
additional assumptions. Exact coefficients, contrasts, bootstrap intervals,
and joint tests are in the `order_*` and `paired_order_*` tables.

## Grid-specific, cohort, and repeated-task checks

- Grid 4 interaction model: mean
  144.7 (95% CI [97.3, 192.1], p < .001); SD
  9.5 (95% CI [-35.2, 54.2], p = .671);
  mean×SD
  -13.2 (95% CI [-57.9, 31.5], p = .557).
- Grid 5 interaction model: mean
  139.0 (95% CI [106.7, 171.2], p < .001); SD
  -16.0 (95% CI [-50.5, 18.5], p = .356);
  mean×SD
  -22.6 (95% CI [-63.3, 18.0], p = .268).
- In the paired Grid 4-minus-Grid 5 slope-difference model, the mean-slope
  difference was
  5.7 (95% CI [-24.2, 35.7], p = .702), the SD-slope
  difference was
  25.5 (95% CI [4.3, 46.7], p = .020), and the
  mean×SD-slope difference was
  9.5 (95% CI [-15.0, 33.9], p = .440). Their joint
  robust test was F(3,
  51) =
  2.66,
  p = .058. This grid heterogeneity check
  is exploratory and model-dependent; the paired-difference specification
  assumes the composition slopes are not themselves modified by task
  sequence/position.
- 0717 additive model: mean
  131.8 (95% CI [31.0, 232.5], p = .012);
  SD 0.2 (95% CI [-83.9, 84.4], p = .995).
- 0723 additive model: mean
  140.6 (95% CI [95.5, 185.8], p < .001);
  SD -0.5 (95% CI [-51.3, 50.3], p = .984).
- The joint cohort-slope heterogeneity test was
  F(2,
  50) =
  0.11, p = .897.
- The room-clustered repeated-grid estimates are in
  `tables/ols_and_cluster_model_coefficients.csv`; the REML estimates and
  variance components are in `tables/mixed_model_coefficients.csv` and
  `models/mixed_model_fit_summary.csv`.

Differences between grid- or cohort-specific point estimates should be judged
from the explicit interaction/heterogeneity test and uncertainty, not from
whether one subgroup p-value crosses .05.

## Prediction, alternatives, and robustness

Leave-one-room-out RMSE was
201.4 for cohort/sequence only,
141.2 after adding team mean,
142.8 after adding mean and SD, and
144.7 after adding the
interaction. Lower is better. This guards against interpreting in-sample fit
as predictive value.

Exploratory models replace SD with range or mean pairwise gap, test the
weakest/strongest member formulation and zero-score burden, standardize the
two grid outcomes before averaging, model score per minute, and adjust for the
practice score. Their targeted coefficients are in
`tables/alternative_composition_and_sensitivity_models.csv`. These are
hypothesis-generating and should not be selected post hoc as a new primary
result.

The alternative dispersion summaries agreed with the primary SD result:
range was
-4.2 (95% CI [-38.8, 30.3], p = .807)
and mean pairwise gap was
-5.1 (95% CI [-42.2, 31.9], p = .782),
each adjusted for team mean. In the exploratory min/max model, both the
weakest-member coefficient
(82.2 (95% CI [37.3, 127.1], p < .001))
and strongest-member coefficient
(86.7 (95% CI [42.5, 130.9], p < .001))
were positive. This does not identify two independent causal mechanisms; min
and max jointly encode overall team level as well as composition. Adjusting
for Grid 6 practice performance reduced but did not remove the team-mean
association:
103.8 (95% CI [64.8, 142.8], p < .001).
Allowing a cohort-by-sequence fixed effect also left the conclusion unchanged:
mean
135.7 (95% CI [97.6, 173.8], p < .001),
SD
-0.6 (95% CI [-40.0, 38.7], p = .974),
and mean×SD
-14.2 (95% CI [-52.6, 24.3], p = .462).
Zero-score burden, conditional on team mean, was
-28.7 (95% CI [-77.3, 19.9], p = .242).
The grid-standardized outcome preserved the pattern (mean
0.699 (95% CI [0.517, 0.880], p < .001);
SD
-0.024 (95% CI [-0.211, 0.163], p = .800);
mean×SD
-0.091 (95% CI [-0.292, 0.110], p = .366)),
as did score per minute (mean
14.3 (95% CI [10.6, 18.1], p < .001);
SD
-0.4 (95% CI [-4.2, 3.5], p = .842);
mean×SD
-1.7 (95% CI [-5.9, 2.4], p = .399)).

## Diagnostics and limitations

- Interaction-model residual Shapiro–Wilk p:
  0.059.
- Breusch–Pagan p:
  0.041; HC3 remains primary
  regardless.
- Maximum Cook's distance:
  0.129
  (vybjyFa28).
- Leave-one-room-out interaction estimates ranged from
  -27.4 to
  -11.4.
- Full VIF, leverage, influence, convergence, and leave-one-out results are in
  the tables and diagnostic figure.

The interaction has limited power with 57 rooms and sparse support at extreme
mean/SD combinations. A non-significant interval is not evidence of
equivalence. Proficiency is a single bounded, discrete measure with substantial
floor mass, and measurement error can attenuate associations. Mean and SD are
mechanically related under this bounded distribution. Finally, these models
do not establish that changing team composition would cause performance to
change. The REML model's plug-in standard errors use a simple room-count
t approximation, not Satterthwaite/Kenward–Roger, and assume common residual
variance plus compound-symmetric within-room covariance; the HC3 and CR1
results are the robustness checks when those assumptions are doubtful.

## Figures

1. `figures/fig_01_distributions.pdf` — individual proficiency, team
   composition, and Grid 4/5/6 performance distributions.
2. `figures/fig_02_proficiency_performance_associations.pdf` — mean, SD, and
   interaction associations; black lines/bands are adjusted fits, and
   interaction curves are restricted to local observed support.
3. `figures/fig_03_paired_grid_performance.pdf` — paired main-task scores by
   task sequence.
4. `figures/fig_04_interaction_model_diagnostics.pdf` — residual, influence,
   and interaction-support diagnostics.
5. `figures/fig_05_model_coefficients.pdf` — selected room-level robust model
   estimates.
6. `figures/fig_06_order_moderation.pdf` — sequence-specific and
   earlier/later-position proficiency effects with 95% intervals and joint
   moderation tests.

PNG versions are provided for quick viewing.

## Reproduction

From the repository root:

```bash
python3 -m pip install -r requirements-team-proficiency-performance.txt
python3 scripts/analyze_combined_team_proficiency_performance.py --overwrite
```

The script validates all joins and stored metrics before analysis.
`run_metadata.json` records input hashes, package versions, seeds, and model
conventions.
