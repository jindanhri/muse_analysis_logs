# Combined Spatial Exploration Diversity analysis

## Plain-language answer

The combined dataset contains the requested **57 valid rooms**: 29 from the
0717 export and 28 from the 0723 export. Whole-task SED is calculable for all
57 rooms.

For the temporal comparison, SED is higher in the second half on both grids:

| Grid | Paired rooms | First-half mean | Second-half mean | Mean change (second − first) | Stratified BCa 95% CI | Exact paired sign-flip p | Holm-adjusted p |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | 56 | 0.2540 | 0.3271 | +0.0730 | [0.0513, 0.0998] | 1.43e-08 | 1.43e-08 |
| 5 | 57 | 0.1961 | 0.3108 | +0.1147 | [0.0845, 0.1469] | 3.84e-10 | 7.68e-10 |

This is strong evidence of a temporal increase in spatial differentiation
between teammates. The effect is not just a few extreme rooms: SED increased
in 46/56 Grid-4 rooms and
49/57 Grid-5 rooms.

One carefully retained exception is important: `fSD0GoXhr` Grid 4, empty player 3 first-half distribution. Its
full-grid SED is valid, but unsmoothed half-specific SED is mathematically
undefined. It is left missing rather than smoothed or imputed. Consequently,
Grid 4 has 56 paired rooms; Grid 5 has all 57.

## What SED measures

For each player, movement destinations (`cellX`, `cellY`) are converted to a
visit-probability distribution over the 12 × 12 stored grid. For four players
there are six unordered pairs. SED is their mean Jensen–Shannon divergence:

`SED = (1 / 6) × Σ JSD(P_i, P_j)`, for all `i < j`.

JSD uses base-2 logarithms, so SED is in bits and lies from 0 to 1. A value
near 0 means players visited cells in similar proportions; a larger value
means their spatial distributions differed more. No pseudocounts or smoothing
are used. Same-cell movement records are included in the primary metric,
consistent with the recorded visit-event definition.

Whole-session SED pools each player's Grid-4 and Grid-5 visit counts before
normalization. This pooled value is not the arithmetic mean of the two
grid-specific SED values.

## Data inspection and inclusion

| Cohort | Raw movement rows | Valid rooms | Valid players | Retained main-grid tagged rows | Strict rows inside task windows | Before start | At/after end excluded | Heatmap groups cross-checked |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0717 | 362,528 | 29 | 116 | 226,678 | 226,645 | 0 | 33 | 530 |
| 0723 | 324,234 | 28 | 112 | 216,152 | 216,127 | 0 | 25 | 512 |

- 0717 uses the retained-30 proficiency mapping with canonical room
  `JM7dHcNmL` removed, giving the requested 29.
- 0723 uses the repository's primary 28-room validity mapping. It reflects
  57 exported rooms minus 23 incomplete rooms, five rooms with sustained
  pre-terminal inactivity, and one complete room with late-session cessation
  and no post-survey.
- Every included room has exactly four rostered players, complete task
  endpoints, and a valid Grid-4/Grid-5 order. Player assignments were checked
  using cohort, study, room, participant, and session together.
- Retained cohorts have no overlapping room, participant, session, or study
  IDs. Cohort remains in every output key to make provenance explicit.
- `cellX,cellY` exactly matched `toX,toY` in every retained movement row. Raw
  heatmap-summary counts exactly matched the raw movement groups.
- Task windows use `[task_start, task_end)`. This excludes
  58
  retained-room rows at or after an endpoint and includes no rows before a
  start. The largest excluded post-end lag was
  1,476
  ms.

## Whole-session and grid-specific SED

| Cohort | Rooms | Mean pooled whole-session SED | Mean Grid-4 SED | Mean Grid-5 SED |
|---|---:|---:|---:|---:|
| 0717 | 29 | 0.1651 | 0.2507 | 0.2015 |
| 0723 | 28 | 0.1494 | 0.2281 | 0.1851 |
| combined | 57 | 0.1574 | 0.2396 | 0.1935 |

Room-level values, pairwise JSD components, and player probability
distributions are in the CSV outputs listed below.

## Statistical test used for first-half versus second-half SED

### Primary test: exact paired mean sign-flip permutation

The unit of analysis is a **room**, not a player or movement row. For each
room and grid, the analysis computes `d = second-half SED − first-half SED`.
Under the null hypothesis that the labels “first” and “second” are
exchangeable within a room, each room's `d` can be sign-flipped. The exact
two-sided p-value is the fraction of all `2^N` sign assignments whose absolute
mean change is at least as large as observed. A branch-and-bound counter
enumerates the tail exactly; it is not a Monte Carlo p-value.

Because Grid 4 and Grid 5 are two planned tests, Holm's step-down procedure
controls the family-wise error rate across them. The conclusions remain
significant after this correction.

The uncertainty interval is a **95% BCa paired-room bootstrap**, resampling
rooms within the 0717 and 0723 cohorts separately so the observed batch sizes
stay fixed. It estimates the plausible range for the mean change.

### Robustness tests

The CSV also reports:

- the exact Wilcoxon signed-rank test, which uses ranks and is less sensitive
  to extreme change values;
- the exact sign test, which asks only whether more rooms increase than
  decrease;
- a conventional paired t-test and standardized paired mean effect (`d_z`) as
  a parametric sensitivity analysis.

| Grid | Exact Wilcoxon p (Holm p) | Rank-biserial effect | Exact sign p (Holm p) | Paired t p (Holm p) | Paired d_z |
|---|---:|---:|---:|---:|---:|
| 4 | 2.78e-08 (2.78e-08) | 0.786 | 1.25e-06 (1.25e-06) | 2.34e-07 (2.34e-07) | 0.788 |
| 5 | 2.97e-10 (5.94e-10) | 0.858 | 2.72e-08 (5.43e-08) | 1.54e-09 (3.07e-09) | 0.955 |

All of these tests agree on the direction and statistical significance.
P-values quantify incompatibility with each test's null model; they are not
the probability that the null hypothesis is true.

### Acquisition-batch check

The room-level changes do not show evidence of differing between acquisition
batches. The estimated 0723-minus-0717 mean-change differences are
-0.0190 and
-0.0015,
respectively. Welch tests, aligned with those mean differences and
Holm-adjusted across grids, give p=
0.897 for Grid 4
and p=0.963 for
Grid 5. Exact Mann–Whitney distribution/rank sensitivity p-values are
0.758
and
0.818.
This is a consistency check, not proof that the batches are identical.

### Event-count sensitivity

Shorter windows can inflate empirical divergence when there are fewer samples.
As a sensitivity analysis, all eight player-half distributions within each
room-grid were hypergeometrically downsampled to their common minimum event
count (41–560), then SED was averaged
over 500 fixed-seed replicates.

- Grid 4 rarefied mean change:
  0.0717, exact Wilcoxon
  p=1.27e-08.
- Grid 5 rarefied mean change:
  0.1085, exact Wilcoxon
  p=3.49e-10.
- Removing same-cell records also preserves the direction: Grid 4 change
  0.0741, Grid 5 change
  0.1133.

These are sensitivity checks; the raw all-event half comparison above remains
the primary analysis.

## Trends at different time-window sizes

Each task is divided by normalized elapsed time into K=2, 5, and 10 equal
windows using
`min(K−1, floor((time−start)×K/(end−start)))`. The median analyzed task lasts
605.8 seconds, so the windows are approximately
303, 121, and
61 seconds.

The 2-window analysis is the planned half comparison. For exploratory 5- and
10-window trend tests, a room-grid profile is included only if every player
has at least 20 events in every bin. A linear
SED slope is estimated within each room. The mean-slope analysis uses a
one-sample t-test of the room slopes with Holm adjustment across the four
exploratory K-by-grid tests, and a cohort-stratified BCa interval describes
uncertainty. An **exact Wilcoxon signed-rank test** is reported as a
distribution-free sensitivity test of whether the signed-rank location is
zero; its four p-values are Holm-adjusted separately.

| Grid | Windows | Complete raw profiles | Profiles meeting ≥20 events/player/bin | Mean slope | BCa 95% CI for mean slope | Median slope | Mean last−first-window change | Mean events/player, first→last bin | Holm t-test p | Holm exact-Wilcoxon p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 5 | 56 | 55 | 0.0909 | [0.0534, 0.1356] | 0.0440 | 0.0634 | 184.4→196.9 | 0.000149 | 0.000369 |
| 5 | 5 | 55 | 54 | 0.1936 | [0.1485, 0.2379] | 0.1754 | 0.1495 | 197.7→197.1 | 1.12e-10 | 8.8e-11 |
| 4 | 10 | 54 | 49 | 0.0636 | [0.0319, 0.0998] | 0.0430 | 0.0387 | 90.8→100.7 | 0.000669 | 0.00251 |
| 5 | 10 | 50 | 46 | 0.1837 | [0.1428, 0.2264] | 0.1701 | 0.1734 | 97.5→99.5 | 2.43e-10 | 5.64e-10 |

The trajectory figures should be interpreted within a given resolution.
Absolute SED typically rises as bins get finer because each empirical
distribution contains fewer movement events. Therefore, comparing the
vertical level of K=2 directly with K=10 would confound temporal scale with
sampling sparsity. The centered-change figure is included to make
within-resolution trends easier to see.

No event-count rarefaction was applied to the K=5/K=10 slopes. The table shows
that mean per-player counts are similar in the first and last analyzed bins,
and the ≥20 threshold removes the sparsest profiles, but residual
within-resolution sampling-depth effects remain possible. The plotted
K=5/K=10 profiles use the same thresholded subsets as the tests; their
bootstrap ribbons are pointwise, not simultaneous.

Grid 5 shows the clearest, nearly monotonic rise at both resolutions. Grid 4
has a smaller and less linear trend: at K=10 the mean trajectory turns down
in the final bin, and only
31/49 room
slopes are positive. Its magnitude-free Holm sign-test p-value is
0.0854,
so that fine-resolution Grid-4 pattern should be treated as weaker and
magnitude-dependent rather than as uniformly increasing across rooms.

## Heatmaps

Each room figure contains 16 panels: four players across Grid-4 first/second
half and Grid-5 first/second half. Each panel is normalized to that
player-half's visit probabilities, and all panels in a room share a color
scale. Thus the visual comparison aligns with the probability distributions
used by JSD rather than being dominated by raw event volume. An empty panel is
shown explicitly rather than filled.

- `room_half_heatmap_gallery.html`: browsable gallery.
- `room_half_heatmap_index.csv`: room-to-image index.
- `room_half_heatmaps/0717/` and `room_half_heatmaps/0723/`: 57 PNG figures.

## Output files

- `spatial_exploration_diversity_combined.csv`: one row per room with pooled and grid-specific SED.
- `spatial_exploration_diversity_combined_pairwise.csv`: the six player-pair JSD values behind each room SED.
- `spatial_exploration_diversity_combined_player_distributions.csv`: nonzero player-cell counts and probabilities.
- `spatial_exploration_diversity_descriptive_statistics.csv`: cohort and combined descriptive summaries.
- `spatial_exploration_diversity_combined_temporal_halves.csv`: room-grid first/second values, counts, missingness,
  rarefaction, and moving-only sensitivities.
- `spatial_exploration_diversity_combined_temporal_tests.csv`: primary and sensitivity statistical tests.
- `spatial_exploration_diversity_time_windows.csv`: every room/grid/bin SED at K=2, 5, and 10.
- `spatial_exploration_diversity_time_window_tests.csv`: exploratory room-slope tests.
- `temporal_half_paired_sed.png`: paired first/second-half figure.
- `time_window_sed_trends.png`: multiresolution room and mean trajectories.
- `time_window_sed_changes.png`: first-window-centered trajectories.
- `movement_data_audit.csv`: source-row and boundary audit.
- `source_file_checksums.csv`: SHA-256 checksums of all source inputs.

## Reproducibility

Run from the repository root:

```bash
python3 scripts/analyze_combined_spatial_exploration_diversity.py --overwrite
```

This run used 20,000 BCa bootstrap samples,
500 rarefaction replicates,
2,000 plot-bootstrap samples, and random seed 20260727.

## Interpretation limits

- SED is descriptive of distributional separation; it does not say which
  player explored more, why separation arose, or whether separation is
  beneficial.
- Repeated movement records are temporally dependent, which is why statistical
  inference is performed at the room level.
- Half-window boundaries are normalized by each task's duration; they are not
  based on a fixed wall-clock timestamp.
- The finer-window slope analyses are exploratory and more sensitive to sparse
  sampling than the primary half comparison.
