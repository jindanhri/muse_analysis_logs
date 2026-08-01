# Grid 4 versus Grid 5 performance

## Analysis sample

The analysis includes **N = 29 independent rooms** with complete
Grid 4 and Grid 5 scores. The following room was excluded before analysis:
`JM7dHcNmL`. All 116 participant IDs are unique
across these rooms. Raw files were read only.

Randomized intended-task sequence was:

- Grid 4 → Grid 5: 13 rooms
- Grid 5 → Grid 4: 16 rooms

## Assumptions and model choice

The two scores are repeated observations from the same room, so a two-sided
paired comparison is required; treating the 58 scores as
independent would underestimate uncertainty. The paired t-test assumes
independent rooms, an approximately normal distribution of room-level
differences, and no extreme influential differences. It also assumes that a
score point has a comparable meaning and opportunity on the two map layouts.

Task order is important because Grid 4 was the second intended task for one
sequence and Grid 5 was second for the other. Therefore, the unadjusted paired
test is supplemented with an effect-coded two-sequence difference model:

`Grid 4 − Grid 5 = order-balanced grid contrast + period effect × sequence`.

This model uses Welch-Satterthwaite inference and assumes additive grid and
period effects with no differential carryover. With only two sequences,
differential carryover or a grid-by-period interaction cannot be identified
separately. The period estimate can reflect practice, fatigue, or any other
time-varying influence; it is not proof of learning.

## Results

Grid 4 scores (*M* = 853.45, *SD* = 201.71) were
higher than Grid 5 scores (*M* = 724.83, *SD* =
167.81). The unadjusted within-room difference was
128.62 points, 95% CI
[82.32, 174.93],
*t*(28) = 5.69,
*p* < .001, Cohen's *d*<sub>z</sub> =
1.06, 95% CI
[0.59, 1.51].
Grid 4 was higher in 23 rooms, lower in
4, and tied in 2.

The raw grid difference depended strongly on task sequence:

| Intended-task sequence | N | Mean Grid 4 − Grid 5 | 95% CI | Within-sequence p |
|---|---:|---:|---:|---:|
| Grid 4 → Grid 5 | 13 | 26.92 | [-14.97, 68.82] | = .187 |
| Grid 5 → Grid 4 | 16 | 211.25 | [164.88, 257.62] | < .001 |

The between-sequence contrast in room differences was
184.33 points, 95% CI
[124.75, 243.90],
Welch *t*(27.00) =
6.35, *p* < .001.

Under the additive two-sequence model, the **order-balanced Grid 4 advantage**
was 119.09 points, 95% CI
[89.30,
148.87], Welch
*t*(27.00) =
8.20, *p*
< .001. The estimated **second-versus-first
intended-task effect** was 92.16 points, 95% CI
[62.38, 121.95],
*t*(27.00) =
6.35, *p* < .001.

Thus, Grid 4 received higher scores even after balancing task sequence, and
scores were also substantially higher on the second intended task. The
unadjusted paired contrast should not be reported alone because it mixes grid
identity and task position in the realized 16-versus-13 sequence allocation.

## Assumption checks and sensitivity analyses

- Paired-difference normality: Shapiro-Wilk *W* =
  0.954, *p* = .234;
  skewness = 0.148.
- No paired difference fell beyond the 1.5-IQR fences
  [-245.0, 515.0].
- Order-model residual normality: Shapiro-Wilk *W* =
  0.988, *p*
  = .980.
- Difference variances by sequence: Brown-Forsythe *F* =
  1.404, *p* = .246.
  Welch inference was used regardless.
- Robust paired sensitivities agreed: exact sign-flip *p*
  < .001, Wilcoxon signed-rank *W* =
  21.0, *p*
  < .001, and exact sign-test *p*
  < .001.

There is no evident serious paired-t violation in this sample, but normality
tests have limited power at N = 29. The Q-Q plots and point-level
figure should be retained with the analysis record.

## Figures

- [Paired scores and task-order comparison](figures/fig_grid4_grid5_comparison.pdf)
  ([600-dpi PNG](figures/fig_grid4_grid5_comparison.png))
- [Assumption diagnostic Q-Q plots](figures/fig_grid4_grid5_diagnostics.pdf)
  ([600-dpi PNG](figures/fig_grid4_grid5_diagnostics.png))

In Figure 1a, the x-axis denotes grid identity rather than chronological task
position. Diamonds show means and 95% CIs. Figure 1b shows each room's score
difference by randomized sequence; diamonds again show means and 95% CIs.

## Reproducibility

Run from the repository root:

```bash
python3 -m pip install -r requirements-proficiency-gap.txt
python3 scripts/compare_grid_scores.py --overwrite
```

`run_metadata.json` records exclusions, software versions, the plotting seed,
relative paths, and SHA-256 input hashes. `paired_room_scores.csv` contains the
complete room-level analytic table; `statistical_tests.csv` contains
full-precision results.

## Reporting note

This is a two-sided contrast because the question asked whether the grids
differed. If it was not preregistered, label it exploratory. No multiplicity
adjustment is needed for this isolated contrast, but it should join the
appropriate correction family if reported alongside a larger set of post-hoc
grid comparisons.
