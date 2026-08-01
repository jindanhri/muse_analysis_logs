# Proficiency-gap analysis report

## Estimand

Among the 29 analyzed rooms that completed both intended tasks
and passed the validity criteria, this analysis estimates the difference in
mean grid-4/grid-5 score associated with a one-SD larger realized within-team
proficiency SD, comparing teams with the same mean proficiency and task order.

Players were randomly allocated to rooms, but proficiency gap was not an
assigned treatment. Because 27 of 57 rooms were excluded after assignment and
1 additional retained room was excluded for this
analysis, the result is reported as an association among the analyzed completing
rooms rather than an unqualified causal effect.

## Validated analysis sample

- Rooms: 29
- Additional retained-room exclusions: 1
  (JM7dHcNmL)
- Task order 5 to 4: 16
- Task order 4 to 5: 13
- Unique room-task scores: 58
- Rooms containing a participant with repeated screening records: 3
- Retained rooms containing a participant from an earlier room: 4
  (GRnOcCOTe, VR0MaNxeI, ZrvdjDrOf, m5GY9IZQ_)
- Retained rooms whose interval overlapped the participant's prior room:
  1 (VR0MaNxeI (226.5 s))
- Grid-4/grid-5 score correlation: 0.798
- Team mean/team SD correlation: 0.742

## Primary result

The unadjusted coefficient for team proficiency SD was
78.0 score points per one sample SD of the gap
(HC3 95% CI [22.3,
133.7]). After adjusting for team mean
proficiency and task order, the coefficient was
0.2 points (HC3 95% CI
[-84.9,
85.3]). The room-bootstrap percentile
interval was [-70.1,
78.3].

The adjusted coefficient for team mean proficiency was
107.6 points per one sample SD (HC3 95% CI
[25.4,
189.9]).

The appropriate interpretation is that realized proficiency dispersion was not
detectably associated with performance after accounting for average team
proficiency. The interval includes potentially meaningful benefits and harms,
so it is not evidence of equivalence or proof of no effect.

4 analyzed rooms include a participant who had already
been rostered in an earlier invalid room. Excluding those rooms gives a gap
coefficient of
26.0 points (HC3 95% CI
[-59.0,
111.0]). This conservative sensitivity
does not change the substantive conclusion, but prior exposure must be reported
because it weakens a clean first-exposure interpretation of random allocation.

## Repeated-task sensitivity

The task-level room-clustered model estimated a gap coefficient of
0.2 points (95% CI
[-72.9, 73.4]),
consistent with the primary room-level result.

## Figure captions

**Figure 1. Proficiency composition and team performance (N = 29 rooms).**
(A) Joint support for team mean proficiency and within-team proficiency SD;
symbols identify randomized task sequence. (B) Observed mean grid-4/grid-5
score against team SD. Point color represents team mean proficiency, and the
dashed line and band show the unadjusted HC3 association and 95% confidence
interval; black crosses identify rooms containing a participant with earlier
room exposure. (C) Adjusted predictions from the primary model, holding team mean
proficiency at its sample mean and averaging over the observed task-order
distribution. The ribbon is a 95% percentile interval from
20,000 seeded
room-level bootstrap samples. Predictions are restricted to observed gap
values.

**Figure 2. Within-room performance by randomized task sequence (N = 29
rooms).** Each thin line joins a room's first and second intended-task scores;
circles indicate grid 4, squares indicate grid 5, and color represents
within-team proficiency SD. Black diamonds and intervals show sequence-specific
means and 95% room-bootstrap intervals.

**Figure 3. Primary-model diagnostics (N = 29 rooms).** Residual-versus-fitted
and normal Q–Q panels assess functional form and residual shape. The influence
panel shows standardized residuals against leverage, with point area
proportional to Cook's distance and labels on the most influential/high-leverage
rooms. The added-variable panel shows the conditional proficiency-SD
association after residualizing both performance and SD on team mean
proficiency and task order.

## Diagnostics

- Maximum Cook's distance: 0.230
  (BHChOhKLd); this exceeds the descriptive 4/N
  threshold of 0.138.
- Maximum leverage: 0.356
  (w0hvdqHSM); this exceeds the descriptive 2p/N
  threshold of 0.276.
- Leave-one-room-out gap estimates ranged from
  -12.8 to
  26.8 points; every interval
  included zero.
- Residual Shapiro-Wilk p: 0.817
- Breusch-Pagan p: 0.151

The influence and leverage flags require disclosure, even though leave-one-out
results do not change the conclusion. HC3 and bootstrap intervals remain
primary because assumption tests have low power with 29 rooms.

## Reproduction

From the repository root:

```bash
python3 -m pip install -r requirements-proficiency-gap.txt
python3 scripts/analyze_proficiency_gap.py --exclude-room JM7dHcNmL --overwrite
```

`run_metadata.json` records the random seed, package versions, and SHA-256 hash
of every input. The script reads but never writes the source data files.
