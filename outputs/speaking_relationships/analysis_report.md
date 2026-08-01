# Speaking-time relationships analysis

## Bottom line

This exploratory analysis did **not detect a clear association** for any of
the three questions after respecting the four-person team structure and the
five-trait personality family:

- A 10-point higher screening proficiency score relative to teammates was
  associated with 2.03
  percentage points of main-task speaking share (room-clustered 95% CI
  [-1.30,
  5.37]; CR1
  p = 0.222; wild-cluster
  p = 0.228).
- A 0.10 higher speaking-time evenness score was associated with
  -11.3 task-score points after
  controlling grid, task position, and randomized order (room-clustered 95%
  CI [-39.1,
  16.5]; CR1 p =
  0.412; wild-cluster p =
  0.446).
- None of the five TIPI-compatible personality associations with speaking
  share passed Benjamini-Hochberg correction. The smallest corrected primary
  p-value was 0.534.

These are associations, not causal effects. Speaking and task performance were
measured during the same task, and transcript-retention quality can affect the
observed speech distribution.

## Data and analysis units

- Rooms: 29; `JM7dHcNmL` is excluded.
- Participants: 116 unique people, four per room.
- Main participant scope: grids 4 and 5. Grid 6 is the shorter practice task
  and appears only in a labeled sensitivity outcome.
- Team-performance scope: 58 room-grid rows (29 rooms by
  grids 4 and 5), each joined one-to-one to its task score.
- Final speaking source: the sparse-reviewed 29-room summary. Durations are
  speaker-seconds summed over retained utterances; simultaneous speech by two
  players contributes to both players.

The participant share is a ratio of sums:

`sum(player grid-4/5 seconds) / sum(room grid-4/5 speaker-seconds)`.

It is not an average of the two grid-specific ratios. It is undefined in
loWORb3JY, m5GY9IZQ_, whose main-task room totals are zero.
Zero participant duration is retained as a measurement value: 43
of 116 participants have no retained task-related speech
over grids 4 and 5. This must not be described as confirmed silence.

## How many room-grids have how many people talking?

An active speaker has positive retained duration in that room-grid.

| Grid | 0 active | 1 active | 2 active | 3 active | 4 active |
|---:|---:|---:|---:|---:|---:|
| 4 | 3 | 6 | 10 | 7 | 3 |
| 5 | 2 | 6 | 5 | 10 | 6 |

All four roster positions remain in the entropy denominator even when a player
has zero retained duration.

## 1. Individual proficiency and speaking

The primary room-fixed-effect model asks whether the relatively more
proficient player in a team has a larger fraction of that team's speech. The
effect is 2.03 percentage
points per 10 proficiency points. Its wild-cluster 95% interval is
[-1.39,
5.50].
The marginal Spearman correlation is rho =
0.090 with a room-bootstrap 95%
interval [-0.138,
0.311].
The within-room label-permutation sensitivity gives p =
0.179; it additionally
assumes participant-level exchangeability within rooms and is not the primary
inferential test.

Using absolute duration instead gives 3.92
speaker-seconds per 10 proficiency points (95% CI
[-5.20,
13.05]). The raw, log1p,
any-speech, practice-inclusive, prior-exposure, repeated-screening, and
recording-quality sensitivities are in `model_coefficients.csv`.

The screening score is an observed individual grid-3 game score, not a
questionnaire or a documented 0-100 scale. In this sample it ranges from 0 to
90 in 10-point increments and has many zeros.

## 2. Speaking-time evenness and team performance

Evenness is fixed-team normalized Shannon entropy:

`E = -sum(p_i * ln(p_i)) / ln(4)`.

Equal four-way speech has E = 1, one retained speaker has E = 0, and an
all-zero room-grid is undefined. There are 53 defined rows
from 27 rooms and
5 undefined rows: VR0MaNxeI grid 4, loWORb3JY grid 4, loWORb3JY grid 5, m5GY9IZQ_ grid 4, m5GY9IZQ_ grid 5.

The unadjusted pooled Spearman correlation is rho =
-0.168, but raw pooled scores are
not directly comparable because grid 4 scores are higher on average than grid
5 scores. The adjusted primary estimate is therefore the model reported above.
The paired within-room change sensitivity (26
complete rooms) estimates -7.5
score-difference points per 0.10 evenness difference (95% CI
[-27.7,
12.7]).

Evenness is strongly coupled to participation breadth: its correlation with
active-speaker count is r = 0.855,
and its correlation with total retained speaker-seconds is r =
0.494. Restricting active-speaker
counts, excluding recording-quality rooms, standardizing score within grid,
and adjusting team proficiency are reported as sensitivities. Adding log total
speech changes the estimate to -0.2
points per 0.10 (95% CI [-29.2,
28.7]); this is a
measurement-specificity check, not the primary model, because total speech is
concurrent and mechanically related to retained participation.

The five undefined-evenness rows have a mean score of
960.0, versus
773.0 among defined rows. With only five
missing rows from three rooms, this is a warning about nonrandom transcript
missingness, not a stable effect estimate.

## 3. Personality and speaking

The ten exported item names are scored using the official
[TIPI scoring rules](https://gosling.psy.utexas.edu/scales-weve-developed/ten-item-personality-measure-tipi/): one positively keyed item averaged
with `8 - reverse-keyed item`. The repository does not contain the deployed
prompt or 1-7 anchor text, so the measures are labeled **TIPI-compatible**
rather than definitively identified as TIPI. Emotional stability is retained
in that direction; it is not relabeled neuroticism.

Personality is available for 114/116
participants. Missing records are 69f4bd41fdd4e2b54e234185 (Rh5h4ERlv), 699e2aa021e311012d42674a (bi3Dh_h1d) and are not
imputed. 27 rooms have all four records. The primary
models use 106 participants with a defined original
four-person share; dropping a missing personality record does not renormalize
the other players' shares.

| Trait | Share change (percentage points / 1 scale point) | CR1 95% CI | Wild-cluster p | BH q |
|---|---:|---:|---:|---:|
| Extraversion | 1.97 | [-3.50, 7.45] | 0.496 | 0.661 |
| Agreeableness | 5.09 | [-2.58, 12.76] | 0.214 | 0.534 |
| Conscientiousness | -0.88 | [-8.11, 6.35] | 0.819 | 0.819 |
| Emotional stability | -3.39 | [-8.79, 2.02] | 0.211 | 0.534 |
| Openness | 2.47 | [-5.24, 10.18] | 0.528 | 0.661 |

Agreeableness has a positive uncorrected association in the secondary raw-
seconds model (17.0 seconds
per scale point; p = 0.027), but
it does not survive five-trait correction (q =
0.134) and is not
replicated by the primary share outcome. It should be treated as an
exploratory signal only.

## Inference and limitations

- Participant models absorb room effects. CR1 standard errors use room
  clusters and t(G-1) reference distributions; the primary models additionally
  use 9,999 seeded Rademacher wild-cluster draws. Participant primary
  p-values also shuffle the predictor within each room's observed participant
  block.
- Marginal correlation IID p-values in `correlations.csv` are explicitly
  descriptive only. Their intervals resample complete rooms, not individual
  rows.
- Personality primary inference applies Benjamini-Hochberg correction across
  the five prespecified wild-cluster p-values. Within-room label permutations
  are included only as assumption-dependent sensitivities because
  participant-level exchangeability is not guaranteed for observational
  proficiency or personality. These very short two-item scales have limited
  precision, and the sample is modest.
- All-zero room-grids are retained in `room_grid_analytic_data.csv` with scores
  and an undefined entropy field. They are never imputed as E = 0.
- Manual transcript review removed background media, side conversation,
  hallucinations, and uncertain sparse phrases. Quality sensitivities cannot
  establish what a zero-duration recording would have contained.
- Speaking behavior and performance are simultaneous. Reverse direction and
  unmeasured task behavior remain possible.

## Reproduction

From the repository root:

```bash
python3 -m pip install -r requirements-speaking-relationships.txt
python3 scripts/analyze_speaking_relationships.py --overwrite
```

`run_metadata.json` records seed 20260722, package versions, analysis decisions,
and SHA-256 hashes of every input. The script never writes raw data.
