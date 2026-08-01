# Does the top speaker have the highest proficiency?

## Answer

There is a **weak positive tendency, but not clear statistical evidence**.
Across the 27 rooms with positive retained speech in grids 4
and 5, the unique top-duration speaker was also in the room's
highest-proficiency set in
11/27 rooms
(40.7%; Wilson 95% CI
[24.5,
59.3]).

Because proficiency is tied for the maximum in 4 rooms, the
correct within-room chance expectation is
28.7%, not 25%.
That is 7.75 expected matches versus
11 observed. The directional
tie-adjusted exact test gives p =
0.118; the probability-ordered
two-sided p-value is
0.191.

The result therefore suggests that the most proficient participant may be
somewhat more likely to dominate speaking time, but the sample does not
distinguish that tendency clearly from chance.

## Sample and definitions

- `JM7dHcNmL` is absent from the canonical input.
- Primary speaking amount: each participant's summed exact speaker-seconds
  over main-task grids 4 and 5.
- There are 2 rooms with no positive retained speech
  (loWORb3JY, m5GY9IZQ_); they are undefined and excluded, not
  treated as four tied top speakers.
- All 27 analyzable rooms have one unique
  top-duration speaker.
- The highest proficiency is unique in
  23 rooms and tied in
  4 rooms (2-player tie in 4 rooms). A tied-highest participant
  counts as highest.
- When restricting to unique proficiency maxima, the top speaker is highest in
  8/23
  rooms (34.8%; one-sided
  exact binomial p =
  0.196).

## Step 1: simple rank analyses

The simplest participant-level Spearman correlation between proficiency and
raw main-task speaking duration is rho =
0.026 (naive p =
0.786). Raw seconds
are not directly comparable when rooms have different total speaking time.
Using each participant's room-normalized speaking share gives rho =
0.090 (naive p =
0.356). Both p-values are
descriptive only because four participants share each room.

Ranking all four participants within each room gives a stratified midrank
correlation of rho = 0.092. Its
room-preserving permutation p-value is
0.415, with a room-bootstrap
95% interval
[-0.162,
0.337]. The equal-room mean of the
27 room-specific Spearman correlations is
0.097.

The top speaker's proficiency position was:

- highest: 11 rooms;
- second: 6 rooms;
- third: 7 rooms;
- fourth: 3 rooms.

These rank summaries are positive but small and uncertain.

## Step 2: within-room conditional choice model

The conditional logit treats each room as a four-way choice: which participant
became the top speaker? Room intercepts cancel from the conditional likelihood.
For every 10-point higher proficiency score, the odds of being the room's top
speaker are multiplied by
1.132
(profile 95% CI
[0.973,
1.320];
likelihood-ratio p =
0.107).
An exact within-room score randomization gives two-sided p =
0.104.

Replacing numeric proficiency with a direct “belongs to the highest-
proficiency set” indicator gives an odds ratio of
1.74
(profile 95% CI
[0.78,
3.78];
p = 0.173).
Both models point in the same positive direction, but both intervals include
no association.

With only 27 winner events, more highly parameterized models would overfit and
are not warranted.

## Sensitivities

| Scope | Match rate | Tie-adjusted chance | Exact one-sided p | Conditional OR per +10 [95% CI] |
|---|---:|---:|---:|---:|
| both grid totals positive | 10/26 (38.5%) | 28.8% | 0.186 | 1.11 [0.95, 1.30] |
| grid4 duration | 11/26 (42.3%) | 28.8% | 0.095 | 1.14 [0.98, 1.34] |
| grid5 duration | 9/27 (33.3%) | 28.7% | 0.363 | 1.09 [0.94, 1.27] |
| all tasks including practice | 11/28 (39.3%) | 28.6% | 0.143 | 1.12 [0.97, 1.30] |
| exclude repeated screener rooms | 9/24 (37.5%) | 28.1% | 0.206 | 1.09 [0.92, 1.28] |
| exclude prior exposure rooms | 9/24 (37.5%) | 28.1% | 0.206 | 1.12 [0.96, 1.31] |
| exclude whole recording exclusion rooms | 8/18 (44.4%) | 29.2% | 0.118 | 1.12 [0.91, 1.38] |
| exclude sparse all remove rooms | 8/19 (42.1%) | 30.3% | 0.183 | 1.07 [0.89, 1.28] |

Using utterance count rather than speaking duration produces the same aggregate
11/27 match result. Grid 4 alone is closest to the
conventional threshold, but it is a secondary scope and grid 5 is notably
weaker; the pattern is not robustly significant.

## Limitations

- “Zero retained speech” can reflect transcript review, background-media
  removal, sparse ASR, or genuine low speech. It is not confirmed silence.
- The top speaker is a noisy winner-take-all summary; small duration changes
  can change the label. `scope_room_comparisons.csv` includes the top-versus-
  second duration margin for audit.
- The exact concordance and score tests assume that participant labels are
  exchangeable within a room under the null. Proficiency was observed rather
  than experimentally manipulated.
- This is an associational analysis and does not show that proficiency causes
  speaking dominance.

## Reproduction

```bash
python3 -m pip install -r requirements-speaking-relationships.txt
python3 scripts/analyze_top_speaker_proficiency.py --overwrite
```

The run uses 99,999 seeded room-level permutations/bootstraps
(seed 20260723). `run_metadata.json` records the input hash and output hashes.
The script never modifies source data.
