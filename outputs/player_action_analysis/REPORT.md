# Per-player action and item distributions in the two main tasks

## Plain-language findings

The strict Grid-4/Grid-5 task windows contain **71,736**
of the five requested PLAYER actions from **228 retained
players** in 57 rooms. Every player contributes one row for each grid
(456 player-task rows), including explicit zeros for actions they did not
perform.

Across both tasks, a player logged a mean of
**314.6 actions** (median
**322.5**, IQR
208.5–419.0, range
4–674). Logged `pickup` was the dominant
category: **41,850 events**, or
58.3% of
the scoped action rows.

Overall event volume was nearly the same between grids: mean per-player total
was 156.1 on Grid 4 and
158.6 on Grid 5 (mean paired difference
Grid 5−4: 2.5).
The composition changed: Grid 5 had more logged pickups, while drops,
cooking starts, cooking cancels, and deliveries were somewhat lower.

`cooking_cancel` is strongly zero-inflated: **83**
players (36.4%) had no cancellation
across either main task. All 457 cancellation rows had blank source session
IDs and retained the extractor's validated roster/preset attribution; no
analysis row has an unresolved player.

5 player-task rows from 3 players
contained fewer than 10 selected actions. They remain in every table and
plot; no low-activity player was silently excluded.

## Action counts per player across both tasks

| Action | Total events | Mean ± SD | Median [Q1, Q3] | Range | Players with zero |
| --- | --- | --- | --- | --- | --- |
| Logged pickup | 41,850 | 183.6 ± 88.1 | 180.0 [115.5, 241.2] | 3–439 | 0 (0.0%) |
| Drop | 11,688 | 51.3 ± 24.5 | 50.0 [35.0, 67.0] | 1–141 | 0 (0.0%) |
| Cooking start | 12,092 | 53.0 ± 29.0 | 51.0 [34.0, 72.0] | 0–151 | 3 (1.3%) |
| Cooking cancel | 457 | 2.0 ± 2.6 | 1.0 [0.0, 3.0] | 0–14 | 83 (36.4%) |
| Deliver | 5,649 | 24.8 ± 18.5 | 21.0 [12.0, 35.0] | 0–79 | 19 (8.3%) |
| All five actions | 71,736 | 314.6 ± 137.7 | 322.5 [208.5, 419.0] | 4–674 | 0 (0.0%) |

The SD is the sample standard deviation across 228 players. Counts refer only
to the five selected event types, not movement or every possible gameplay
event.

## Grid-specific distributions

| Action | Grid 4 mean / median | Grid 5 mean / median | Mean paired Grid 5−4 | Players higher / equal / lower on Grid 5 |
| --- | --- | --- | --- | --- |
| Logged pickup | 85.2 / 84.5 | 98.4 / 95.5 | 13.2 | 132 / 4 / 92 |
| Drop | 27.8 / 27.0 | 23.5 / 23.0 | -4.3 | 77 / 11 / 140 |
| Cooking start | 28.8 / 27.0 | 24.3 / 23.0 | -4.5 | 76 / 13 / 139 |
| Cooking cancel | 1.2 / 0.0 | 0.9 / 0.0 | -0.3 | 53 / 101 / 74 |
| Deliver | 13.2 / 11.0 | 11.6 / 10.0 | -1.6 | 84 / 30 / 114 |
| All five actions | 156.1 / 159.5 | 158.6 / 161.0 | 2.5 | 113 / 3 / 112 |

Grid labels are task layouts, not chronological positions: their order was
counterbalanced across rooms. Main-task windows lasted
587.0–606.2 seconds, so raw event counts are
reasonably comparable; `player_action_counts_by_task.csv` also includes task
duration and total actions per minute.

## Cohort check

| Cohort | Players | Mean total | Median total | Range |
| --- | --- | --- | --- | --- |
| 0717 | 116 | 318.5 | 326.5 | 4–610 |
| 0723 | 112 | 310.7 | 317.0 | 6–674 |

The two batches have similar descriptive distributions. These are descriptive
comparisons; no causal or inferential claim is being made.

## What items were moved

The raw `pickup` label contains two distinct payload semantics. Of
41,850 logged pickup events, true source pickups and tabletop
set-downs are separated below. The latter have `item/to`, a tabletop
destination, and an exact hand-state decrease, so they should not be described
as items picked up. Station drops are the raw `drop` events.

| Derived item operation | Events | Item units | Players involved |
| --- | --- | --- | --- |
| Pick up from source | 34,552 | 34,954 | 228 |
| Set down on tabletop (logged as pickup) | 7,298 | 7,713 | 216 |
| Drop into station | 11,688 | 11,688 | 228 |

There were **817 additional item units beyond pickup-event
count** because 816 pickup-labeled events moved bundles (815 doubles and one
triple). No drop event moved more than one item. Per-item totals therefore use
**item units**, not action-event rows.

| Derived operation | Item | Units | Players with item | Per-player median [Q1, Q3] |
| --- | --- | --- | --- | --- |
| Pick up from source | plate | 9,091 | 224 (98.2%) | 36.5 [21.0, 53.0] |
| Pick up from source | onion | 8,598 | 225 (98.7%) | 35.0 [13.0, 54.0] |
| Pick up from source | onion sliced | 5,898 | 205 (89.9%) | 23.0 [7.0, 41.0] |
| Pick up from source | steak | 5,233 | 218 (95.6%) | 18.0 [7.8, 32.2] |
| Pick up from source | steak cooked | 4,075 | 202 (88.6%) | 12.0 [3.0, 25.2] |
| Pick up from source | soup | 2,059 | 184 (80.7%) | 6.0 [1.0, 14.2] |
| Set down on tabletop (logged as pickup) | plate | 3,241 | 212 (93.0%) | 10.0 [3.8, 20.0] |
| Set down on tabletop (logged as pickup) | onion | 2,710 | 172 (75.4%) | 6.0 [1.0, 15.2] |
| Set down on tabletop (logged as pickup) | steak | 1,183 | 145 (63.6%) | 2.0 [0.0, 7.2] |
| Set down on tabletop (logged as pickup) | soup | 241 | 60 (26.3%) | 0.0 [0.0, 1.0] |
| Set down on tabletop (logged as pickup) | steak cooked | 174 | 53 (23.2%) | 0.0 [0.0, 0.0] |
| Set down on tabletop (logged as pickup) | onion sliced | 164 | 66 (28.9%) | 0.0 [0.0, 1.0] |
| Drop into station | onion | 5,809 | 219 (96.1%) | 23.0 [9.0, 38.2] |
| Drop into station | steak | 4,015 | 216 (94.7%) | 13.0 [5.0, 27.0] |
| Drop into station | onion sliced | 1,864 | 184 (80.7%) | 6.0 [1.0, 14.0] |

True pickups came from spawners, cooking stations, and tabletops. Every
pickup-labeled set-down went to a tabletop. Station drops map cleanly:
onion→chopping board, steak→frying pan, and sliced onion→stove. All 53,538
scoped pickup/drop payloads had valid item IDs/names and hand-state deltas.

## Figures

![Per-player action distributions across both tasks](figures/fig_01_action_distributions_two_tasks.png)

![Per-player action distributions by grid](figures/fig_02_action_distributions_by_grid.png)

![Item units by semantic operation](figures/fig_03_item_units_by_operation.png)

![Per-player item distributions](figures/fig_04_item_distributions_per_player.png)

PNG and vector PDF versions are provided for every figure.

## Scope and output files

- Source: `outputs/player_action_extraction/player_actions.csv`.
- Included: `isPrimaryTaskGrid=true` and
  `inPrimaryTaskWindow=true`, corresponding to `[task_start, task_end)` on
  Grid 4 and Grid 5.
- Excluded: practice Grid 6 and the 23 main-grid records at/after task end.
- `player_action_counts_by_task.csv`: 456 zero-filled player-grid rows.
- `player_action_counts_two_tasks.csv`: 228 player totals across both grids.
- `action_distribution_statistics.csv`: combined and cohort-specific
  distribution summaries.
- `action_grid_comparison.csv`: paired Grid-4/Grid-5 descriptive differences.
- `player_item_counts_by_task.csv`: zero-filled per-player item counts.
- `item_distribution_statistics.csv`: zero-inclusive item distributions.
- `item_transfer_context_counts.csv`: source/destination item totals.
