# Retained-Room PLAYER Action Extraction

## Summary

- Extracted **76,049** exact `actionType == "PLAYER"` events.
- Included actions: `pickup`, `drop`, `cooking_start`, `cooking_cancel`, `deliver`.
- The requested spelling `deliever` has **0** matching
  retained-room PLAYER records; the stored action `deliver` is used without
  renaming it.
- Primary grids 4/5 contribute **71,759** rows:
  **71,736** inside `[task_start, task_end)` and
  **23** at or after the task boundary.
- Practice grid 6 contributes **4,290** rows.
- **501** blank-session events use the roster-constrained
  room/preset fallback; **0** events remain unresolved.

| Cohort | Valid rooms | Roster participants | Events |
| --- | --- | --- | --- |
| 0717 | 29 | 116 | 39237 |
| 0723 | 28 | 112 | 36812 |

## Counts by Action

| Cohort | Action | Rows |
| --- | --- | --- |
| 0717 | `pickup` | 22844 |
| 0717 | `drop` | 6392 |
| 0717 | `cooking_start` | 6635 |
| 0717 | `cooking_cancel` | 284 |
| 0717 | `deliver` | 3082 |
| 0723 | `pickup` | 21195 |
| 0723 | `drop` | 6180 |
| 0723 | `cooking_start` | 6339 |
| 0723 | `cooking_cancel` | 217 |
| 0723 | `deliver` | 2881 |

## Grid and Task-Window Scope

| Cohort | Primary inside | Primary outside | Practice | Unknown grid |
| --- | --- | --- | --- | --- |
| 0717 | 36942 | 10 | 2285 | 0 |
| 0723 | 34794 | 13 | 2005 | 0 |

Primary task membership uses the half-open interval
`task_start <= time < task_end`. Boundary/post-end records remain in
`player_actions.csv` and are marked `inPrimaryTaskWindow=false`.

## Participant Attribution

| Cohort | Room/session | Roster room/preset fallback | Unresolved |
| --- | --- | --- | --- |
| 0717 | 38953 | 284 | 0 |
| 0723 | 36595 | 217 | 0 |

Nonempty sessions are joined to `actual_players_by_room.csv` using
`(roomId, sessionId)`. Blank sessions use `(roomId, presetId)` only after the
preset has been linked through a canonical roster session. Non-roster sessions
cannot establish or override that mapping.

## Payload Shape

| Cohort | Pickup payload variant | Rows |
| --- | --- | --- |
| 0717 | `pickup` with `picked`/`from`/`hand` | 18859 |
| 0717 | `pickup` with `item`/`to`/`hand` | 3985 |
| 0723 | `pickup` with `picked`/`from`/`hand` | 17746 |
| 0723 | `pickup` with `item`/`to`/`hand` | 3449 |

- `pickup` contains either `picked`/`from`/`hand` or
  `item`/`to`/`hand`.
- `drop` contains `item`/`to`/`hand`.
- `cooking_start` and `cooking_cancel` contain `station`/`recipe`.
- `deliver` contains `delivering`/`to`.
- Common player/grid values are scalar columns. Nested values are compact JSON,
  and `dataJson` plus `playerJson` retain the complete nested source payloads.
- `TASK/order_deliver` records and their order outcome/score fields are
  intentionally excluded.

## Sources and Validity Rules

- **0717 JSON:** `datafiles/participant_exports0717final/final0717main_cleanedup.json`
- **0717 validity rule:** retained 30-room proficiency mapping minus canonical room JM7dHcNmL.
- **0717 mapping:** `datafiles/participant_exports0717final/retained_30_room_proficiency_mapping.csv`
- **0717 roster:** `datafiles/participant_exports0717final/actual_players_by_room.csv`
- **0717 task windows:** `datafiles/participant_exports0717final/task_events.csv`
- **0723 JSON:** `datafiles/participant_exports0723final/final0723main_cleanedup.json`
- **0723 validity rule:** audited retained 28-room mapping (57 exported rooms minus 29 hard-invalid rooms).
- **0723 mapping:** `outputs/participant_exports0723_validation/proficiency_mapping/retained_28_room_proficiency_mapping.csv`
- **0723 roster:** `datafiles/participant_exports0723final/actual_players_by_room.csv`
- **0723 task windows:** `datafiles/participant_exports0723final/task_events.csv`
