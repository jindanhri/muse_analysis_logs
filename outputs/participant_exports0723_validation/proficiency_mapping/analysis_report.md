# Retained-room proficiency mapping audit

## Result

- Retained rooms: **28**
- Player assignments: **112**
- Unique retained participants: **112**
- Order 1 rooms: **15**
- Order 2 rooms: **13**
- Missing screening mappings: **0**
- Selected screening attempts shorter than 120 s:
  **0**
- Participants with multiple screening score rows: **5**
- Retained rooms containing those participants: **4**

Every retained room has exactly four unique participants, and no participant
appears in more than one retained room.

## Selection rule

For each participant-room assignment, proficiency is the score from the latest
Grid-3 screening record whose timestamp is less than or equal to that room's
`taskStartTime`. All 112 selected attempts are full-duration
screening attempts. Five participants have multiple exported attempts; the
timestamp rule resolves all five without a tie or missing value.

## Individual-score distribution

0: 34, 10: 15, 20: 20, 30: 4, 40: 5, 50: 15, 60: 9, 80: 1, 90: 9

These are descriptive counts across the 112 retained
participants, not independent room-level observations.

## Outputs

- `retained_28_room_proficiency_mapping.csv`: one row per room, with four
  participant IDs, individual scores, task order, and team composition metrics.
- `participant_proficiency_mapping_long.csv`: one row per participant-room
  assignment, including the selected attempt and every candidate attempt.

## Reproduction

```bash
python3 scripts/build_retained_proficiency_mapping.py --overwrite
```

The script reads but never writes the source exports.
