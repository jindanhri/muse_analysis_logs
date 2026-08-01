# Post-survey and participation validation audit

## Result

- Rooms in the export: **57**
- Strictly incomplete rooms: **23**
- Complete rooms with sustained pre-terminal SNAP inactivity:
  **5**
- Confirmed baseline invalid rooms: **28**
- New hard-invalid rooms: **1**
- **Primary hard-invalid union: 29 rooms**
- Rooms remaining under the primary rule: **28**
- Expanded protocol-nonparticipation union: **30 rooms**
- Rooms remaining under the expanded rule: **27**

The one new hard-invalid room is `v6AQFq9e1`.

Among the primary-retained rooms, **15** use Order 1
(Grid 5 then Grid 4) and **13** use Order 2
(Grid 4 then Grid 5).

## Decision rule and assumption

The primary rule adds a completed room only when an assigned player stops
moving at least **300 seconds before Grid 4 or 5 ends**
and has no post-survey. This is converging evidence of a later-session
cessation, rather than merely low proficiency or poor task performance.

This threshold was selected during a post-hoc data-quality audit rather than
preregistered. Therefore, rooms with severe inactivity but a completed survey,
or self-reported control difficulty at the screening-score floor, are recorded
as sensitivity flags rather than silently removed from the primary
proficiency-gap analysis.

## Post-survey coverage

Before this review, the 29 baseline-remaining rooms represented
116 assigned player-room cases. A post-survey was present
for **114/116** cases. The two rooms
with one missing response were `fuphCpn-4` and `v6AQFq9e1`; the former had full
movement participation on both intended tasks, while the latter had a
557-second terminal movement gap.

`postsurvey_items.csv` contains participant IDs but no room/session timestamp.
The material candidate participant IDs are unique in the roster, so their room
attribution is unambiguous. Reused participants should be attributed from the
timestamped raw JSON before using their comments for any room-level decision.

## Primary hard-invalid rooms

- `4VoL74y6-`
- `782GMCzui`
- `7F4470y25`
- `7tB81r1Wh`
- `7Vfpw46I4`
- `8j8op72Vf`
- `aA4OBkGPd`
- `aOC9KUTyk`
- `arBoV2Mrt`
- `cLPcORgfo`
- `DoWnxpDML`
- `EvNOKaSsd`
- `GRAfzQctN`
- `IlXzAuJFb`
- `JpaTzQcRY`
- `l8eoDkdBQ`
- `mrdeZ1ud2`
- `P2eh4H8PU`
- `PRbPe1AFP`
- `qdTsXg66p`
- `Rl-Bwmu24`
- `TBX9CsOBp`
- `uPrcyE5Rw`
- `v6AQFq9e1`
- `VPyexjqlD`
- `xhuT_LR1u`
- `yXqk2Ibg9`
- `zIicPnTim`
- `zwqFeijAq`

## Sensitivity/adjudication flags

- `fSD0GoXhr`: one player had a 419.564-second movement gap and a teammate
  reported near-nonparticipation. The affected player scored 0 in screening.
  Add this room only under an explicit protocol-engagement exclusion rule.
- `XBWT3SP6u`: a player reported core-control failure, but the same player
  scored 0 and was nearly nonfunctional during screening. Treat as a technical
  sensitivity exclusion unless inability to use controls was prespecified as
  invalid.
- `T5rgzmUBY`: retain; the participant explicitly considered user error and
  the difficulty is continuous with a screening score of 0.
- Lag reports without objective cessation (`UlrRepXO_`, `1ISDT166k`,
  `OqWzxt3pU`, and `SyI-6emLi`) are retained.

The expanded protocol-engagement set adds `fSD0GoXhr` to the primary set.

## Reproduction

```bash
python3 scripts/audit_postsurvey_room_validity.py --overwrite
```

Raw inputs are read only. Machine-readable evidence and decisions are in this
directory.
