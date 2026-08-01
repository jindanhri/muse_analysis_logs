# Participant export validation: 2026-07-23 batch

## Scope and definitions

This read-only audit covers all **57 rooms** in
`datafiles/participant_exports0723final`.

- **Strictly complete:** exact sequence `6,9,5,8,4` or `6,9,4,8,5`, with one
  task start, task end, and score for both intended Grids 4 and 5.
- **Duplicate participant:** the same assigned participant ID appears in more
  than one room roster. This is distinct from duplicate session IDs and
  repeated screening attempts.
- **Movement coverage:** assigned roster IDs are matched to movement rows,
  both by participant ID and by exact participant-session pair.

`grid_order_summary_main.csv`, `task_events.csv`, and
`game_scores_main.csv` agree for every room. There are no duplicate room-grid
scores or task actions, and every score timestamp matches its task end.

## Room completion

- Complete: **34**
- Incomplete: **23**

All incomplete room IDs:

`4VoL74y6-`, `782GMCzui`, `7F4470y25`, `7Vfpw46I4`, `7tB81r1Wh`, `8j8op72Vf`, `DoWnxpDML`, `GRAfzQctN`, `IlXzAuJFb`, `P2eh4H8PU`, `PRbPe1AFP`, `Rl-Bwmu24`, `TBX9CsOBp`, `aA4OBkGPd`, `aOC9KUTyk`, `arBoV2Mrt`, `cLPcORgfo`, `mrdeZ1ud2`, `qdTsXg66p`, `uPrcyE5Rw`, `xhuT_LR1u`, `yXqk2Ibg9`, `zwqFeijAq`

Breakdown:

- Stopped after Grid 6; missing both intended grids
  (9):
  `7F4470y25`, `7Vfpw46I4`, `7tB81r1Wh`, `8j8op72Vf`, `DoWnxpDML`, `P2eh4H8PU`, `arBoV2Mrt`, `qdTsXg66p`, `zwqFeijAq`
- Completed Grid 4; missing Grid 5
  (6):
  `4VoL74y6-`, `IlXzAuJFb`, `PRbPe1AFP`, `Rl-Bwmu24`, `cLPcORgfo`, `xhuT_LR1u`
- Completed Grid 5; missing Grid 4
  (6):
  `782GMCzui`, `GRAfzQctN`, `TBX9CsOBp`, `aA4OBkGPd`, `mrdeZ1ud2`, `uPrcyE5Rw`
- Completed Grid 5 and Grid 8; missing Grid 4
  (2):
  `aOC9KUTyk`, `yXqk2Ibg9`

## Duplicate assigned participants

There are **13 participant IDs** reused across
**26 rooms**. There are no duplicated participant IDs
within a room and no session ID reused across rooms.

Affected room IDs:

`4VoL74y6-`, `782GMCzui`, `7Vfpw46I4`, `7tB81r1Wh`, `8j8op72Vf`, `9mIaknYSH`, `EUY4LdDbh`, `EvNOKaSsd`, `GRAfzQctN`, `JpaTzQcRY`, `OKJA_efXH`, `P2eh4H8PU`, `PRbPe1AFP`, `Rl-Bwmu24`, `TBX9CsOBp`, `aA4OBkGPd`, `aOC9KUTyk`, `arBoV2Mrt`, `cLPcORgfo`, `mrdeZ1ud2`, `ncJWJTLYV`, `qdTsXg66p`, `uPrcyE5Rw`, `xhuT_LR1u`, `zIicPnTim`, `zwqFeijAq`

Among these, 19 are incomplete and
7 completed both intended tasks. The complete
affected rooms are:

`9mIaknYSH`, `EUY4LdDbh`, `EvNOKaSsd`, `JpaTzQcRY`, `OKJA_efXH`, `ncJWJTLYV`, `zIicPnTim`

Chronological room histories:

- `651c815bcb083c5d64179d49`: `uPrcyE5Rw` → `ncJWJTLYV`
- `657ffdc58fefbad75962587c`: `xhuT_LR1u` → `aOC9KUTyk`
- `6671beaf74f23fc744083c51`: `cLPcORgfo` → `782GMCzui` → `PRbPe1AFP` → `EvNOKaSsd` → `8j8op72Vf`
- `66972894d172f629fc01d988`: `GRAfzQctN` → `cLPcORgfo` → `PRbPe1AFP`
- `67178165518a2c3e62ef65c7`: `zIicPnTim` → `782GMCzui`
- `694555b4beadda60a5901ec0`: `7Vfpw46I4` → `9mIaknYSH`
- `6985f695cd4159a4711ab0a5`: `qdTsXg66p` → `arBoV2Mrt`
- `69a4d7d9d85fe174f64a1b80`: `aA4OBkGPd` → `JpaTzQcRY`
- `69b7005da077dc0c2bd3bbb0`: `mrdeZ1ud2` → `EUY4LdDbh`
- `69e0569ededba7934837e12a`: `7tB81r1Wh` → `P2eh4H8PU`
- `69e69dad325a04801484dace`: `TBX9CsOBp` → `Rl-Bwmu24` → `4VoL74y6-`
- `69eb5d9fbfddb861d43a0d0f`: `zwqFeijAq` → `OKJA_efXH`
- `6a0ccabeb492695467a7d337`: `Rl-Bwmu24` → `7tB81r1Wh`

Repeated screening attempts are a separate issue:
12 participant IDs
have multiple screening-score rows, including
10
IDs that appear in the main-room roster.

## Rooms with only three of four movement participants

Across **any recorded grid**, exactly 2 rooms have only
three of four assigned participants represented:

`7Vfpw46I4`, `8j8op72Vf`

For completed intended grids:

- Grid 4, exactly 3/4: `4VoL74y6-`
- Grid 5, exactly 3/4: `TBX9CsOBp`, `aA4OBkGPd`, `zIicPnTim`

Detailed missing IDs:

- `4VoL74y6-` (grid4): missing `69e69dad325a04801484dace` / session `728oQwEGs`; complete room = false.
- `7Vfpw46I4` (any_grid): missing `694555b4beadda60a5901ec0` / session `nfRf_Jenm`; complete room = false.
- `8j8op72Vf` (any_grid): missing `6671beaf74f23fc744083c51` / session `SGUlHGOVl`; complete room = false.
- `TBX9CsOBp` (grid5): missing `69e69dad325a04801484dace` / session `OBM-oxawV`; complete room = false.
- `aA4OBkGPd` (grid5): missing `69a4d7d9d85fe174f64a1b80` / session `_zLSpf18k`; complete room = false.
- `zIicPnTim` (grid5): missing `67178165518a2c3e62ef65c7` / session `BKxK6_RD4`; complete room = true.

Only `zIicPnTim` completed both intended grids but had 3/4 movement coverage
on one of them (Grid 5). Participant-ID and exact participant-session matching
give the same result, and no unassigned participant IDs appear in the
movement data.

## Interpretation

The three flags should not be collapsed automatically:

- Incompleteness is a direct exclusion for analyses requiring both Grids 4
  and 5.
- Cross-room participation may represent a retry after an aborted room.
  Whether the later complete room is excluded depends on the policy for prior
  task exposure.
- A missing movement row means no logged position change, not necessarily that
  the person was absent for the whole task. `zIicPnTim` therefore requires
  event/post-survey corroboration before assigning a causal reason.

Mechanically, 27
rooms are complete, contain no participant ID used in another room, and have
4/4 movement coverage on both intended grids. This is a candidate clean set,
not a final exclusion decision.

## Reproducibility

Run from the repository root:

```bash
python3 scripts/audit_participant_exports.py --overwrite
```

See `room_validation_summary.csv` for all flags and
`run_metadata.json` for source hashes.
