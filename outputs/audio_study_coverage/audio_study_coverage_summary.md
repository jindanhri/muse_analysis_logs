# Participant audio coverage of main-study task windows

## Result

- **156/228 recordings fully cover the room study interval.**
- 72 do not cover at least one boundary; 28 leave more than 10 seconds of the observed study window uncovered.
- 57 recordings are shorter than their study window; 19 are shorter by more than 10 seconds.
- 15 recordings are at least as long as the study window but still fail interval coverage because their timestamps are shifted away from a boundary.
- Boundary detail: 51 start late, 29 end early, and 8 do both.

`coverage_gap_gt_10s` is the primary interval mark. `duration_shortfall_gt_10s` separately implements the literal recording-length comparison, so the two interpretations are both explicit.

## Mapping and data audit

- Task windows: 57 roster rooms; 40 have all five task pairs and 17 contain a partial observed task sequence.
- Participant roster: 228 player slots with 228 unique publisher identities and 213 unique participant IDs; 228 matched raw egress records one-to-one.
- Mapped egress statuses: EGRESS_COMPLETE=228.
- Raw JSON egress inventory: 243 records; 15 non-roster records were excluded by the room-and-identity join.
- Excluded-record breakdown: identity_not_in_actual_room_roster=9, room_not_in_actual_players=6; 3 have invalid/unfinished file timing.
- Raw egress statuses: EGRESS_ACTIVE=3, EGRESS_COMPLETE=240.
- Source files: `datafiles/participant_exports0717final/task_events.csv`, `datafiles/participant_exports0717final/actual_players_by_room.csv`, and `datafiles/participant_exports0717final/final0717main_cleanedup.json`.

The definitive join is `(studyId, roomId, playerNSessionId)` from the roster to `(studyId, roomId, result.participant.identity)` in the egress JSON. Participant ID alone is not used because the same person can appear in multiple room slots.

## Method

For each room:

```text
study_start = min(task_events.timestamp where action == task_start)
study_end   = max(task_events.timestamp where action == task_end)
covers      = file.startedAt <= study_start AND file.endedAt >= study_end
```

Task timestamps are Unix milliseconds. Egress file timestamps and durations are nanoseconds and are compared as integers. Coverage uses `result.file.startedAt` and `result.file.endedAt`, not the broader result-level egress timestamps.
This is a metadata interval audit; it does not decode or byte-probe the MP4 media.

## Marked participant recordings (>10 s uncovered)

| Room | Slot | Participant | Identity | Coverage gap (s) | Duration shortfall (s) | Length >10 s short? |
|---|---:|---|---|---:|---:|:---:|
| wuREFd_Bs | 4 | 6a1629cc5dcd6ea2c000c9af | gs3fbSHfa | 602.157442183 | 602.157442183 | yes |
| uf_OfFavA | 1 | 66ce5adac1cd4b6037be4a63 | NfYezgx-3 | 577.349334750 | 164.742635104 | yes |
| ZKa0FDyoc | 1 | 6a122a5bce5ec1225ee62078 | 7AbhpUHhi | 573.804384085 | 531.162638091 | yes |
| eiymUXJcm | 3 | 69f214ccdbede46bb3b8373c | CaTg0UsU3 | 492.090437151 | 462.687634801 | yes |
| B60hGiY-j | 4 | 69f214ccdbede46bb3b8373c | egiN72PFL | 474.949301848 | 474.949301848 | yes |
| p3Gc09d8V | 4 | 69e35b8f30bd73090e0beee2 | RPKgWCamc | 426.141782764 | 426.141782764 | yes |
| 8cfsGZjZQ | 3 | 6a0dfefeb75ae8ac09c192c6 | 8chfiI5Zc | 372.587645956 | 358.665098191 | yes |
| Ioql-sd6g | 3 | 5c90094e71f3100016181ea9 | Po2y7PlMW | 366.321293876 | 299.590146812 | yes |
| CnaITvZaG | 3 | 6554d04c73158a94d70192dd | gpwXPlwzq | 331.549838762 | 227.026012310 | yes |
| YBOA36lqU | 2 | 691cbec52d83a21a7b5e3ede | SJTq64e9O | 324.626710220 | 248.556870820 | yes |
| _klXLwvc8 | 3 | 6a0e4042a44c36bffb75affb | miB0gvOaZ | 323.020245895 | 277.261464861 | yes |
| V8c_2gR-v | 1 | 6a122a5bce5ec1225ee62078 | fpo63lI-y | 308.732842717 | 23.306601948 | yes |
| vCCsDDjIm | 1 | 69c45e1ec41a12dde0aac876 | HPu3uf_lw | 290.714910184 | 213.075834838 | yes |
| zAHgECo9p | 3 | 696048693feb325fab7a29e0 | WFLa3zHzY | 253.340925394 | 0.000000000 | no |
| q71XEgIJy | 4 | 69fba40ba106ac9512a7c0ef | a_THKoVS3 | 201.949726628 | 201.949726628 | yes |
| JM7dHcNmL | 1 | 66d1c42ba50bf1d30bf11fad | IMH4a3iIk | 125.412996152 | 0.000000000 | no |
| OCXFfZmfq | 4 | 69fba1d76bc977f982998a3a | geenUHdVg | 122.869706917 | 122.869706917 | yes |
| 17OICszKD | 3 | 6a122a5bce5ec1225ee62078 | 5OuW14Feb | 119.283394608 | 81.250382491 | yes |
| JqL57RS4R | 4 | 6a1629cc5dcd6ea2c000c9af | Xbs5J7p56 | 110.101418166 | 110.101418166 | yes |
| 1Rqd9UEsE | 4 | 6a1629cc5dcd6ea2c000c9af | 2kR3kXVdC | 108.406729681 | 108.406729681 | yes |
| X9x4_2Hqj | 1 | 67d97337faf4d981fef4baed | EokyCkASb | 82.000839194 | 0.000000000 | no |
| L9ZgT6kA- | 3 | 6a1b21ad162348890ae2af23 | 9xS6eeyXh | 76.306816648 | 0.000000000 | no |
| 5ilYTOMeS | 1 | 69ea7367c2fff52ec22449cd | c-n_JTHjq | 63.228886060 | 0.000000000 | no |
| GDWKII-Lc | 3 | 69655d39c2e8ae2668dfef24 | QWdOVNt_h | 52.808342596 | 0.000000000 | no |
| d7tVfIbsX | 1 | 69cd93bad008552cebc34a1a | xmBt4F7nw | 50.545170421 | 0.000000000 | no |
| YBOA36lqU | 1 | 69fa0291a0c053d47c3a11d1 | MCKwr8_Ya | 48.611996154 | 0.000000000 | no |
| 17OICszKD | 4 | 6a062d27a86663639d44d63a | -qT4720JX | 47.978087039 | 47.978087039 | yes |
| uinXhjMH0 | 1 | 6a04d929abb393f259fc444d | eiZs8hg3m | 27.981833709 | 0.000000000 | no |

## Output files

- `participant_audio_study_coverage.csv`: one row per rostered participant, including both coverage and length flags plus a plain-language note.
- `room_study_windows.csv`: the 57 derived room study windows and task counts.
- `non_roster_egress_recordings.csv`: raw egress records excluded because they are not in the actual-player roster.
