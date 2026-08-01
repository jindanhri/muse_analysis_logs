# Data asset inventory: 0717 and 0723

**Inventory date:** July 31, 2026  
**Purpose:** identify what data exist, where they are stored, how processed they are, and which files should be used for future work.

## 1. Data layers

The repository contains several kinds of files that should not be treated as interchangeable.

| Layer | Meaning | Typical examples |
|---|---|---|
| **Raw source** | Original export or media as received; preserve unchanged | DynamoDB-wrapped JSON, MP4, LiveKit egress JSON |
| **Normalized/processed** | Source information converted, filtered, aligned, reviewed, or visualized | Unwrapped JSON, actual-participant screening subset, aligned transcripts, review ledgers, heatmaps |
| **Direct extract** | A focused table extracted from the normalized source, usually still covering the full export | Rosters, scores, task events, movement, post-survey items |
| **Canonical analysis-ready** | A validated cohort-restricted or feature-engineered dataset suitable for a stated analysis | 28-room mapping, final cleaned transcripts, speaking summaries, combined team/action/SED data |
| **Analysis result** | Model coefficient, statistical test, descriptive summary, figure, or report | Model tables, thematic counts, figures, Markdown reports |
| **Experimental/diagnostic** | Useful for validation or development but not the production analytic source | VibeVoice comparison, coverage audit, intermediate transcript versions |

The recommended flow is:

```text
RAW SOURCE
    ↓ preserve unchanged
NORMALIZED / PROCESSED
    ↓ modality-specific extraction
DIRECT EXTRACT
    ↓ validity rules and cohort matching
CANONICAL ANALYSIS-READY DATA
    ↓ analysis scripts
RESULT TABLES, FIGURES, AND REPORTS
```

## 2. Canonical scope

| Scope | 0717 | 0723 | Combined |
|---|---:|---:|---:|
| Target-task rooms in full roster | 57 | 57 | 114 dataset-room records |
| Final valid rooms | 29 | 28 | 57 |
| Final participants | 116 | 112 | 228 |
| Final post-survey respondents | 116 | 111 | 227 |
| Final cleaned WhisperX rows | 3,170 | 3,115 | 6,285 |
| Strict Grid-4/Grid-5 movement rows | 226,645 | 216,127 | 442,772 |
| Strict Grid-4/Grid-5 action rows | 36,942 | 34,794 | 71,736 |

“57 rooms” refers to rooms in each target-task roster. The 0723 main JSON contains 61 distinct room identifiers, but four never produced a target-task period.

## 3. Folder map

```text
datafiles/
├── participant_exports0717final/
│   ├── *_raw.json                         raw database exports
│   ├── *_cleanedup*.json                  normalized/filtered JSON
│   ├── roster, score, task, movement,
│   │   demographic, and survey CSVs       direct extracts
│   ├── player_movement_heatmaps/          processed visualizations
│   ├── snap_active_false_report/          diagnostic participation audit
│   └── transcript_alignment/              aligned, reviewed, and final speech data
└── participant_exports0723final/
    └── same structure, now including a July 31 demographics CSV

0723recordings/                             not currently present locally;
                                            historical inventory retained below

outputs/
├── participant_exports0723_validation/    canonical 0723 validity/mapping data
├── speaking_time/                         final and intermediate speech features
├── combined_team_proficiency_performance/ combined proficiency/score data
├── player_action_extraction/              action-level analysis-ready data
├── player_action_analysis/                player action features
├── team_role_analysis/                    role profiles and persistence
├── combined_spatial_exploration_diversity/combined movement/SED features
├── postsurvey_combined_0717_0723/          combined comment extracts/framework
├── vibevoice_transcript_alignment/         experimental alternative-ASR alignment
└── other analysis folders                 tables, figures, reports, diagnostics
```

### Approximate storage footprint

| Location | Bytes | Approximate size |
|---|---:|---:|
| `datafiles/participant_exports0717final` | 8,708,523,491 | 8.71 GB |
| `datafiles/participant_exports0723final` | 8,153,870,398 | 8.15 GB |
| `0723recordings` historical July 30 inventory | 3,513,977,085 | 3.51 GB; directory not present locally on July 31 |
| External 0717 WhisperX tree | 14,688,333 | 14.69 MB |
| External 0723 WhisperX tree | 14,449,607 | 14.45 MB |
| External VibeVoice transcript tree | 5,354,457 | 5.35 MB |

The data-folder totals include raw and normalized JSON, extracts, heatmaps, transcript-alignment products, review clips, and audit material.

## 4. Raw source data

### 4.1 Database exports

| Dataset | File | Size | Logical records | Contents | Status |
|---|---|---:|---:|---|---|
| 0717 main | `final0717main_raw.json` | 5.07 GB | 526,551 | DynamoDB-wrapped study events, metadata, movement, task, survey, recording data | Preserve as raw |
| 0717 screening | `final0717screening_raw.json` | 1.71 GB | 78,525 | DynamoDB-wrapped screening-study records | Preserve as raw |
| 0723 main | `final0723main_raw.json` | 4.63 GB | 472,531 | DynamoDB-wrapped main-study records | Preserve as raw |
| 0723 screening | `final0723screening_raw.json` | 1.68 GB | 77,141 | DynamoDB-wrapped screening records | Preserve as raw |

Locations:

- [`datafiles/participant_exports0717final`](../../datafiles/participant_exports0717final)
- [`datafiles/participant_exports0723final`](../../datafiles/participant_exports0723final)

The raw JSON uses DynamoDB type wrappers such as `{"S": ...}`, `{"N": ...}`, `{"M": ...}`, and `{"L": ...}`.

### 4.2 Raw audio and recording metadata

| Dataset | Asset | Inventory | Repository status |
|---|---|---|---|
| 0717 | Participant/publisher MP4 and LiveKit egress manifests | Recording metadata describe 240 aligned recording rows; full media inventory exists outside the repository | Raw media not committed locally |
| 0723 | Historical local `0723recordings/` inventory | 241 MP4 files, 240 egress JSON sidecars; 240 nonempty MP4s plus one zero-byte file; folder size about 3.51 GB | Audited July 30, but the directory is not present in the July 31 workspace |

The historically observed zero-byte 0723 file was under room `VPyexjqlD`. Source media URLs and recording metadata remain in the normalized study JSON and `transcript_alignment/recording_info.csv`, but the MP4/sidecar tree must be restored or re-downloaded before source-audio replay. The production WhisperX source trees are external to the repository but currently present on this machine:

- `/home/jindanhuang/Documents/muse_data_jindan/whisperx_transcriptions`: 246 JSON + 246 TXT files, approximately 14.69 MB;
- `/home/jindanhuang/Documents/muse_data_jindan/whisperx_transcriptions0723`: 240 JSON + 240 TXT files, approximately 14.45 MB.

The original VibeVoice transcription tree is also external: `/home/jindanhuang/Documents/muse_data_jindan/vibevoice_transcriptions`, containing 234 CSV + 234 JSON transcript pairs and one additional file, approximately 5.35 MB. The repository retains aligned derivatives and relative source paths.

## 5. Normalized and processed full-export data

### 5.1 Normalized JSON

| Dataset | File | Size | Records | Processing |
|---|---|---:|---:|---|
| 0717 main | `final0717main_cleanedup.json` | 1.01 GB | 526,551 | DynamoDB wrappers converted to ordinary JSON |
| 0717 screening | `final0717screening_cleanedup.json` | 305 MB | 78,525 | DynamoDB wrappers converted |
| 0717 screening subset | `final0717screening_cleanedup_actual_participants.json` | 267 MB | 70,238 | Screening records restricted to participants appearing in the main roster |
| 0723 main | `final0723main_cleanedup.json` | 923 MB | 472,531 | DynamoDB wrappers converted |
| 0723 screening | `final0723screening_cleanedup.json` | 300 MB | 77,141 | DynamoDB wrappers converted |
| 0723 screening subset | `final0723screening_cleanedup_actual_participants.json` | 265 MB | 69,249 | Screening records restricted to main-roster participants |

Use the normalized main JSON as the source for event extraction. The actual-participant screening subsets are convenient processed intermediates, not the final proficiency mapping.

### 5.2 Processed movement visualizations

| Dataset | Summary rows | Rooms | Room-participant pairs | PNG files | Scope |
|---|---:|---:|---:|---:|---|
| 0717 | 850 | 57 | 225 | 1,933 | Full exported roster; grids 4, 5, 6, 8, and 9 |
| 0723 | 799 | 57 | 226 | 1,820 | Full exported roster; grids 4, 5, 6, 8, and 9 |

Folders:

- [0717 movement heatmaps](../../datafiles/participant_exports0717final/player_movement_heatmaps)
- [0723 movement heatmaps](../../datafiles/participant_exports0723final/player_movement_heatmaps)

These are full-export quality-control visualizations. Use the combined SED heatmap gallery for final-cohort spatial interpretation.

### 5.3 Processed SNAP inactivity audits

| Dataset | `active:false` observations | Onset records | Rooms with onset | Use |
|---|---:|---:|---:|---|
| 0717 | 7,006 | 73 | 37 | Diagnostic record of sustained, penultimate, and final-only inactivity |
| 0723 | 9,345 | 60 | 39 | Diagnostic input to the documented 0723 validity audit |

Folders:

- [0717 SNAP audit](../../datafiles/participant_exports0717final/snap_active_false_report)
- [0723 SNAP audit](../../datafiles/participant_exports0723final/snap_active_false_report)

These files identify recorded inactivity patterns; they do not establish why a person became inactive.

## 6. Direct structured extracts

These tables were extracted from normalized JSON and generally cover all 57 target-task rooms, not just final valid rooms.

`actual_players_by_room.csv` reflects the four assigned participants at the first `grid_task_5` practice-task start. In full exports, participant IDs can recur across attempted/retried rooms; room and session keys should be retained during joins.

### 6.1 0717 extracts

| File | Rows | Columns | Unit/granularity | Main contents |
|---|---:|---:|---|---|
| [`actual_players_by_room.csv`](../../datafiles/participant_exports0717final/actual_players_by_room.csv) | 57 | 13 | One room | Study/room IDs, task start, four participant/session assignments |
| [`demographics.csv`](../../datafiles/participant_exports0717final/demographics.csv) | 210 | 20 | One participant | Personality items, age, gender, experience, communication preference |
| [`game_scores_main.csv`](../../datafiles/participant_exports0717final/game_scores_main.csv) | 234 | 5 | One room-grid score | Room, grid, timestamp, duration, score |
| [`game_scores_screening.csv`](../../datafiles/participant_exports0717final/game_scores_screening.csv) | 272 | 6 | One screening attempt | Screening room, participant, duration, score |
| [`grid_order_summary.csv`](../../datafiles/participant_exports0717final/grid_order_summary.csv) | 57 | 4 | One room | Observed grid sequence/order |
| [`task_events.csv`](../../datafiles/participant_exports0717final/task_events.csv) | 468 | 4 | One task start/end event | Room, timestamp, grid, action |
| [`player_movements.csv`](../../datafiles/participant_exports0717final/player_movements.csv) | 362,528 | 16 | One movement event | Participant/session/grid, time, facing, origin/destination/cell |
| [`postsurvey_items.csv`](../../datafiles/participant_exports0717final/postsurvey_items.csv) | 2,758 | 4 | One participant-item | Participant, survey, item, response value |

Additional retained mapping:

- [`retained_30_room_proficiency_mapping.csv`](../../datafiles/participant_exports0717final/retained_30_room_proficiency_mapping.csv): 30 room rows × 14 columns, including four participants/scores and team mean, SD, and range.

This 30-room file is an authoritative upstream mapping but not the final 29-room cohort by itself. The final rule removes `JM7dHcNmL`. No separate participant-preserving 29-room mapping CSV is stored in the 0717 data folder.

### 6.2 0723 extracts

| File | Rows | Columns | Unit/granularity | Main contents |
|---|---:|---:|---|---|
| [`actual_players_by_room.csv`](../../datafiles/participant_exports0723final/actual_players_by_room.csv) | 57 | 13 | One room | Study/room IDs and four participant/session assignments |
| [`demographics.csv`](../../datafiles/participant_exports0723final/demographics.csv) | 210 | 21 | One participant | Personality items, age, gender, experience, communication preference |
| [`game_scores_main.csv`](../../datafiles/participant_exports0723final/game_scores_main.csv) | 223 | 5 | One room-grid score | Room, grid, timestamp, duration, score |
| [`game_scores_screening.csv`](../../datafiles/participant_exports0723final/game_scores_screening.csv) | 263 | 6 | One screening attempt | Screening room, participant, duration, score |
| [`grid_order_summary_main.csv`](../../datafiles/participant_exports0723final/grid_order_summary_main.csv) | 57 | 4 | One room | Observed grid sequence/order |
| [`task_events.csv`](../../datafiles/participant_exports0723final/task_events.csv) | 446 | 4 | One task start/end event | Room, timestamp, grid, action |
| [`player_movements.csv`](../../datafiles/participant_exports0723final/player_movements.csv) | 324,234 | 16 | One movement event | Participant/session/grid, time, facing, origin/destination/cell |
| [`postsurvey_items.csv`](../../datafiles/participant_exports0723final/postsurvey_items.csv) | 2,730 | 4 | One participant-item | Participant, survey, item, response value |

The 0723 demographics extract was added on July 31. It contains 210 unique participants with no duplicate participant IDs and covers all 112 participants in the final 28-room cohort. Its ten personality items and core demographic variables align with the 0717 extract, but it has 21 rather than 20 columns because it includes `gender_identity__another_identity`. No 0723-only or combined personality/speaking model has yet been rerun with this new file.

## 7. Cohort validation and canonical mappings

### 7.1 0717

| Artifact | Rows | Status | Recommended use |
|---|---:|---|---|
| `retained_30_room_proficiency_mapping.csv` | 30 rooms | Authoritative upstream mapping | Apply explicit `roomId != JM7dHcNmL` for the final cohort |
| `outputs/proficiency_gap/analytic_team_data.csv` | 29 rooms | Final 0717 team-level analytic file | Team proficiency/performance models; does not retain participant IDs |
| `outputs/combined_team_proficiency_performance/data/combined_individual_proficiency_long.csv` | 228 combined participants | Final combined participant-level file | Filter `cohort == 0717` to obtain 116 final participants and scores |

There is no single 0717 participant-level “final 29-room mapping” file in the original data folder. For future work, use the combined individual-long file or explicitly document the 30-room-minus-`JM7dHcNmL` rule.

### 7.2 0723

Validation evidence:

| Artifact | Rows | Purpose |
|---|---:|---|
| `room_validation_summary.csv` | 57 | Completion, participant reuse, and movement-coverage flags |
| `incomplete_rooms.csv` | 23 | Direct incomplete-room evidence |
| `postsurvey_audit/participant_activity_audit.csv` | 232 | Participant-room-grid movement gaps, survey status, and screening score |
| `postsurvey_audit/hard_invalid_rooms.csv` | 29 | Canonical primary exclusion list |
| `postsurvey_audit/review_flags_not_excluded.csv` | 8 | Retained sensitivity/adjudication flags |
| `postsurvey_audit/expanded_protocol_exclusions.csv` | 30 | Non-primary sensitivity exclusion set |

Canonical inclusion/proficiency data:

| Artifact | Rows | Columns | Status/use |
|---|---:|---:|---|
| [`remaining_primary_task_orders.csv`](../participant_exports0723_validation/postsurvey_audit/remaining_primary_task_orders.csv) | 28 | 4 | Canonical final room list and task orders |
| [`retained_28_room_proficiency_mapping.csv`](../participant_exports0723_validation/proficiency_mapping/retained_28_room_proficiency_mapping.csv) | 28 | 14 | Canonical room-level participant/proficiency mapping |
| [`participant_proficiency_mapping_long.csv`](../participant_exports0723_validation/proficiency_mapping/participant_proficiency_mapping_long.csv) | 112 | 19 | Canonical participant-level mapping with selected/candidate screening-attempt provenance |

These are preferred over manually filtering the full 57-room extracts.

### 7.3 0717-specific spatial data stored in the data folder

The 0717 folder also contains a completed cohort-specific SED branch:

| File | Rows | Unit |
|---|---:|---|
| `spatial_exploration_diversity.csv` | 29 | Final room |
| `spatial_exploration_diversity_pairwise.csv` | 174 | Room × six player pairs |
| `spatial_exploration_diversity_player_distributions.csv` | 7,436 | Nonzero player-cell distribution row |
| `spatial_exploration_diversity_performance_by_grid.csv` | 58 | Room × main grid |
| `spatial_exploration_diversity_performance_correlations.csv` | 11 | Planned/sensitivity association |
| `spatial_exploration_diversity_temporal_halves.csv` | 58 | Room × main grid |
| `spatial_exploration_diversity_temporal_pairwise.csv` | 696 | Room × grid × half × player pair |
| `spatial_exploration_diversity_temporal_tests.csv` | 8 | Statistical test |

These use the final 29-room rule and strict task windows. For conclusions using both collection dates, prefer the combined SED folder described below. No parallel 0723-only SED branch is stored in its data folder.

## 8. Audio and transcript data

### 8.1 Production WhisperX alignment

| Data | 0717 | 0723 | Layer/status |
|---|---:|---:|---|
| `recording_info.csv` | 240 rows × 29 cols | 240 × 29 | Processed recording/transcript matching |
| `aligned_transcript_segments.csv` | 8,514 × 27 | 8,192 × 27 | Processed absolute-time transcript rows |
| `task_period_transcript_segments.csv` | 7,537 × 39 | 7,189 × 39 | Processed full-export Grid-6/4/5 overlap rows |
| Final retained transcript | 3,170 × 39 | 3,115 × 39 | Canonical analysis-ready speech rows |
| Final removal ledger | 2,352 rows | 847 rows | Canonical audit/provenance |

Final transcript files:

- [0717 final transcript](../../datafiles/participant_exports0717final/transcript_alignment/task_period_transcript_segments_29_rooms_sparse_reviewed.csv)
- [0723 final transcript](../../datafiles/participant_exports0723final/transcript_alignment/task_period_transcript_segments_28_rooms_off_task_sparse_short_phrase_cleaned.csv)

Final removal ledgers:

- [0717 final removals](../../datafiles/participant_exports0717final/transcript_alignment/task_period_transcript_segments_29_rooms_sparse_reviewed_removed.csv)
- [0723 final removals](../../datafiles/participant_exports0723final/transcript_alignment/combined_off_task_sparse_short_phrase_removed_transcript_segments.csv)

Major 0717 lineage:

| File/stage | Retained rows | Status |
|---|---:|---|
| `task_period_transcript_segments_30_rooms.csv` | 5,522 | 30-room review source |
| `quality_audit_30_rooms/good_quality_transcriptions.csv` | 5,382 | Automated-screen pass only |
| `primary_review_cleaned_transcript_segments.csv` | 5,386 | After primary human review |
| `task_period_transcript_segments_30_rooms_cleaned.csv` | 3,511 | After off-task review |
| `short_phrase_review_cleaned_transcript_segments.csv` | 3,331 | After short-phrase review |
| `task_period_transcript_segments_29_rooms_cleaned.csv` | 3,212 | After room exclusion; before sparse review |
| `task_period_transcript_segments_29_rooms_sparse_reviewed.csv` | **3,170** | **Final** |

Major 0723 lineage:

| File/stage | Retained rows | Status |
|---|---:|---|
| `task_period_transcript_segments_30_rooms.csv` | 4,375 | Superseded room-filtered intermediate |
| `task_period_transcript_segments_28_rooms.csv` | 3,962 | Final-room review source |
| `task_period_transcript_segments_28_rooms_off_task_cleaned.csv` | 3,312 | After off-task review |
| `task_period_transcript_segments_28_rooms_off_task_sparse_cleaned.csv` | 3,302 | After sparse-speaker review |
| `task_period_transcript_segments_28_rooms_off_task_sparse_short_phrase_cleaned.csv` | **3,115** | **Final** |

Files containing `30_rooms`, `pre_off_task`, `off_task_cleaned`, `off_task_sparse_cleaned`, or 0717 `29_rooms_cleaned` are intermediate lineage files unless explicitly marked final above.

### 8.2 Final speaking features

| Dataset | File | Rows | Unit | Status |
|---|---|---:|---|---|
| 0717 | [`final_29_rooms_sparse_reviewed/room_grid_speaking_summary.csv`](../speaking_time/final_29_rooms_sparse_reviewed/room_grid_speaking_summary.csv) | 87 | One room × grid, with four player slots | Canonical |
| 0717 | [`effective_speaker_count_29_rooms_sparse_reviewed/room_grid_speaking_evenness.csv`](../speaking_time/effective_speaker_count_29_rooms_sparse_reviewed/room_grid_speaking_evenness.csv) | 87 | One room × grid | Canonical speaking-balance features |
| 0723 | [`participant_exports0723final_28_rooms_off_task_sparse_short_phrase_cleaned/room_grid_speaking_summary.csv`](../speaking_time/participant_exports0723final_28_rooms_off_task_sparse_short_phrase_cleaned/room_grid_speaking_summary.csv) | 84 | One room × grid, with four player slots | Canonical |

These summaries preserve zero-valued roster slots and all in-scope room-grid combinations. Zero transcript-derived duration is not confirmed silence.

### 8.3 Experimental VibeVoice data

Three different VibeVoice asset groups exist:

1. [`outputs/vibevoice_demo`](../vibevoice_demo): a small two-recording engineering demonstration.
2. [`outputs/vibevoice_transcript_alignment`](../vibevoice_transcript_alignment): a full alternative-ASR alignment across both final cohorts.
3. [`outputs/vibevoice_whisperx_comparison`](../vibevoice_whisperx_comparison): a completed cross-system coverage/text-agreement audit.

Key full-corpus experimental files:

| File | Rows | Columns | Meaning |
|---|---:|---:|---|
| `vibevoice_transcript_alignment/recording_info.csv` | 480 | 33 | Full two-date recording metadata: 198 matched, 36 empty, and 246 without a VibeVoice transcript |
| `vibevoice_transcript_alignment/aligned_transcript_segments.csv` | 10,071 | 37 | Absolutely timed rows in the 57 transcribed rooms: 4,415 speech and 5,656 acoustic-event rows |
| `vibevoice_whisperx_comparison/track_grid_metrics.csv` | 685 | 34 | One eligible recording track × task-grid comparison |
| `vibevoice_whisperx_comparison/room_metrics.csv` | 57 | 34 | Room-level VibeVoice/WhisperX comparison |

The comparison covers 57 final rooms and 234 participant recordings; 229 recordings overlap a target task. WhisperX detected speech on 208 of 229 eligible tracks, compared with 102 for VibeVoice. Therefore, WhisperX remains the production transcript source. The VibeVoice files are valuable method-validation data but should not replace the reviewed WhisperX corpus.

## 9. Main combined analysis-ready datasets

### 9.1 Proficiency and performance

Folder: [`outputs/combined_team_proficiency_performance/data`](../combined_team_proficiency_performance/data)

| File | Rows | Unit | Recommended use |
|---|---:|---|---|
| `combined_individual_proficiency_long.csv` | 228 | One participant | Participant IDs, room, player slot, proficiency, cohort |
| `combined_team_analysis.csv` | 57 | One final team | Team composition, order, Grid-4/5/6 scores, derived performance fields |
| `combined_task_scores_long_grids_4_5_6.csv` | 171 | One room × grid | Long task-score data: 57 rooms × three grids |

These are the preferred general-purpose joins for final participant-, team-, and room-grid-level analyses.

### 9.2 Player actions

| File | Rows | Unit | Status/use |
|---|---:|---|---|
| [`player_actions.csv`](../player_action_extraction/player_actions.csv) | 76,049 | One selected PLAYER event | Canonical event-level extract; includes practice and boundary flags |
| [`player_action_counts.csv`](../player_action_extraction/player_action_counts.csv) | 35 | One cohort/action/grid/window/attribution group | Extraction audit counts |
| [`player_action_counts_by_task.csv`](../player_action_analysis/player_action_counts_by_task.csv) | 456 | One participant × main grid | Canonical zero-filled player-task action features |
| [`player_action_counts_two_tasks.csv`](../player_action_analysis/player_action_counts_two_tasks.csv) | 228 | One participant | Main-task totals across Grids 4 and 5 |
| `player_item_counts_by_task.csv` | 6,840 | Player × task × item operation | Item-unit analysis; separates true pickups and tabletop set-downs |

For primary main-task analysis, filter `isPrimaryTaskGrid == true` and `inPrimaryTaskWindow == true`, or use the already scoped analysis files.

### 9.3 Team-role data

Folder: [`outputs/team_role_analysis`](../team_role_analysis)

| File | Rows | Unit | Contents |
|---|---:|---|---|
| `player_task_role_profiles.csv` | 456 | Participant × main grid | Six-role counts, shares, expectations, RCA, residuals, specializations |
| `player_task_role_family_profiles.csv` | 456 | Participant × main grid | Three broad role-family profiles |
| `player_role_persistence.csv` | 228 | Participant | Cross-grid role persistence and similarity |
| `team_task_division_of_labor.csv` | 228 | Taxonomy × team × main grid | Atomic and broad-family division-of-labor features |

These are derived from strict-window player actions. `cooking_cancel` remains in action files but is excluded from productive-role construction.

### 9.4 Spatial movement and diversity

Folder: [`outputs/combined_spatial_exploration_diversity`](../combined_spatial_exploration_diversity)

| File | Rows | Unit | Contents |
|---|---:|---|---|
| `spatial_exploration_diversity_combined.csv` | 57 | One final team | Whole-session and grid-specific SED |
| `spatial_exploration_diversity_combined_pairwise.csv` | 342 | Room × player pair | Six pairwise JSD values per room |
| `spatial_exploration_diversity_combined_player_distributions.csv` | 14,619 | Player × visited cell/grid grouping | Counts and probabilities behind SED |
| `spatial_exploration_diversity_combined_temporal_halves.csv` | 114 | Room × main grid | First/second-half SED and sensitivities |
| `spatial_exploration_diversity_time_windows.csv` | 1,938 | Room × grid × time bin/configuration | K=2, 5, and 10 exploratory time-window SED |

Use this combined folder instead of the earlier 0717-only SED files for cross-batch conclusions.

### 9.5 Combined post-survey data

Folder: [`outputs/postsurvey_combined_0717_0723`](../postsurvey_combined_0717_0723)

| File | Rows | Unit | Status |
|---|---:|---|---|
| `nonverbal_strats_comments.csv` | 227 | Participant comment | Final uncoded combined extract |
| `effective_comm_strats_comments.csv` | 227 | Participant comment | Final uncoded combined extract |
| `coord_challenges_comments.csv` | 227 | Participant comment | Final uncoded combined extract |
| `theme_framework.csv` | 36 | Theme/response category | Final mutually exclusive framework and audited counts |

The three comment files preserve source wording and include a `dataset` provenance column. They intentionally do not contain row-level combined theme assignments.

## 10. Analysis results versus reusable data

Some output files are reusable datasets; others are endpoints.

| Type | Examples | Reuse guidance |
|---|---|---|
| Reusable analysis data | `combined_team_analysis.csv`, `player_actions.csv`, role profiles, SED room data, final comment extracts | Appropriate starting points for new research questions within their documented scope |
| Statistical results | coefficient tables, tests, bootstrap summaries, correlations | Report existing analysis; do not treat as raw observations |
| Diagnostics | validation audits, influence tables, coverage reports, issue ledgers | Use to assess assumptions and provenance |
| Figures/galleries | PNG, PDF, HTML heatmap gallery | Presentation and visual inspection |
| Reports | `REPORT.md`, `analysis_report.md`, handoff files | Methods, interpretation, caveats, reproduction |

## 11. Which file should I use?

| Goal | Recommended starting file |
|---|---|
| Re-extract a new event type | Normalized main JSON for that date |
| Identify all exported room rosters | Date-specific `actual_players_by_room.csv` |
| Identify final 0723 rooms | `remaining_primary_task_orders.csv` |
| Obtain final participant proficiency across both dates | `combined_individual_proficiency_long.csv` |
| Analyze team proficiency and performance | `combined_team_analysis.csv` |
| Analyze raw final-cohort movement | Date-specific `player_movements.csv` joined to canonical room list and task windows |
| Analyze spatial differentiation | Combined SED folder |
| Analyze gameplay actions | `player_actions.csv` or zero-filled action-analysis tables |
| Analyze workflow roles | `player_task_role_profiles.csv` and `player_role_persistence.csv` |
| Inspect task-related speech text | Date-specific final cleaned WhisperX transcript |
| Analyze speech quantity | Date-specific final speaking summary |
| Analyze 0723 demographics/personality | `datafiles/participant_exports0723final/demographics.csv`, joined through the canonical 112-participant mapping |
| Analyze combined survey comments | Three combined comments CSVs |
| Present existing statistical findings | Corresponding output report and coefficient/test tables |
| Compare ASR systems | VibeVoice/WhisperX comparison folder only |

## 12. Important gaps and cautions

1. Full 0717 raw audio is external, and the previously audited local `0723recordings/` tree is not present in the July 31 workspace; both WhisperX source trees remain external to the repository.
2. The original VibeVoice transcript root is external; only aligned and comparison derivatives are local.
3. The exact historical command lines for initial JSON conversion/extraction were not stored, although scripts and matching products exist.
4. The screening “actual participants” filtered JSONs lack a dedicated adjacent provenance manifest.
5. The original 0717 selection from 57 rooms to the authoritative 30-room mapping is not fully documented in one report.
6. A standalone participant-preserving final 29-room 0717 mapping CSV is not present.
7. A comparable 0723 demographics/personality extract now exists and covers 112/112 final participants, but it was added after the existing 0717-only speaking/personality models and has not yet been analyzed downstream.
8. Final audio analyses must use reviewed WhisperX data, not VibeVoice or earlier transcript intermediates.
9. Full-export heatmaps, SNAP audits, scores, and survey extracts include rooms outside the final cohorts.
10. Participant IDs can recur across attempted rooms in the full exports; use cohort-specific room/session keys and canonical mappings.

## 13. Handoff priorities

Preserve in this order:

1. raw JSON and locally available raw recordings;
2. normalized JSON;
3. roster, score, task, movement, survey, and demographic extracts;
4. canonical room/proficiency mappings;
5. final cleaned transcripts and complete removal ledgers;
6. final speaking, action, role, spatial, and combined survey datasets;
7. run metadata, source hashes, reports, and review decisions;
8. intermediate and experimental files for provenance.

Do not delete intermediate transcript versions or review ledgers merely because they are not the final analytic source; they document exactly how the final corpus was created.
