# Final handoff: 0717 and 0723 data processing and analysis

**Repository audit date:** July 30, 2026  
**Purpose:** document the completed extraction, validation, audio processing, and analysis work for a final report and project handoff.

## Executive summary

Two acquisition batches were processed from large DynamoDB-style exports into structured behavioral, survey, task, movement, proficiency, and audio-derived datasets. Each target-task roster contains 57 exported rooms. The final analytic cohorts contain 29 valid rooms from 0717 and 28 valid rooms from 0723, for a combined sample of 57 teams and 228 unique participants.

The completed work covers:

- conversion and extraction of raw study exports;
- participant/room matching and analytic-cohort validation;
- screening-proficiency mapping;
- task, score, movement, action, and post-survey extraction;
- WhisperX transcription, absolute-time alignment, task-window filtering, and human-reviewed transcript cleaning;
- speaking-time summaries;
- proficiency/performance, action, team-role, spatial-diversity, communication, and thematic analyses;
- reproducible reports, machine-readable tables, figures, checksums, and audit ledgers.

### Canonical analytic scope

| Measure | 0717 | 0723 | Combined |
|---|---:|---:|---:|
| Rooms reaching the target-task roster/export | 57 | 57 | 114 dataset-room records |
| Final retained rooms | 29 | 28 | 57 |
| Final rostered participants | 116 | 112 | 228 |
| Grid 4 → Grid 5 rooms | 13 | 13 | 26 |
| Grid 5 → Grid 4 rooms | 16 | 15 | 31 |
| Final post-survey respondents | 116 | 111 | 227 |
| Final cleaned transcript rows | 3,170 | 3,115 | 6,285 |
| Retained rooms contributing at least one final utterance | 28 of 29 | 23 of 28 | 51 of 57 |

The “exported target-task rooms” and “final retained rooms” are deliberately kept separate throughout this report. The main 0723 JSON contains 61 distinct room IDs, but only 57 reached the target-task roster/export; four rooms never produced target task periods. The substantive analyses use the smaller validated cohorts.

## End-to-end workflow

```text
Raw DynamoDB exports
        ↓
Normalized ordinary JSON
        ↓
Roster, survey, score, task, movement, and event CSV extraction
        ↓
Room-completion, participation, post-survey, and proficiency audits
        ↓
Canonical cohorts: 0717 = 29 rooms; 0723 = 28 rooms
        ↓
Audio transcription → absolute-time alignment → task-window filtering
        ↓
Human-reviewed transcript cleaning → speaking-time summaries
        ↓
Single-cohort and combined quantitative/qualitative analyses
```

## 1. Raw-data normalization and structured extraction

### 1.1 Source exports retained in the repository

The raw JSON uses DynamoDB type wrappers such as `{"S": ...}` and `{"N": ...}`. The cleaned JSON stores ordinary JSON values. Raw inputs were retained alongside the normalized versions.

| File type | 0717 | 0723 |
|---|---:|---:|
| Main raw JSON | 5.07 GB | 4.63 GB |
| Main normalized JSON | 1.01 GB | 923 MB |
| Screening raw JSON | 1.71 GB | 1.68 GB |
| Screening normalized JSON | 305 MB | 300 MB |
| Screening JSON filtered to actual participants | 267 MB | 265 MB |

Primary folders:

- [`datafiles/participant_exports0717final`](../../datafiles/participant_exports0717final)
- [`datafiles/participant_exports0723final`](../../datafiles/participant_exports0723final)

The normalization logic is in [`scripts/convert_dynamodb_json.py`](../../scripts/convert_dynamodb_json.py).

Direct record-level audits found:

- 0717 main normalized JSON: 526,551 records, including 362,528 movement, 63,501 SNAP, 234 task-start, 234 task-end, and 197 post-survey records;
- 0723 main normalized JSON: 472,531 records;
- raw and normalized record counts match within each source pair.

The conversion script and paired artifacts evidence that normalization was completed, although the exact historical command lines were not saved. The `screening_cleanedup_actual_participants` JSON files are also completed intermediates, but a standalone generator/provenance manifest for that filtering operation is not present beside them.

### 1.2 Structured files extracted from each batch

Counts below are logical data rows, excluding the CSV header.

| Extract | What it contains | 0717 rows | 0723 rows |
|---|---|---:|---:|
| `actual_players_by_room.csv` | Assigned four-player room roster and session/preset mapping | 57 rooms / 228 slots / 213 unique IDs | 57 rooms / 228 slots / 210 unique IDs |
| `demographics.csv` | Participant demographic and personality-item export | 210 / 20 columns | 210 / 21 columns; added July 31 |
| `game_scores_main.csv` | Main-study task scores | 234 | 223 |
| `game_scores_screening.csv` | Screening task scores | 272 | 263 |
| Grid-order summary | Observed room task sequence | 57 | 57 |
| `task_events.csv` | Task start/end events and task windows | 468 | 446 |
| `player_movements.csv` | Timestamped player-position records | 362,528 | 324,234 |
| `postsurvey_items.csv` | Long-format post-survey items | 2,758 | 2,730 |

The post-survey exports contain 14 items per response: 197 raw respondents in 0717 and 195 in 0723. These raw response totals are not the final analysis totals because they include participants outside the retained rooms.

### 1.3 Extraction operations

| Operation | Main script | Result |
|---|---|---|
| Normalize DynamoDB JSON | `convert_dynamodb_json.py` | Ordinary JSON while retaining raw source files |
| Identify assigned players | `extract_actual_player_info.py` | Four-player roster, participant, session, preset, room, and study identifiers |
| Extract demographics | `extract_demographics.py` | Demographic/personality files for both dates; the 0723 extract was added July 31 |
| Extract main and screening scores | `extract_game_scores.py` | Timestamped room/grid scores |
| Recover task order | `analyze_grid_orders.py` | Room-level Grid 4/Grid 5 order |
| Extract task windows | `extract_task_events.py` | Start/end timestamps used by later filtering |
| Extract player movement | `extract_player_move_csv.py` | Timestamped movement table |
| Create movement heatmaps | `visualize_player_movements.py` | Player/grid PNG heatmaps and count summaries |
| Extract post-survey | `extract_postsurvey.py` | Long-format participant-item-response table |

The 0717 heatmap folder contains 1,933 PNGs and an 850-row summary. The 0723 heatmap folder contains 1,820 PNGs and a 799-row summary. These cover the raw exported rooms and therefore should not be presented as final-cohort counts.

### 1.4 SNAP `active:false` audit

Both batches were audited for participant inactivity recorded in SNAP events. The audit distinguishes sustained pre-terminal inactivity, penultimate-task onset, and final-only onset; it does not infer the real-world reason for an inactivity flag.

| Audit measure | 0717 | 0723 |
|---|---:|---:|
| SNAP records | 63,501 | 59,417 |
| User observations within SNAP records | 253,606 | 237,269 |
| `active:false` observations | 7,006 | 9,345 |
| Unique rooms with an onset | 37 | 39 |
| Sustained pre-terminal onsets | 29 | 30 |
| Penultimate-task onsets | 3 | 3 |
| Final-only onsets | 41 | 27 |
| Observed recoveries after onset | 0 | 0 |

Audit reports:

- [0717 SNAP report](../../datafiles/participant_exports0717final/snap_active_false_report/REPORT.md)
- [0723 SNAP report](../../datafiles/participant_exports0723final/snap_active_false_report/REPORT.md)

## 2. Cohort validation and proficiency mapping

### 2.1 Final 0717 cohort

The repository contains a canonical 30-room retained proficiency mapping. The explicitly excluded room `JM7dHcNmL` was removed from downstream analysis, leaving:

- 29 rooms;
- 116 unique participants;
- 13 rooms with Grid 4 → Grid 5;
- 16 rooms with Grid 5 → Grid 4.

Source mapping: [`retained_30_room_proficiency_mapping.csv`](../../datafiles/participant_exports0717final/retained_30_room_proficiency_mapping.csv).

Before the retained mapping is applied, the grid-order summary shows 40 complete five-stage rooms and 17 incomplete rooms. The authoritative mapping then selects 30 complete rooms and 120 unique participants.

Important handoff note: the repository verifies the 30-room mapping and the later explicit removal of `JM7dHcNmL`, but it does not contain one dedicated report that reconstructs every upstream reason used to select those 30 rooms from the 57-room export. Do not invent a more specific 0717 exclusion rationale in a paper or slide without consulting the original study notes.

### 2.2 Final 0723 cohort

The 0723 batch has a full read-only validity audit:

- 57 exported rooms;
- 34 rooms completed both intended grids;
- 23 incomplete rooms;
- 5 otherwise complete rooms excluded for sustained pre-terminal inactivity;
- 1 additional hard-invalid room, `v6AQFq9e1`, where one player stopped moving 557 seconds before the end of Grid 4 and did not submit a post-survey;
- 29 hard-invalid rooms in total;
- 28 primary-retained rooms, containing 112 unique participants.

The full export reuses 13 participant IDs across 26 rooms, largely through attempted or retried sessions. After applying the primary cohort and timestamped proficiency-mapping rules, every retained participant is unique to one retained room.

The retained cohort has 15 Grid 5 → Grid 4 rooms and 13 Grid 4 → Grid 5 rooms.

The validation also preserves sensitivity flags rather than silently excluding them:

- `fSD0GoXhr`: possible protocol nonparticipation;
- `XBWT3SP6u`: possible control failure;
- other lag/control comments remained retained under the primary rule.

Reports:

- [0723 participant-export validation](../participant_exports0723_validation/analysis_report.md)
- [0723 post-survey/participation audit](../participant_exports0723_validation/postsurvey_audit/analysis_report.md)

### 2.3 Post-survey coverage in the final cohorts

- 0717: 116 of 116 retained participants submitted the analyzed items.
- 0723: 111 of 112 retained participants submitted them.
- The retained 0723 nonrespondent is participant `6a036a0e15a20dd5d24965af` in room `fuphCpn-4`.
- `v6AQFq9e1` also had one nonrespondent, but the room is outside the final 28-room cohort.

### 2.4 Screening-proficiency mapping

For 0723, proficiency was selected as the latest Grid-3 screening score at or before the room task start:

- 112 participant-room assignments;
- no missing mappings;
- all selected attempts were full-duration;
- 5 participants had multiple screening rows, all resolved by the timestamp rule;
- no participant appears in more than one final retained room.

Final mapping: [`retained_28_room_proficiency_mapping.csv`](../participant_exports0723_validation/proficiency_mapping/retained_28_room_proficiency_mapping.csv).  
Method report: [0723 proficiency-mapping audit](../participant_exports0723_validation/proficiency_mapping/analysis_report.md).

## 3. Audio and transcript processing

### 3.1 Recording inventory and transcription

The final speech corpus uses WhisperX 3.8.6 with the `large-v3` model, English transcription, and forced alignment. Diarization was not used because each media file is a single participant/publisher track.

The production path transcribed MP4 media directly. There is no evidence of a persistent full-corpus WAV-extraction stage; WAV files were generated only as focused human-review clips. Those review clips were sliced with `ffmpeg` as mono, 16-kHz, signed 16-bit PCM audio with context padding.

The transcript roots referenced by the alignment reports are external to the repository:

- 0717: `/home/jindanhuang/Documents/muse_data_jindan/whisperx_transcriptions`
- 0723: `/home/jindanhuang/Documents/muse_data_jindan/whisperx_transcriptions0723`

The 0723 media tree was audited on July 30 as 241 MP4 files plus 240 JSON sidecars: 240 nonempty MP4s totaling approximately 71 hours and one zero-byte MP4 under room `VPyexjqlD`. The `0723recordings/` directory is no longer present in the July 31 workspace. Source media URLs and recording metadata remain in the normalized JSON and `transcript_alignment/recording_info.csv`, but the source tree must be restored or re-downloaded before replaying raw 0723 audio.

The 0717 raw recordings are also not stored in this repository, although review clips and transcript audit artifacts are present. The external WhisperX result trees for both dates remain present on this machine.

### 3.2 Absolute-time alignment and task filtering

[`align_whisperx_transcripts.py`](../../scripts/align_whisperx_transcripts.py) performs the core alignment:

- anchors relative transcript timing to `result.file.startedAt`;
- enriches rows with participant, room, publisher, and recording metadata;
- matches transcripts using the full recording path;
- filters by positive temporal overlap with task windows;
- uses half-open task windows `[task_start, task_end)`;
- covers Grid 6 practice plus Grids 4 and 5;
- preserves original timestamps/text and flags task-boundary crossings instead of silently clipping them.

| Alignment measure | 0717 | 0723 |
|---|---:|---:|
| Recording metadata rows | 240 | 240 |
| Matched, nonempty transcripts | 208 | 213 |
| Empty transcripts | 28 | 27 |
| Metadata rows missing a transcript | 4 | 0 |
| Transcript files without recording metadata | 10 | 0 |
| Raw aligned segments | 8,514 | 8,192 |
| All-room task-period segments | 7,537 | 7,189 |
| Nonfatal warnings | 48 | 34 |

Alignment reports:

- [0717 transcript quality/alignment audit](../../datafiles/participant_exports0717final/transcript_alignment/quality_audit_30_rooms/transcript_quality_report.md)
- [0723 transcript filtering report](../../datafiles/participant_exports0723final/transcript_alignment/transcript_filtering_report.md)

### 3.3 Human-reviewed transcript cleaning

Cleaning was performed through review queues, audio clips, dashboards, and explicit `keep`, `remove`, or `defer` decisions. Stable row keys, source snapshots, checksums, and complete removal ledgers make every stage auditable.

Important policy: retained WhisperX text was not silently rewritten. Possible wording corrections were logged separately. Raw recordings and original aligned transcript files were not modified.

#### 0717 cleaning funnel

The review began with the 5,522 rows from the canonical 30-room transcript.

| Stage | Rows removed | Rows remaining |
|---|---:|---:|
| Initial 30-room task transcript | — | 5,522 |
| Primary quality review | 136 | 5,386 |
| Off-task review | 1,875 | 3,511 |
| Short-phrase review | 180 | 3,331 |
| Explicit removal of retained rows from `JM7dHcNmL` | 119 | 3,212 |
| Sparse-speaker review | 42 | **3,170** |

The primary automatic audit identified 5,382 pass rows and 140 rows requiring review, mostly because of low average log probability. Human decisions, not the flag alone, determined the final partition.

The exact final accounting is:

`5,522 source rows = 3,170 retained + 2,352 removed`.

The 2,352-row removal ledger consists of 136 primary-quality, 1,875 off-task, 180 short-phrase, 119 room-exclusion, and 42 sparse-speaker removals. The excluded room originally had 125 source rows; 6 had already been removed in earlier stages, leaving 119 for the explicit room-exclusion stage.

Final 0717 transcript: [`task_period_transcript_segments_29_rooms_sparse_reviewed.csv`](../../datafiles/participant_exports0717final/transcript_alignment/task_period_transcript_segments_29_rooms_sparse_reviewed.csv).  
Final reports:

- [0717 transcript cleaning](../../datafiles/participant_exports0717final/transcript_alignment/final_transcript_review_29_rooms/transcript_cleaning_report.md)
- [0717 sparse-speaker cleaning](../../datafiles/participant_exports0717final/transcript_alignment/final_transcript_review_29_rooms/sparse_speaker_cleaning_report.md)
- [0717 participant-recording issues](../../datafiles/participant_exports0717final/transcript_alignment/final_transcript_review_29_rooms/participant_recording_issue_report.md)

#### 0723 cleaning funnel

The retained 28-room source contained 3,962 task-period transcript rows.

| Stage | Rows removed | Rows remaining |
|---|---:|---:|
| Initial 28-room task transcript | — | 3,962 |
| Off-task review | 650 | 3,312 |
| Sparse-speaker review | 10 | 3,302 |
| Expanded short-phrase review | 187 | **3,115** |

The exact final accounting is:

`3,962 source rows = 3,115 retained + 847 removed`.

The off-task stage fully removed all transcript rows from five in-scope rooms: `9mIaknYSH`, `Kv3UdLPPK`, `Nnox74Yxk`, `fSD0GoXhr`, and `fuphCpn-4`. These rooms remain in the 28-room analytic roster even though they contribute no final utterance.

Final 0723 transcript: [`task_period_transcript_segments_28_rooms_off_task_sparse_short_phrase_cleaned.csv`](../../datafiles/participant_exports0723final/transcript_alignment/task_period_transcript_segments_28_rooms_off_task_sparse_short_phrase_cleaned.csv).  
Final reports:

- [0723 off-task application](../../datafiles/participant_exports0723final/transcript_alignment/off_task_review_28_rooms/off_task_application_report.md)
- [0723 sparse-speaker application](../../datafiles/participant_exports0723final/transcript_alignment/sparse_speaker_review_under_5/sparse_speaker_application_report.md)
- [0723 short-phrase application](../../datafiles/participant_exports0723final/transcript_alignment/short_phrase_review_28_rooms/short_phrase_application_report.md)

### 3.4 Speaking-time derivation

[`calculate_room_grid_speaking.py`](../../scripts/calculate_room_grid_speaking.py) sums exact transcript/task overlap in nanoseconds and then computes participant seconds and within-room speaking ratios. Simultaneous speech by two participants contributes time to both tracks. All four roster positions remain represented, including zero-duration rows.

| Final summary | 0717 | 0723 |
|---|---:|---:|
| Room-grid rows including practice | 87 = 29 × 3 | 84 = 28 × 3 |
| Final utterances represented | 3,170 | 3,115 |
| Total retained speaker-seconds | 7,742.91 | 7,562.05 |
| Rostered participant-recordings with zero retained utterances | 39 of 116 | 46 of 112 |
| All-zero room-grid rows | 8 | 22 |

Final summaries:

- [0717 speaking summary](../speaking_time/final_29_rooms_sparse_reviewed/room_grid_speaking_summary.csv)
- [0717 speaking evenness/effective-speaker outputs](../speaking_time/effective_speaker_count_29_rooms_sparse_reviewed)
- [0723 speaking summary](../speaking_time/participant_exports0723final_28_rooms_off_task_sparse_short_phrase_cleaned/room_grid_speaking_summary.csv)

Zero retained duration is a measurement result after transcription and cleaning. It must not be described as confirmed silence or confirmed nonparticipation.

The audio-derived analysis is about speech amount and distribution: utterance counts, task-overlap speaker-seconds, within-team shares, active-speaker counts, Shannon evenness, and inverse-Simpson effective speaker count. No production pipeline for pitch, prosody, MFCCs, voice quality, emotion, or other acoustic features was found.

## 4. Completed analyses

### 4.1 Combined analyses using both final cohorts

These are the preferred cross-batch products when the research question can use both datasets.

| Analysis | Scope and method | Main result | Primary output |
|---|---|---|---|
| Team proficiency and performance | 57 teams, 228 people, 114 Grid-4/5 score rows; HC3, clustered, mixed, bootstrap, permutation, order/grid sensitivity models | Team mean proficiency was positively associated with performance: +145.5 score points per between-team SD, 95% CI [109.7, 181.4]. Within-team proficiency SD was not clearly associated: −5.0, CI [−39.3, 29.3]. | [Combined proficiency/performance report](../combined_team_proficiency_performance/analysis_report.md) |
| Player-action extraction | Five requested PLAYER event types; roster/session attribution; strict task windows plus retained practice records | 76,049 extracted events including practice; 71,736 events inside strict Grid-4/5 windows; no unresolved participants | [Action extraction report](../player_action_extraction/REPORT.md) |
| Player action distributions | 228 participants × 2 main grids, with zero-filled player-task rows; action and item-unit summaries | `pickup` was 41,850 of 71,736 main-task events (58.3%). True pickups were separated from 7,298 tabletop set-down events logged as pickup. | [Action analysis report](../player_action_analysis/REPORT.md) |
| Team roles | Six atomic workflow roles; adjusted role profiles; within-team permutation and room bootstrap | Roles were persistent but flexible. Mean same-player profile similarity was 0.527 versus null 0.028; 46.9% retained the same atomic dominant role and 65.8% retained the same broad role family. | [Team-role report](../team_role_analysis/REPORT.md) |
| Spatial Exploration Diversity | Jensen–Shannon divergence of four player movement distributions; exact paired sign-flip tests and cohort-stratified BCa intervals | Second-half spatial differentiation increased on Grid 4 by 0.0730 and Grid 5 by 0.1147; both Holm-adjusted tests were strongly significant. | [Combined SED report](../combined_spatial_exploration_diversity/REPORT.md) |
| Combined post-survey thematic framework | Joint reading of 227 comments per item; mutually exclusive primary-category audit; source-preserving combined CSVs | Final frameworks contain 7 nonverbal, 8 effective-communication, and 8 coordination-challenge substantive themes, plus explicit response categories to cover nonanswers and ambiguous comments. | [Combined thematic report](../postsurvey_combined_0717_0723/combined_theme_framework_report.md) |

Combined proficiency/performance cautions:

- The results are associations, not causal effects of team composition.
- The large adjusted later-versus-earlier task difference was +95.5 points, but this is not a pure learning effect; practice, fatigue, elapsed time, carryover, and intervening Grid 8 are not separately identified.
- There was no clear sequence moderation or task-position moderation of the proficiency slopes.

The action-extraction total is 39,237 events from 0717 and 36,812 from 0723. The strict main-task contribution is 36,942 and 34,794 events, respectively; the remainder is labeled practice or a retained task-boundary record.

### 4.2 0717-specific analyses

| Analysis | Scope | Main result | Output |
|---|---|---|---|
| Proficiency composition | 29 rooms, 116 scores | Mean individual score 24.48; 35.3% scored zero. Teams were generally mixed; team mean and within-team SD were strongly correlated, `r = .742`. | [Proficiency composition](../proficiency_composition/analysis_report.md) |
| Proficiency-gap analysis | 29 teams; adjusted room-level and repeated-task models | Adjusted proficiency-gap coefficient 0.2, 95% CI [−84.9, 85.3]; average team proficiency, not dispersion, carried the clearer association. | [Proficiency gap](../proficiency_gap/analysis_report.md) |
| Grid 4 vs Grid 5 | 29 paired rooms with counterbalanced order | Order-balanced Grid-4 advantage +119.09 and later-vs-earlier difference +92.16; both `p < .001`. | [Grid comparison](../grid_score_comparison/analysis_report.md) |
| Initial 0717 spatial diversity | 29 rooms, whole-task, grid-specific, performance, and temporal analyses | Whole-session SED mean 0.1651; second-half increases on both main grids. Grid-5 performance association was suggestive but did not survive Holm correction. | [0717 SED report](../../datafiles/participant_exports0717final/spatial_exploration_diversity_report.md) |
| Speaking relationships | 29-room roster with cleaned speech; room-aware proficiency/personality models and 53 defined team-performance rows | No clear proficiency–speaking-share, effective-speaker-count–performance, or multiplicity-corrected personality association was detected. | [Revised speaking-relationships report](../speaking_relationships_effective_speaker_count/analysis_report.md) |
| Top speaker and proficiency | 27 rooms with positive main-task speech | Top speaker was in the highest-proficiency set in 11/27 rooms versus 28.7% tie-adjusted chance; one-sided `p = .118`, a weak tendency rather than clear evidence. | [Top-speaker report](../top_speaker_proficiency/analysis_report.md) |
| Separate post-survey thematic coding | 116 participants × 3 items | Multi-label, cohort-specific coded comments and theme counts | [0717 thematic report](../postsurvey_thematic_analysis/thematic_analysis_report.md) |

The completed speaking/personality analysis remains 0717-specific. A comparable 0723 demographics extract was added on July 31 and covers all 112 final participants, but the existing speech/personality models have not been rerun with it.

### 4.3 0723-specific analyses

| Analysis | Scope | Result | Output |
|---|---|---|---|
| Export validation | All 57 rooms | Completion, duplicate-participant, movement-coverage, and score/task consistency audits | [Validation report](../participant_exports0723_validation/analysis_report.md) |
| Post-survey and participation validation | 57 rooms, then primary 28-room cohort | Explicit hard-invalid union and sensitivity flags; 111/112 retained respondents | [Post-survey audit](../participant_exports0723_validation/postsurvey_audit/analysis_report.md) |
| Screening mapping | 112 final participants | Complete, timestamp-resolved mapping with no missing scores | [Proficiency mapping](../participant_exports0723_validation/proficiency_mapping/analysis_report.md) |
| Demographics/personality extract | 210 unique exported participants; 112/112 final participants covered | Newly available 21-column direct extract; no duplicate participant IDs | [0723 demographics](../../datafiles/participant_exports0723final/demographics.csv) |
| Separate post-survey thematic coding | 111 participants × 3 items | Cohort-specific matched/coded comments, theme counts, and examples | [0723 thematic report](../postsurvey_thematic_analysis_0723final/thematic_analysis_report.md) |
| Audio/speaking summary | 28-room roster; 23 rooms/66 tracks with retained transcript content | 3,115 final utterances and 7,562.05 speaker-seconds, with zero rows retained for missing speech | [0723 speaking summary](../speaking_time/participant_exports0723final_28_rooms_off_task_sparse_short_phrase_cleaned/room_grid_speaking_summary.csv) |

No separate 0723 personality/speaking model is present. The necessary demographics/personality extract is now available, but it arrived after the existing 0717-only model and has not yet been joined to the 0723 speaking summary or analyzed. The main proficiency/performance, action, role, and spatial results were analyzed in the combined 57-team dataset.

No 0723-only inferential speaking analysis and no combined 57-room inferential speaking analysis are present. The 0723 audio branch ends with the validated transcript and speaking-summary feature table.

## 5. Combined post-survey themes

The source-preserving combined corpus contains 227 comments for each of three items: 116 from 0717 and 111 from 0723. The three item-level CSVs contain only:

`dataset, roomId, participantId, item, value`

The framework was developed by inspecting both cohorts together and assigning every comment to exactly one internal primary category to test coverage and non-overlap. Those audit assignments were deliberately not written into the combined raw-comment CSVs.

### Nonverbal strategies: 7 substantive themes

1. Adaptive helping, gap-filling, and overlap avoidance
2. Emergent roles and station specialization
3. Resource staging and spatial provisioning
4. Sequential handoffs and action chains
5. Movement, location, and spatial cues
6. Visual monitoring and task-state inference
7. Routines, imitation, and shared rhythm

### Effective communication strategies: 8 substantive themes

1. Role division and task specialization
2. Observation-, action-, and need-led implicit coordination
3. Live verbal task updates, requests, and callouts
4. Spatial staging and material handoffs
5. General verbal/audio communication
6. Leadership and directive coordination
7. Strategy planning and knowledge sharing
8. Relational support and positive climate

### Coordination challenges: 8 substantive themes

1. Communication access and responsiveness breakdown
2. Role allocation and workflow structuring uncertainty
3. Game knowledge, controls, and strategy learning
4. Task duplication, interference, and missed coverage
5. Uneven participation and workload burden
6. Limited shared awareness and team orientation
7. Technical, audio, interface, and spatial barriers
8. Interpersonal friction and negative climate

Counts, boundary rules, response categories, and representative comments are in the [combined thematic report](../postsurvey_combined_0717_0723/combined_theme_framework_report.md). The uncoded combined files are:

- [nonverbal comments](../postsurvey_combined_0717_0723/nonverbal_strats_comments.csv)
- [effective-communication comments](../postsurvey_combined_0717_0723/effective_comm_strats_comments.csv)
- [coordination-challenge comments](../postsurvey_combined_0717_0723/coord_challenges_comments.csv)

## 6. Final, intermediate, and experimental outputs

### Use these as final/preferred products

- 0717 final transcript: `task_period_transcript_segments_29_rooms_sparse_reviewed.csv`
- 0723 final transcript: `task_period_transcript_segments_28_rooms_off_task_sparse_short_phrase_cleaned.csv`
- 0717 final speaking summary: `outputs/speaking_time/final_29_rooms_sparse_reviewed/`
- 0717 final speaking-balance metrics: `outputs/speaking_time/effective_speaker_count_29_rooms_sparse_reviewed/`
- 0723 final speaking summary: `outputs/speaking_time/participant_exports0723final_28_rooms_off_task_sparse_short_phrase_cleaned/`
- 0723 final proficiency mapping: `outputs/participant_exports0723_validation/proficiency_mapping/retained_28_room_proficiency_mapping.csv`
- Combined post-survey product: `outputs/postsurvey_combined_0717_0723/`
- Combined quantitative products: `combined_team_proficiency_performance`, `player_action_analysis`, `team_role_analysis`, and `combined_spatial_exploration_diversity`
- Revised speaking-relationship report: `speaking_relationships_effective_speaker_count`, with the original entropy metric retained as a comparison

### Treat these as intermediate or superseded

- transcript files labeled `30_rooms`, `pre_off_task`, `off_task_cleaned`, or `off_task_sparse_cleaned`;
- the root `outputs/speaking_time/room_grid_speaking_summary.csv`;
- pre-sparse 0717 speaking outputs under `final_29_rooms/`;
- earlier cohort-specific theme lists when presenting the final joint thematic framework;
- the original `speaking_relationships` folder when the revised effective-speaker-count version is available.

These remain useful provenance and should not be deleted.

### Treat these as diagnostic or experimental

- [`outputs/audio_study_coverage`](../audio_study_coverage): a 0717 raw 57-room metadata coverage audit, not the final 29-room speech analysis. It found 228 roster recordings, 156 fully covering the study interval, 72 boundary failures, and 28 with more than 10 seconds uncovered. It inspects metadata rather than decoding the media.
- [`outputs/vibevoice_demo`](../vibevoice_demo): a two-recording proof of concept, including one excluded room. It was not used in final study analysis.
- [`outputs/vibevoice_transcript_alignment`](../vibevoice_transcript_alignment): a later full alternative-ASR alignment covering the 57 final rooms. It contains 10,071 absolutely timed VibeVoice rows, of which 4,415 are labeled speech and 5,656 are acoustic events.
- [`outputs/vibevoice_whisperx_comparison`](../vibevoice_whisperx_comparison): a completed diagnostic comparison across 234 participant recordings in the 57 final rooms. Of 229 recordings overlapping a target task, WhisperX detected speech on 208 and VibeVoice on 102. This supports retaining the reviewed WhisperX corpus as the production source. Cross-system agreement is not ground-truth accuracy.

The two full-corpus VibeVoice folders are valuable method-validation assets, but they did not replace the reviewed WhisperX transcripts in the substantive speaking analyses.

## 7. Main slide-safe conclusions

These formulations are supported by the final reports:

- **Data preparation:** “We converted two raw DynamoDB study exports into participant-level survey, proficiency, movement, action, task, score, and audio-derived datasets, then applied documented room-validity rules.”
- **Final sample:** “The final combined analytic sample contained 57 four-person teams: 29 from 0717 and 28 from 0723, totaling 228 unique participants.”
- **Audio:** “Single-participant audio tracks were transcribed with WhisperX, aligned to absolute study time, restricted to practice and main-task windows, and manually reviewed using source audio and auditable removal ledgers.”
- **Performance:** “Average team proficiency showed a clear positive association with task performance; within-team proficiency dispersion did not show a clear adjusted association.”
- **Behavior:** “Across 71,736 main-task action events, players showed meaningful but flexible division of labor across layouts.”
- **Space:** “Teammates’ spatial movement patterns became more differentiated in the second half of both main layouts.”
- **Communication:** “Survey comments emphasized role division, implicit observation/action cues, verbal task updates, resource staging, and handoffs; common challenges involved communication breakdowns, role uncertainty, game learning, and duplicated or missed work.”
- **Speech:** “The available cleaned transcripts did not show a clear relationship between proficiency and speaking share, or between speaking balance and performance, in the 0717 cohort.”

## 8. Limitations and language to preserve

1. **Selection:** final cohorts are subsets of the exported rooms. Results apply to the retained cohorts, not automatically to every allocated room.
2. **0717 validity history:** the precise upstream logic for selecting the original 30 retained rooms is not fully reconstructed in one repository report.
3. **Speech missingness:** zero retained transcript duration is not proof that a participant was silent. Recording coverage, transcription, background noise, and review decisions all affect observed speech.
4. **Concurrent speech:** speaker-seconds are summed separately for each participant, so overlapping speakers can make the total exceed conversational wall-clock time.
5. **Task position:** later-versus-earlier contrasts are not pure learning effects.
6. **Causality:** proficiency composition, speaking, roles, and performance were observed, not experimentally manipulated as analysis exposures.
7. **Post-survey clustering:** comments are self-reports nested within rooms. Theme counts are descriptive primary-category counts, not independent inferential tests between collection dates.
8. **Text fidelity:** possible transcript corrections are logged but were not silently inserted.
9. **Batch interpretation:** 0717 and 0723 are acquisition batches, not experimental conditions.
10. **Grid 6:** Grid 6 is practice and is excluded from primary Grid-4/Grid-5 performance inference.
11. **Demographics:** comparable 0723 personality data are now available with complete final-cohort coverage, but all existing personality/speaking results remain 0717-only until a documented rerun is completed.
12. **Repository provenance:** many large data artifacts are not represented by ordinary Git history; the embedded reports, source hashes, run metadata, partition checks, and review-decision archives are the stronger provenance record.

## 9. Reproducibility map

Key scripts are in [`scripts`](../../scripts):

- extraction: `convert_dynamodb_json.py`, `extract_actual_player_info.py`, `extract_demographics.py`, `extract_game_scores.py`, `extract_postsurvey.py`, `extract_task_events.py`, `extract_player_move_csv.py`;
- validation/mapping: `audit_participant_exports.py`, `audit_postsurvey_room_validity.py`, `build_retained_proficiency_mapping.py`, `map_proficiency_scores_to_rooms.py`;
- audio/transcripts: `transcribe_whisperx.py`, `align_whisperx_transcripts.py`, `audit_transcript_quality.py`, the review-builder/application scripts, `calculate_room_grid_speaking.py`, and `calculate_speaking_time_evenness.py`;
- alternative-ASR validation: `align_vibevoice_transcripts.py`, `split_vibevoice_transcripts_by_room.py`, `filter_vibevoice_transcripts_to_tasks.py`, `filter_vibevoice_speaker_speech_by_room.py`, and `compare_vibevoice_whisperx.py`;
- actions/roles: `extract_player_actions.py`, `analyze_player_actions.py`, `analyze_team_roles.py`;
- performance/proficiency: `summarize_proficiency_composition.py`, `analyze_proficiency_gap.py`, `compare_grid_scores.py`, `analyze_combined_team_proficiency_performance.py`;
- space: `calculate_spatial_exploration_diversity.py`, `analyze_spatial_exploration_diversity_performance.py`, `analyze_spatial_exploration_diversity_temporal.py`, `analyze_combined_spatial_exploration_diversity.py`;
- speaking: `analyze_speaking_relationships.py`, `analyze_top_speaker_proficiency.py`;
- post-survey: `extract_valid_postsurvey_comments.py` and the completed thematic-analysis output folders.

Most final analysis folders contain their own reproduction command, model specification, input hashes, software metadata, and audit tables. Re-run commands should be executed from the repository root, and source CSV/JSON files should remain read-only.

## 10. Suggested handoff order

For someone taking over the project:

1. Read this report, the companion slide outline, and [`DATA_ASSET_INVENTORY.md`](DATA_ASSET_INVENTORY.md).
2. Use the canonical sample definitions in Section 2.
3. Start substantive interpretation with the four combined reports: proficiency/performance, player actions, team roles, and spatial diversity.
4. Use the combined post-survey theme framework rather than merging the older cohort-specific theme lists.
5. Use only the final cleaned transcript and speaking-summary paths listed in Section 6.
6. Consult removal ledgers and transcript review reports before changing any audio-cleaning decision.
7. Preserve intermediate files, source hashes, and review-decision archives as provenance.
