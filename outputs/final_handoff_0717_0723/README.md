# Final README: 0717 and 0723 data handoff

**Last checked:** July 31, 2026  
**Scope:** extraction, validation, audio processing, analysis-ready data, completed analyses, and final reporting materials for the 0717 and 0723 study batches.

This folder is the main handoff entry point. The repository's root `README.md` documents general software usage; this README documents the actual study data and completed research work.

## Final study scope

| Measure | 0717 | 0723 | Combined |
|---|---:|---:|---:|
| Target-task rooms in full roster | 57 | 57 | 114 dataset-room records |
| Final valid rooms | 29 | 28 | **57 teams** |
| Final participants | 116 | 112 | **228 participants** |
| Final post-survey respondents | 116 | 111 | **227 respondents** |
| Final cleaned WhisperX rows | 3,170 | 3,115 | **6,285 utterances** |
| Strict Grid-4/Grid-5 movement rows | 226,645 | 216,127 | **442,772** |
| Strict Grid-4/Grid-5 action rows | 36,942 | 34,794 | **71,736** |

Canonical cohort rules:

- **0717:** use the authoritative 30-room proficiency mapping and exclude `JM7dHcNmL`, leaving 29 rooms and 116 participants.
- **0723:** use the documented primary validity rule, leaving 28 rooms and 112 participants.
- **Combined:** use cohort plus room ID as the team key; the two final cohorts contain no overlapping room or participant IDs.

## Handoff documents

1. [Data asset inventory](DATA_ASSET_INVENTORY.md) — organized map of raw, normalized, extracted, processed, analysis-ready, result, and experimental data.
2. [Detailed processing and analysis handoff](FINAL_DATA_PROCESSING_AND_ANALYSIS_HANDOFF.md) — methods, exact preprocessing funnels, completed analyses, findings, and limitations.
3. [Slide-ready summary](SLIDE_READY_SUMMARY.md) — presentation outline, slide-safe language, and links to existing figures.
4. [Machine-readable data inventory](data_asset_inventory.csv) — file-level metadata, size, rows, grain, status, use, and cautions.
5. [Machine-readable artifact inventory](artifact_inventory.csv) — shorter index of the principal reports and final products.

For exact model specifications or inferential statistics, the report inside each analysis output folder takes precedence over summaries here.

## How the data are organized

| Layer | Meaning | Examples |
|---|---|---|
| Raw source | Original export/media; preserve unchanged | DynamoDB-wrapped JSON, MP4, LiveKit egress metadata |
| Normalized/processed | Converted, filtered, aligned, reviewed, or visualized source data | Unwrapped JSON, screening subsets, aligned transcripts, removal ledgers, heatmaps |
| Direct extract | Focused modality table, usually covering the full export | Rosters, demographics, scores, task events, movements, post-survey items |
| Canonical analysis-ready | Validity-filtered or feature-engineered data for a stated analysis | Final mappings, reviewed transcripts, speaking summaries, actions, roles, SED, combined comments |
| Analysis result | Statistical endpoint or reporting product | Coefficient tables, tests, figures, reports |
| Experimental/diagnostic | Validation or development artifact, not the production analytic source | VibeVoice comparison, coverage audits, transcript intermediates |

```text
RAW SOURCE
    ↓
NORMALIZED / PROCESSED SOURCE
    ↓
DIRECT EXTRACTS
    ↓ apply canonical room and participant rules
ANALYSIS-READY DATA
    ↓
RESULT TABLES, FIGURES, AND REPORTS
```

## Main source and extract folders

### 0717

[`datafiles/participant_exports0717final`](../../datafiles/participant_exports0717final) contains:

- raw and normalized main/screening JSON;
- a screening subset restricted to actual main-study participants;
- 57-room roster, score, grid-order, task-event, movement, and post-survey extracts;
- 210-row demographics/personality extract;
- authoritative 30-room proficiency mapping;
- movement heatmaps and SNAP inactivity diagnostics;
- transcript alignment, review decisions, final cleaned transcript, and removal ledger;
- the earlier 0717-only spatial-diversity branch.

### 0723

[`datafiles/participant_exports0723final`](../../datafiles/participant_exports0723final) contains:

- raw and normalized main/screening JSON;
- a screening subset restricted to actual main-study participants;
- 57-room roster, score, grid-order, task-event, movement, and post-survey extracts;
- a **new July 31 demographics/personality extract** with 210 unique participants and 21 columns;
- movement heatmaps and SNAP inactivity diagnostics;
- transcript alignment, review decisions, final cleaned transcript, and removal ledger.

The new 0723 demographics file covers **112/112 final participants**. Its availability does not mean the downstream personality/speaking models have been rerun; all existing personality–speech results remain 0717-only.

## Canonical files to use

| Goal | Recommended starting file |
|---|---|
| Final 0717 participant proficiency | [Combined participant proficiency file](../combined_team_proficiency_performance/data/combined_individual_proficiency_long.csv), filtered to `cohort == 0717` |
| Final 0723 rooms | [Remaining primary task orders](../participant_exports0723_validation/postsurvey_audit/remaining_primary_task_orders.csv) |
| Final 0723 proficiency | [Retained 28-room mapping](../participant_exports0723_validation/proficiency_mapping/retained_28_room_proficiency_mapping.csv) or [participant-long mapping](../participant_exports0723_validation/proficiency_mapping/participant_proficiency_mapping_long.csv) |
| Team proficiency/performance | [Combined team analysis](../combined_team_proficiency_performance/data/combined_team_analysis.csv) |
| Room-grid scores | [Combined long task scores](../combined_team_proficiency_performance/data/combined_task_scores_long_grids_4_5_6.csv) |
| 0717 demographics | [0717 demographics](../../datafiles/participant_exports0717final/demographics.csv) |
| 0723 demographics | [0723 demographics](../../datafiles/participant_exports0723final/demographics.csv) |
| 0717 reviewed speech text | [Final 0717 transcript](../../datafiles/participant_exports0717final/transcript_alignment/task_period_transcript_segments_29_rooms_sparse_reviewed.csv) |
| 0723 reviewed speech text | [Final 0723 transcript](../../datafiles/participant_exports0723final/transcript_alignment/task_period_transcript_segments_28_rooms_off_task_sparse_short_phrase_cleaned.csv) |
| 0717 speech quantity | [Final 0717 speaking summary](../speaking_time/final_29_rooms_sparse_reviewed/room_grid_speaking_summary.csv) |
| 0723 speech quantity | [Final 0723 speaking summary](../speaking_time/participant_exports0723final_28_rooms_off_task_sparse_short_phrase_cleaned/room_grid_speaking_summary.csv) |
| Player actions | [Action-level extract](../player_action_extraction/player_actions.csv) or [zero-filled player-task counts](../player_action_analysis/player_action_counts_by_task.csv) |
| Workflow roles | [Player-task role profiles](../team_role_analysis/player_task_role_profiles.csv) and [role persistence](../team_role_analysis/player_role_persistence.csv) |
| Spatial differentiation | [Combined SED room data](../combined_spatial_exploration_diversity/spatial_exploration_diversity_combined.csv) and [temporal halves](../combined_spatial_exploration_diversity/spatial_exploration_diversity_combined_temporal_halves.csv) |
| Combined survey comments | [Nonverbal](../postsurvey_combined_0717_0723/nonverbal_strats_comments.csv), [effective communication](../postsurvey_combined_0717_0723/effective_comm_strats_comments.csv), and [coordination challenges](../postsurvey_combined_0717_0723/coord_challenges_comments.csv) |
| Combined theme definitions | [Theme framework](../postsurvey_combined_0717_0723/theme_framework.csv) |

## Production audio data

Production speech features use **WhisperX 3.8.6, `large-v3`, English, and forced alignment**. Each source recording is one participant/publisher track, so production transcription did not use diarization.

Final transcript partitions are exact:

- 0717: `5,522 source = 3,170 retained + 2,352 removed`;
- 0723: `3,962 source = 3,115 retained + 847 removed`.

Every removal is represented in an audit ledger. Retained text was not silently rewritten, and raw source files were not modified.

Current media availability:

- 0717 raw MP4 media are external to this repository.
- The `0723recordings/` directory was audited on July 30 as 241 MP4s and 240 egress JSON files, but it is **not present in the July 31 workspace**. Recording locations remain in the normalized JSON and recording metadata, so the media can be restored or re-downloaded before audio replay.
- Both external WhisperX result trees remain present under `/home/jindanhuang/Documents/muse_data_jindan/`.

Zero retained transcript duration is not confirmed silence. It can reflect recording coverage, empty ASR output, background-media removal, or uncertain transcription.

## Completed analyses

Preferred combined analyses:

- [Team proficiency and performance](../combined_team_proficiency_performance/analysis_report.md)
- [Player-action extraction](../player_action_extraction/REPORT.md) and [action distributions](../player_action_analysis/REPORT.md)
- [Team-role persistence](../team_role_analysis/REPORT.md)
- [Combined Spatial Exploration Diversity](../combined_spatial_exploration_diversity/REPORT.md)
- [Combined post-survey framework](../postsurvey_combined_0717_0723/combined_theme_framework_report.md)

Completed 0717-specific analyses:

- proficiency composition and proficiency-gap models;
- Grid-4 versus Grid-5 score comparison;
- speaking relationships, effective speaker count, and top-speaker proficiency;
- earlier 0717-only spatial-diversity analyses;
- cohort-specific post-survey thematic coding.

Completed 0723-specific work:

- room/participant validity audit and canonical proficiency mapping;
- post-survey matching and cohort-specific thematic coding;
- final transcript cleaning and speaking-summary feature extraction.

There is still **no 0723-only or combined inferential speaking analysis**. The new 0723 demographics file now makes a documented 0723/combined personality–speech rerun possible, but that work is not yet complete.

## Main findings already supported

- Higher **average team proficiency** was clearly associated with higher performance; within-team proficiency dispersion was not clearly associated after adjustment.
- Player roles were **persistent but flexible** across the two layouts.
- Teammates' movement distributions became **more spatially differentiated** in the second half of both main grids.
- Post-survey comments emphasized roles, implicit observation/action cues, live task updates, staging, and handoffs; common challenges involved communication breakdown, role uncertainty, learning, and duplicated or missed work.
- The completed 0717 speech analyses did not provide clear evidence that proficiency predicted speaking share or that more balanced speaking predicted performance.

Use the detailed reports for estimates, intervals, p-values, model scope, and interpretation limits.

## Experimental and intermediate data

VibeVoice assets are method-validation data, not the production speech corpus:

- [Two-recording demo](../vibevoice_demo/README.md)
- [Full 57-room alternative-ASR alignment](../vibevoice_transcript_alignment)
- [VibeVoice-versus-WhisperX comparison](../vibevoice_whisperx_comparison/REPORT.md)

In the full comparison, WhisperX detected speech on 208/229 eligible participant recordings, versus 102/229 for VibeVoice. Agreement between systems is not ground-truth accuracy, but the coverage audit supports retaining reviewed WhisperX as the production source.

Do not substitute these intermediate files for the canonical transcripts:

- files labeled `30_rooms`;
- 0717 `29_rooms_cleaned` before sparse review;
- 0723 `pre_off_task`, `off_task_cleaned`, or `off_task_sparse_cleaned` files;
- the old top-level `outputs/speaking_time/room_grid_speaking_summary.csv`;
- the original `outputs/speaking_relationships` folder when the revised effective-speaker-count report is intended.

Keep these files for provenance; do not delete them solely because they are not final.

## Known gaps and next steps

1. Restore or re-download the 0723 raw media tree before future source-audio review.
2. If desired, rerun personality/speaking analyses for 0723 and the combined cohort using the newly available 0723 demographics file.
3. Preserve the caveat that the original 0717 selection from 57 rooms to the authoritative 30-room mapping is not fully documented in one report.
4. A standalone participant-preserving final 29-room 0717 mapping does not exist in the original data folder; use the combined participant-long file or explicitly apply the `JM7dHcNmL` exclusion.
5. Preserve raw JSON, normalized JSON, final transcript removal ledgers, review decisions, source hashes, and run metadata.

## Source-of-truth order

When two files appear to conflict, use this order:

1. canonical cohort mappings and final transcript filenames listed above;
2. per-analysis report and run metadata;
3. exact machine-readable analytic table used by that report;
4. this README and the detailed handoff summaries;
5. intermediate, diagnostic, and experimental artifacts.

