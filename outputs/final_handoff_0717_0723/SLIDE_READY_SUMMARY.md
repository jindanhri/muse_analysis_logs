# Slide-ready summary: 0717 and 0723 datasets

This outline is written so the bullets can be copied directly into presentation slides. Keep the detailed handoff report as backup for methods and questions.

## One-slide executive summary

**Title: From raw multimodal study exports to a validated 57-team analysis**

- Processed two large DynamoDB exports into roster, survey, proficiency, task, score, movement, action, and audio-derived datasets.
- Validated final cohorts: **29 rooms/116 participants from 0717** and **28 rooms/112 participants from 0723**.
- Transcribed per-player audio with WhisperX, aligned it to exact task windows, and applied audio-assisted human quality review.
- Built final combined datasets covering **57 teams, 228 participants, 114 main-task scores, 71,736 gameplay actions, and 442,772 strict-window movement events**.
- Completed analyses of proficiency/performance, player actions, team roles, spatial exploration, speaking behavior, and post-survey themes.
- Preserved source files, audit ledgers, hashes, intermediate outputs, and reproducible analysis reports.

**Bottom-line findings:** higher average team proficiency was associated with better performance; roles were persistent but flexible; teammates’ spatial patterns became more differentiated over time; communication relied on roles, observation, task updates, staging, and handoffs.

---

## Slide 1 — Project scope

**Title: Two multimodal data-collection batches**

- 0717 and 0723 each produced **57 target-task room exports**.
- Raw modalities included:
  - study events and task scores;
  - participant/session/room metadata;
  - screening proficiency;
  - player movement and gameplay actions;
  - post-survey responses;
  - one audio track per player/publisher.
- Goal: create a validated, analysis-ready dataset while preserving provenance and review decisions.

**Speaker note:** The 0723 main JSON contains four additional room IDs that never reached target task periods; “57 rooms” refers to the target-task export.

---

## Slide 2 — End-to-end preprocessing

**Title: Data-processing pipeline**

```text
Raw DynamoDB JSON
→ normalized JSON
→ structured CSV extraction
→ room/participant validity audit
→ canonical cohort selection
→ audio transcription and task alignment
→ manual transcript QC
→ derived behavioral and communication features
→ statistical and thematic analyses
```

- Source JSON/CSV files were read only.
- Half-open task windows, `[start, end)`, were used consistently.
- Final reports include checksums, run metadata, audit tables, and model diagnostics.

---

## Slide 3 — Structured data extraction

**Title: What was extracted from each batch**

| Product | 0717 | 0723 |
|---|---:|---:|
| Room rosters | 57 | 57 |
| Main-task score rows | 234 | 223 |
| Screening-score rows | 272 | 263 |
| Task-event rows | 468 | 446 |
| Movement rows | 362,528 | 324,234 |
| Post-survey item rows | 2,758 | 2,730 |
| Demographic records | 210 | 210 newly available |

- Generated grid-order summaries and participant movement heatmaps.
- Audited SNAP `active:false` patterns and post-survey completion.

**Speaker note:** These are full-export counts, not final analytic-cohort counts.

---

## Optional slide — How the data are organized

**Title: Data assets by processing level**

| Level | What we have | How it should be used |
|---|---|---|
| Raw | Four DynamoDB exports; 0723 MP4/egress files | Preserve unchanged |
| Normalized | Four unwrapped JSON exports; two screening participant subsets | Source for reproducible extraction |
| Direct extracts | Rosters, scores, task events, movement, survey, and demographics for both dates | Full-export modality tables; join to validity lists |
| Processed/QC | Heatmaps, SNAP audits, aligned transcripts, review ledgers | Quality control and provenance |
| Final analysis-ready | Cohort/proficiency mappings, final transcripts, speaking summaries, team/action/role/SED/comment data | Starting point for substantive analyses |
| Results | Model tables, tests, figures, and reports | Reporting and interpretation |

**Speaker note:** Full-export files still contain excluded or incomplete rooms. Final analysis should begin with a canonical mapping or a cohort-restricted derived table.

---

## Slide 4 — Validated analytic cohorts

**Title: From exported rooms to the final sample**

| Cohort | Final rooms | Participants | Grid 4→5 | Grid 5→4 | Survey respondents |
|---|---:|---:|---:|---:|---:|
| 0717 | 29 | 116 | 13 | 16 | 116 |
| 0723 | 28 | 112 | 13 | 15 | 111 |
| **Combined** | **57** | **228** | **26** | **31** | **227** |

- 0717: canonical 30-room mapping, then explicit removal of `JM7dHcNmL`.
- 0723: excluded 23 incomplete rooms, five rooms with sustained pre-terminal inactivity, and one additional hard-invalid room.
- 0723 screening proficiency used the latest full Grid-3 attempt at or before room start; all 112 participants mapped successfully.
- One retained 0723 participant in `fuphCpn-4` did not submit the post-survey.

**Speaker note:** The original reason for selecting the 0717 30-room mapping is not fully reconstructed in a single repository report.

---

## Slide 5 — Audio preprocessing

**Title: Per-player audio to task-aligned transcripts**

```text
LiveKit MP4 + egress metadata
→ WhisperX large-v3, English, forced alignment
→ absolute timestamps from recording start
→ participant/room metadata enrichment
→ positive overlap with Grid 6, 4, and 5 windows
→ audio-assisted keep/remove/defer review
```

- No diarization: each recording already represented one player/publisher.
- Review clips were created as mono 16-kHz WAV files with context.
- Original audio and original transcript text were not overwritten.
- Possible wording corrections were logged separately rather than silently inserted.

---

## Slide 6 — Audio quality-control funnel

**Title: Auditable transcript cleaning**

| Stage | 0717 | 0723 |
|---|---:|---:|
| Raw aligned segments | 8,514 | 8,192 |
| All-room task-period segments | 7,537 | 7,189 |
| Final-cohort source rows | 5,522 | 3,962 |
| Human-reviewed removals | 2,352 | 847 |
| **Final retained rows** | **3,170** | **3,115** |
| Retained speaker-seconds | 7,742.91 | 7,562.05 |

- 0717 removals: primary quality, off-task, short phrase, one whole-room exclusion, and sparse-speaker review.
- 0723 removals: off-task, sparse-speaker, and expanded short-phrase review.
- Every final source corpus partitions exactly into retained plus removed rows.

**Important caveat:** no retained transcript is not the same as confirmed silence.

---

## Slide 7 — Analysis-ready multimodal data

**Title: Final combined quantitative dataset**

- **57 teams / 228 participants**
- **114 main-task performance scores**: Grid 4 and Grid 5
- **71,736 strict-window player actions**
- **442,772 strict-window movement records**
- **6,285 retained transcript utterances**, with zero-filled roster summaries
- **681 post-survey comments** across the three focal questions

Derived features included:

- team mean and within-team SD of proficiency;
- action and item-unit counts;
- atomic and broad workflow roles;
- Spatial Exploration Diversity;
- speaking seconds, share, active-speaker count, Shannon evenness, and effective speaker count;
- mutually exclusive post-survey primary-theme frameworks.

---

## Slide 8 — Proficiency and performance

**Title: Average team proficiency mattered more than proficiency dispersion**

- Team mean proficiency: **+145.5 score points per between-team SD**
  - 95% CI **[109.7, 181.4]**, `p < .001`
- Within-team proficiency SD: **−5.0 points**
  - 95% CI **[−39.3, 29.3]**, `p = .771`
- Mean × SD interaction: no clear evidence, `p = .384`.
- Later tasks scored higher by about **95.5 points**, but this is not a pure learning effect.

**Slide-safe interpretation:** Teams with higher average screening proficiency tended to perform better; greater within-team proficiency disparity did not show a clear adjusted association.

**Suggested visual:** [proficiency/performance associations](../combined_team_proficiency_performance/figures/fig_02_proficiency_performance_associations.png)

---

## Slide 9 — Player actions and team roles

**Title: Division of labor was persistent but flexible**

- Main-task action events: **71,736**
- Logged pickup dominated: **41,850 events, 58.3%**
- Corrected a key payload issue:
  - separated true source pickups from **7,298 tabletop set-downs** also logged as `pickup`.
- Defined six workflow roles:
  - supply;
  - tabletop handoff;
  - onion preparation;
  - soup cooking;
  - steak cooking;
  - delivery.
- Same-player role-profile similarity: **0.527** versus permutation null **0.028**, `p < .0001`.
- Same dominant atomic role: **46.9%** of players.
- Same broad role family: **65.8%**.

**Suggested visual:** [role persistence versus null](../team_role_analysis/figures/fig_06_persistence_vs_null.png)

---

## Slide 10 — Spatial exploration

**Title: Teammates became more spatially differentiated over time**

- Spatial Exploration Diversity used mean pairwise Jensen–Shannon divergence across four player movement distributions.
- Pooled whole-session SED: **0.1574**
- Second-half increase:
  - Grid 4: **+0.0730**
  - Grid 5: **+0.1147**
- Both Holm-adjusted tests were strongly significant.
- The direction replicated across the 0717 and 0723 acquisition batches.

**Slide-safe interpretation:** As tasks progressed, teammates increasingly occupied different spatial niches, consistent with emerging spatial division of labor.

**Suggested visual:** [paired first/second-half SED](../combined_spatial_exploration_diversity/temporal_half_paired_sed.png)

---

## Slide 11 — Post-survey thematic analysis

**Title: How teams said they communicated and coordinated**

Combined corpus:

- 227 comments per item;
- 116 from 0717 and 111 from 0723;
- 681 comments across three focal questions.

**Nonverbal strategies — 7 themes**

- adaptive helping and gap-filling;
- emergent roles;
- resource staging;
- sequential handoffs;
- movement/spatial cues;
- visual monitoring;
- routines and shared rhythm.

**Effective communication — 8 themes**

- role division;
- implicit observation/action cues;
- live verbal updates;
- staging and handoffs;
- general voice communication;
- leadership;
- strategy/knowledge sharing;
- relational support.

**Coordination challenges — 8 themes**

- communication breakdown;
- role/workflow uncertainty;
- game/control learning;
- duplication and missed coverage;
- uneven participation;
- limited shared awareness;
- technical/spatial barriers;
- interpersonal friction.

**Speaker note:** Categories are mutually exclusive primary themes within each item; counts are descriptive, not independent tests between collection dates.

---

## Slide 12 — Speech relationships

**Title: Exploratory 0717 speech findings were inconclusive**

- +10 proficiency points relative to teammates:
  - **+2.03 percentage points speaking share**
  - 95% CI **[−1.30, 5.37]**
- +1 effective speaker:
  - **−37.5 performance points**
  - 95% CI **[−156.4, 81.4]**
- No TIPI-compatible personality association survived correction in the completed 0717 analysis.
- Top speaker was also highest-proficiency in **11/27 rooms**:
  - 40.7% observed versus 28.7% tie-adjusted chance;
  - one-sided `p = .118`.

**Slide-safe interpretation:** The cleaned 0717 speech data did not provide clear evidence that proficiency predicted speaking share or that more balanced speaking predicted better performance.

**Important scope note:** no 0723-only or combined inferential speech model has been completed.

**New-data note:** the 0723 demographics/personality extract now covers all 112 final participants, so a 0723 or combined personality–speech rerun is possible but remains unfinished.

---

## Slide 13 — Final handoff and limitations

**Title: What is final, and what remains open**

Final/preferred:

- validated 29-room 0717 and 28-room 0723 cohorts;
- final sparse-reviewed 0717 transcript;
- final off-task/sparse/short-phrase-reviewed 0723 transcript;
- final speaking summaries with zero-filled roster rows;
- combined proficiency/performance, action, role, spatial, and post-survey analyses.

Do not present as final:

- transcript/speaking files labeled `30_rooms`, `pre_off_task`, `off_task_cleaned`, or `off_task_sparse_cleaned`;
- the original top-level speaking summary that still includes `JM7dHcNmL`;
- the two-recording VibeVoice demonstration or the full VibeVoice alignment as the production speech corpus.

Method-validation asset:

- A full 57-room VibeVoice-versus-WhisperX audit was also completed. WhisperX detected speech on 208/229 eligible participant recordings versus 102/229 for VibeVoice, supporting the reviewed WhisperX corpus as the production source.

Limitations to retain:

- selected final cohorts;
- incomplete documentation of the original 0717 57→30 decision;
- transcript missingness is not confirmed silence;
- performance and communication results are associations;
- task-position effects are not pure learning;
- 0723 demographics/personality data are now available, but existing personality–speech results remain 0717-only.
- Raw 0723 MP4s were audited on July 30 but the local `0723recordings/` directory is absent from the July 31 workspace; recording URLs and metadata remain available for restoration.

---

## Best existing figures for slides

1. [Combined proficiency and performance distributions](../combined_team_proficiency_performance/figures/fig_01_distributions.png)
2. [Proficiency/performance associations](../combined_team_proficiency_performance/figures/fig_02_proficiency_performance_associations.png)
3. [Paired Grid-4/Grid-5 performance](../combined_team_proficiency_performance/figures/fig_03_paired_grid_performance.png)
4. [Main-task action distributions](../player_action_analysis/figures/fig_01_action_distributions_two_tasks.png)
5. [Atomic role persistence](../team_role_analysis/figures/fig_02_atomic_role_persistence.png)
6. [Team division of labor](../team_role_analysis/figures/fig_05_team_division_of_labor.png)
7. [Role persistence versus null](../team_role_analysis/figures/fig_06_persistence_vs_null.png)
8. [First-half versus second-half spatial diversity](../combined_spatial_exploration_diversity/temporal_half_paired_sed.png)
9. [Spatial-diversity time-window trends](../combined_spatial_exploration_diversity/time_window_sed_trends.png)
10. [Room heatmap gallery](../combined_spatial_exploration_diversity/room_half_heatmap_gallery.html)
