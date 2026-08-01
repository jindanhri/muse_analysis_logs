# Within-team action roles and cross-task persistence

## Executive answer

The 57 retained teams show **clear but incomplete persistence in division
of labor** across the two main layouts. Using six narrowly defined process
roles, the mean same-player profile similarity was
**0.527** (room-bootstrap 95% CI
[0.442,
0.603]), compared with a
within-team permutation null mean of
0.028
(`p` < .0001).

The forced dominant atomic role stayed the same for
**107/228 players
(46.9%)**, versus a
within-team null mean of
24.0%.
When the six stages are collapsed into three broad families, agreement rises
to **150/228
(65.8%)**. That
difference is substantive: broad labels can hide switches between supply,
handoff, cooking, and delivery stages.

The answer is therefore **persistent but flexible roles**, not universally
fixed roles. 91 players retained the same dominant atomic
role while meeting the conservative strong-specialization rule in both tasks,
and only 55 retained exactly the same nonempty set of strong
atomic roles.

## Step 1 — Scope and within-team action distribution

The analysis covers **228 players in 57 four-person
teams**, two task layouts per player, and **71,736**
strict-window actions. Grid 4 and Grid 5 are layouts rather than chronological
Task 1/Task 2: 26 rooms performed Grid 4 first and
31 performed Grid 5 first.

| Logged action | Events | Player team-share median [IQR] | Median top-player share | Median effective contributors | Adjusted-share ρ across grids | Same adjusted leader |
| --- | --- | --- | --- | --- | --- | --- |
| Logged pickup | 41,850 | 24.5% [17.6, 32.6] | 36.8% | 3.53 | 0.29 | 24/57 |
| Drop | 11,688 | 25.0% [17.0, 33.0] | 36.7% | 3.46 | 0.329 | 21/57 |
| Cooking start | 12,092 | 24.8% [16.1, 32.9] | 38.7% | 3.3 | 0.451 | 26/57 |
| Cooking cancel | 457 | 0.0% [0.0, 50.0] | 66.7% | 1.8 | 0.161 | 21/51 |
| Deliver | 5,649 | 21.1% [10.5, 37.0] | 50.5% | 2.64 | 0.59 | 31/57 |

The equal-share benchmark is 25%. Delivery is the most concentrated productive
action: the median team's top deliverer performs about half of deliveries, and
the median effective number of deliverers is well below four. Pickup, drop,
and cooking-start work are more distributed. `cooking_cancel` is sparse and is
treated as a rework diagnostic, not as a productive role.

Total workload share itself is highly persistent across grids
(Spearman ρ = 0.868). This is why role inference below adjusts for
each player's overall activity rather than calling the busiest player a
specialist in every action.

## Step 2 — Operational role definitions

Every productive event is assigned to exactly one atomic process role:

| Atomic role | Event rule | Events | Share |
| --- | --- | --- | --- |
| Supply | Spawner pickup | 16,142 | 22.6% |
| Tabletop handoff | Tabletop pickup or set-down | 14,230 | 20.0% |
| Onion prep | Chopping-board load/start/retrieval | 17,802 | 25.0% |
| Soup cooking | Stove load/start/retrieval | 5,547 | 7.8% |
| Steak cooking | Frying-pan load/start/retrieval | 11,909 | 16.7% |
| Delivery | Deliver action | 5,649 | 7.9% |

Raw `pickup` is deliberately not treated as one role. Spawner pickups become
supply, station pickups stay with that station, and tabletop pickups or
set-downs become handoff. This prevents the **7,298 tabletop
set-down events logged as `pickup`** from being misinterpreted as acquisition.

The six roles sum to **71,279 events**. The remaining
**457 `cooking_cancel` events** are all preserved in
the action tables but excluded from role construction. The coarse sensitivity
families are soup production (23,349 events),
steak production (11,909), and service/logistics
(36,021).

For player *i*, role *k*, and team-task *t*, the no-specialization expectation
is:

`expected = player total × team role total / team total`.

The main role fingerprint is the adjusted residual from this expectation.
The CSVs also retain raw count, within-team contribution share, revealed
comparative advantage (RCA = observed/expected), and smoothed log2 enrichment.

## Step 3 — Is there division of labor within teams?

The six-role player-by-role tables have median Cramér's V
**0.336** (IQR
0.269–0.398) across 114
team-tasks. The three-family version has median
**0.361** (IQR
0.259–0.440).
These are descriptive effect sizes, not naïve event-level significance tests,
because kitchen actions are sequential and mechanically related.

The result means roles are neither perfectly equal nor monopolized by one
player. Teams vary substantially, which is visible in Figure 5 and in
`team_task_division_of_labor.csv`.

## Step 4 — Do players keep the same role across tasks?

### Continuous role-profile stability

| Atomic role | Grid 4–5 Pearson r | Room-bootstrap 95% CI | Grid 4 dominant | Retained | Retention |
| --- | --- | --- | --- | --- | --- |
| Supply | 0.465 | [0.259, 0.636] | 18 | 7 | 38.9% |
| Tabletop handoff | 0.27 | [0.137, 0.401] | 26 | 9 | 34.6% |
| Onion prep | 0.569 | [0.427, 0.688] | 76 | 39 | 51.3% |
| Soup cooking | 0.634 | [0.52, 0.731] | 29 | 6 | 20.7% |
| Steak cooking | 0.694 | [0.594, 0.781] | 58 | 43 | 74.1% |
| Delivery | 0.634 | [0.522, 0.73] | 21 | 3 | 14.3% |

Continuous specialization correlations are strongest for steak cooking,
delivery, soup cooking, and onion preparation; handoff and supply are more
flexible. The mean six-role cosine similarity is far above the within-team
shuffled null. A separate null that matches Grid 5 players across rooms while
preserving cohort and player slot also has mean
0.022
(95% range
[-0.058,
0.102];
`p` < .0001).

Dominant atomic-role agreement is similar in both task sequences:
Grid 4 first 47/104
(45.2%) and Grid 5
first 60/124
(48.4%).
By stable player slot, agreement ranges from
35.1% to
52.6%.

### Forced dominant labels

Atomic dominant-role agreement is
46.9%
(room-bootstrap 95% CI
39.5–
53.9%),
with Cohen's κ = 0.317. Coarse-family
agreement is
65.8%
(κ = 0.462). The continuous profile is
the primary result; a dominant label discards legitimate multi-role behavior.

## Step 5 — How many roles does a player have?

There are two different answers.

**Behavioral coverage** counts every stage with at least one action. Per task:
1: 2 (0.4%); 2: 6 (1.3%); 3: 12 (2.6%); 4: 64 (14.0%); 5: 90 (19.7%); 6: 282 (61.8%). In particular,
282/456 player-task rows (61.8%) touched all six
stages. Most players therefore do not perform only one kind of work.

**Strong specialization breadth** uses a conservative descriptive rule:
at least 5 actions, RCA ≥
1.25, and adjusted residual ≥
1.96. It is not treated as an event-level
hypothesis test.

Per task:

| Number of roles | Count | Percent |
| --- | --- | --- |
| 0 | 60 | 13.2% |
| 1 | 150 | 32.9% |
| 2 | 211 | 46.3% |
| 3 | 34 | 7.5% |
| 4 | 1 | 0.2% |

Across either task (the union of strong roles):

| Number of roles | Count | Percent |
| --- | --- | --- |
| 0 | 9 | 3.9% |
| 1 | 38 | 16.7% |
| 2 | 112 | 49.1% |
| 3 | 53 | 23.2% |
| 4 | 15 | 6.6% |
| 5 | 1 | 0.4% |

Roles retained in both tasks (the intersection):

| Number of roles | Count | Percent |
| --- | --- | --- |
| 0 | 93 | 40.8% |
| 1 | 79 | 34.6% |
| 2 | 55 | 24.1% |
| 3 | 1 | 0.4% |

Thus the typical player participates in five or six stages but shows strong
relative specialization in roughly one or two stages per task. Across both
tasks, the most common distinct-role count is two (112/228);
93/228 players have no role that clears the conservative
threshold in both layouts, while
135
/228 retain at least one.

### Threshold sensitivity

| RCA threshold | Per task: roles → n (%) | Ever across tasks: roles → n (%) | Persistent: roles → n (%) |
| --- | --- | --- | --- |
| 1.15 | 0: 58 (12.7%); 1: 138 (30.3%); 2: 217 (47.6%); 3: 42 (9.2%); 4: 1 (0.2%) | 0: 9 (3.9%); 1: 35 (15.4%); 2: 110 (48.2%); 3: 56 (24.6%); 4: 17 (7.5%); 5: 1 (0.4%) | 0: 89 (39.0%); 1: 75 (32.9%); 2: 61 (26.8%); 3: 3 (1.3%) |
| 1.25 | 0: 60 (13.2%); 1: 150 (32.9%); 2: 211 (46.3%); 3: 34 (7.5%); 4: 1 (0.2%) | 0: 9 (3.9%); 1: 38 (16.7%); 2: 112 (49.1%); 3: 53 (23.2%); 4: 15 (6.6%); 5: 1 (0.4%) | 0: 93 (40.8%); 1: 79 (34.6%); 2: 55 (24.1%); 3: 1 (0.4%) |
| 1.5 | 0: 114 (25.0%); 1: 183 (40.1%); 2: 145 (31.8%); 3: 14 (3.1%) | 0: 23 (10.1%); 1: 72 (31.6%); 2: 99 (43.4%); 3: 30 (13.2%); 4: 4 (1.8%) | 0: 121 (53.1%); 1: 76 (33.3%); 2: 30 (13.2%); 3: 1 (0.4%) |

The exact role count is threshold-dependent, so the report presents the full
sensitivity rather than a single count as ground truth.

## Step 6 — Interpretation for the research questions

1. **Do players have fixed roles?** There is statistically clear, moderate
   player–team/slot role persistence beyond within-team exchangeability. It is
   not complete: 121
   players change their forced atomic dominant label.
2. **Does the role stay the same across tasks?** Often, but not always.
   Fine-grained dominant roles persist for
   46.9% of players;
   the broader family persists for
   65.8%.
3. **How many roles does a player have?** Most touch five or six stages, while
   the conservative specialization rule identifies one or two strong roles
   for most player-tasks. Across both tasks, players most often show two
   distinct strong atomic roles.

The best characterization is **stable tendencies with flexible gap-filling**,
not rigid one-player/one-role assignments.

## Limitations and claims not supported

- Participant identity, player slot, and team membership are unchanged across
  the two layouts. The analysis can establish a persistent
  **player–team/slot profile**, but cannot separate personal preference from
  local spatial affordances or team coordination, and cannot predict behavior
  in a new team.
- Dominant roles are relative within a team. A "dominant onion-prep" player is
  the most enriched relative to their workload, not necessarily the player
  with the largest raw count.
- Each logged action receives equal weight. The results measure action
  ownership, not time spent, and a station workflow can generate multiple
  actions for one food item.
- The six-role taxonomy is process-based. The three-family sensitivity shows
  how coarsening mechanically raises apparent stability.
- The analysis aggregates each approximately ten-minute task. Temporal halves
  were not used to define roles because midpoint cuts can split cooking chains
  and amplify sparse counts. This report therefore does not claim that a
  player never switches moment-to-moment within a task.
- 5 player-task rows contain fewer than 10 productive
  actions. They are retained and visible; the minimum-count and residual
  criteria limit fragile role assignments.

## Figures

![Within-team action shares](figures/fig_01_within_team_action_shares.png)

![Atomic role persistence](figures/fig_02_atomic_role_persistence.png)

![Dominant-role transitions](figures/fig_03_dominant_role_transitions.png)

![Role breadth](figures/fig_04_role_breadth.png)

![Team division of labor](figures/fig_05_team_division_of_labor.png)

![Observed persistence versus null](figures/fig_06_persistence_vs_null.png)

PNG and vector PDF versions are provided for every figure.

## Reproducible output files

- Source: `outputs/player_action_extraction/player_actions.csv`.
- `player_task_role_profiles.csv`: six-role counts and normalized metrics.
- `player_task_role_family_profiles.csv`: three-family sensitivity profiles.
- `player_task_action_shares.csv`: within-team shares for all five actions.
- `player_role_persistence.csv`: paired player results and role-set
  intersections/unions.
- `within_team_action_distribution.csv`: action-share and leader summaries.
- `role_specific_stability.csv`: role correlations, CIs, and retention.
- `role_persistence_summary.csv`: cosine/agreement null tests and bootstrap CIs.
- `dominant_role_transitions.csv`: Grid 4→5 and chronological transitions.
- `role_breadth_distribution.csv`: coverage and threshold sensitivity.
- `team_task_division_of_labor.csv`: team-task Cramér's V.
- `team_division_of_labor_summary.csv`: aggregate and paired-grid summaries.
- `atomic_role_item_counts.csv`: items observed within each atomic role.
- `role_classification_audit.csv`: complete event-to-role accounting.
