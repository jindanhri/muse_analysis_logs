# Postsurvey thematic analysis: 0723 final dataset

## Executive summary

The 28-room cohort contains 112 assigned participants and 111 postsurvey
respondents. One retained participant in room `fuphCpn-4` completed the task
but did not submit a postsurvey. The final extract therefore contains 333
comments: 111 responses for each of the three requested items.

Across the corpus, participants most often described coordination as a
**shared-task-legibility loop**: read visible activity and workspace state,
choose complementary work or a stable role, and turn repeated actions into a
routine. Voice callouts and explicit role division also mattered, but silence
was conditional rather than uniformly good or bad. Quiet teams could succeed
when actions, objects, and roles remained legible; silence became a challenge
when attempts went unanswered or people could not tell who was doing what.

The main challenge themes were communication breakdown, role/workflow
uncertainty, game-learning difficulty, and duplicated or missed work. Many
comments also described recovery: 41 of 111 challenge-item responses reported
successful coordination or adaptation, including 13 that first named a
challenge.

## Step-by-step procedure

1. **Examined the new source.**  
   `postsurvey_items.csv` contains 2,730 long-format rows from 195
   participants. It has 14 items, with exactly 195 nonblank records per item.
   The user's `non-verbal_strats` corresponds to the stored item
   `nonverbal_strats`.
2. **Established the 28-room cohort.**  
   The authoritative room list was
   `remaining_primary_task_orders.csv` from the 0723 validation audit.
   Participant IDs, slots, and sessions were matched through
   `actual_players_by_room.csv`.
3. **Audited survey coverage.**  
   The 28 rooms contain four assigned participants each (112 total). There are
   111 respondents. The sole nonrespondent is room `fuphCpn-4`, participant
   `6a036a0e15a20dd5d24965af`; the validation audit retained this participant
   because movement continued throughout both intended tasks.
4. **Extracted exact comments.**  
   Each requested item has 111 included responses, 84 excluded responses from
   outside the cohort, and no blank or duplicate participant-item records.
   Every extracted value matches the raw source character-for-character.
5. **Coded each item separately.**  
   Three fresh inductive, semantic coding passes covered all 111 responses per
   item. A response could receive multiple themes when it clearly described
   multiple mechanisms.
6. **Cross-reviewed and reconciled the coding.**  
   Independent boundary reviews checked movement versus stable zones,
   staging versus handoffs, tacit flow versus generic silent work, role
   uncertainty versus concrete duplication, game learning versus technical
   failure, and challenge versus successful recovery. A second-opinion review
   covered the most ambiguous challenge comments.
7. **Verified counts and examples.**  
   Final row keys, source text, theme arithmetic, room coverage, and all 42
   examples below were checked programmatically.

The unit of analysis is one participant's full response. Theme counts overlap,
so percentages must not be added. Counts describe mentions in this corpus,
not room consensus or population prevalence. Quotations retain participants'
wording, spelling, and punctuation; surrounding CSV whitespace is not
visually shown.

## 1. `nonverbal_strats`

Eighty-three of 111 responses received at least one substantive theme. These
included 20 low-specificity but interpretable answers, four mixed
verbal/non-verbal answers, and four answers that denied communication before
naming a substantive non-verbal mechanism. The 28 unthemed responses comprised
11 explicit no-strategy answers, 14 unclear/off-prompt answers, and three
verbal-only/off-prompt answers.

### Reading visible activity and task state — 49/111 responses (44.1%), 25 rooms

Participants watched teammates' actions, pace, current tasks, and the live
workflow to infer what was happening.

> I was attentive to what role they engaged in and adjusted as needed.  
> — room `Nnox74Yxk`, participant `65f4ab7884f8411c9e11a34e`

> watching what they were doing helped show me there next moves  
> — room `SyI-6emLi`, participant `69b3ccc7828a0ec77f8b3f8a`

### Tacit role and station specialization — 28/111 responses (25.2%), 18 rooms

Recurring ownership of a recipe, station, task, or area became legible without
an explicit spoken assignment.

> We seemed to work into teams working in stations.  
> — room `fSD0GoXhr`, participant `5d88db42c1d06e001a1fdcab`

> where each person went to do something cat would stay fetching items for us so we played around that. wolf would be on onion duties and id stay in steak,  
> — room `a47pxebMr`, participant `6a061dc1814f33acdcbef877`

### Adaptive gap-filling and overlap avoidance — 27/111 responses (24.3%), 18 rooms

Participants selected uncovered work, switched away from crowding or
duplication, or complemented what another player was doing.

> If I saw someone going to do what I was going to do, it would do something else.  
> — room `OqWzxt3pU`, participant `695ed617f5fe15c661e8e5f8`

> watching where someone worked and being a complement to their activity  
> — room `_fIfJMEcc`, participant `66ad6f2765f2ef7122225388`

### Staging resources for access and signaling — 20/111 responses (18.0%), 16 rooms

Ingredients and plates were placed near stations or on counters so others
could access them and read what was ready.

> I think shortly after the first session I realized that it would be much more efficient to place items on the brown block to pass to another person rather than having people walk all the way around. I placed many onions on the tiles and then I think my teammates understood that they could pick them up afterwards to speed up the pace.  
> — room `9mIaknYSH`, participant `6a17e40e01612348992aa0ec`

> Nonverbal behaviors I coordinated was putting plates on the cabinets by the pots to make it easier to grab when the food was ready. The more I did it, the more people joined in.  
> — room `UlrRepXO_`, participant `69d53738e40257ab8de64360`

### Using movement and location as cues — 19/111 responses (17.1%), 14 rooms

Direction, path, position, destination, and crowding signaled teammates'
intentions or helped people avoid interference.

> I tried not to bump into others or steal their cooking  
> — room `8YH5nCIBX`, participant `69f38fe8dc3058007f1e01a0`

> the path everyone was taking told me what they were working on and how efficient  
> — room `UlrRepXO_`, participant `6a05d3f81ad21393e6af41ca`

### Chaining work through handoffs — 17/111 responses (15.3%), 11 rooms

One player's prepared object or completed action cued another player's next
step in a cook-plate-deliver relay.

> how thehy moved. If someone was cooking i was serving and vice versa  
> — room `EUY4LdDbh`, participant `653d1b8a4739d6bcfc9d9879`

> I saw Wolf carrying onions and sitting them next to chopping block, that told me to grab the onion and cut it then deliver to pan while he continues to bring me onions  
> — room `fSD0GoXhr`, participant `6a1886b6d95a0c59d3176ed4`

### Learning routines through repetition and imitation — 17/111 responses (15.3%), 11 rooms

Repeated patterns, rhythm, imitation, and consistency turned local actions
into shared conventions.

> I noticed that we learned pretty quick how to stockpile materials ahead of time, and each of us acted upon that pretty readily.  
> — room `SyI-6emLi`, participant `675626c78f97131ff12b8d37`

> I watched the smoothness of their movement and tried to do the same.  
> — room `ZTvCUFMcv`, participant `656e7a6cc1ef92f28a2c28ae`

## 2. `effective_comm_strats`

Seventy-six responses received at least one mechanism theme. Of these, 71
described an observed strategy or a concrete strategy alongside limited
communication. Three described an attempted or failed strategy, and two were
prescriptive rather than observed. Those status distinctions are retained in
the row-level coding, so the counts below should be read as **mechanism
mentions**, not 76 uniformly successful strategies. Among the 35 unthemed
responses, 26 reported no or limited communication without an alternative
strategy, six were unclear/off-prompt, two described failed communication
attempts without an effective mechanism, and one prescribed silence without
naming a coordination mechanism.

### Voice-based task exchange and callouts — 29/111 responses (26.1%), 16 rooms

Brief speech made current actions, needs, orders, locations, and readiness
visible to teammates.

> Stating what was being done (to avoid duplication of energy) and what needed to be done  
> — room `Mkmc_nXsB`, participant `6a0a29432dc902793627211b`

> We talked to each other to let each other know what we were doing, so two people weren't in the same place.  
> — room `yCvDlc15V`, participant `69602ed466210b12d295a605`

### Role division and task specialization — 26/111 responses (23.4%), 17 rooms

Teams divided recipes, stations, or functions; claimed or assigned roles; and
sometimes designated a runner or support role.

> We had one getting the plates ready, others bringing steaks and I was on steaks the whole time.  
> — room `_fIfJMEcc`, participant `66f0c81ea46a554aeb92cd04`

> All players were friendly and cooperative. The male player seemed to be the first to divide and assign tasks, which everyone agreed with and it worked well.  
> — room `vpcg-aRJX`, participant `69eb8a43f759980a069f4c72`

### Tacit observation, action, and flow — 21/111 responses (18.9%), 15 rooms

Participants coordinated by watching, following visible action, learning by
example, or settling into a shared groove.

> We all did what we wanted, but without talking, could see where to go next.  
> — room `8YH5nCIBX`, participant `69fb72f494c352ec474a15b0`

> We talked with our actions  
> — room `fSD0GoXhr`, participant `66e8b1b59be9621d5b1ecdb2`

### Directives, requests, and leadership — 18/111 responses (16.2%), 12 rooms

Requests, suggestions, delegation, instruction, and taking charge mobilized
teammates or resources. This theme includes three attempted/failed direction
comments and one prescriptive answer; the row-level status field distinguishes
them from observed strategies. One additional observed answer described vocal
dominance and is flagged as a deviant, possibly ineffective leadership case.

> Saying where we were going and asking for help  
> — room `Mkmc_nXsB`, participant `69ef6dfe6895e07551e097c7`

> Asking others for things that we needed was the most effective way to help the group.  
> — room `yCvDlc15V`, participant `665dd8f8e48c1702b5d4516d`

### Adaptive helping and gap-filling — 13/111 responses (11.7%), 10 rooms

Players helped nearby teammates, reacted to unmet needs, or took complementary
work instead of remaining rigidly specialized.

> We just helped one another, we watched what was needed and helped where it was needed.  
> — room `Nnox74Yxk`, participant `69fce5f3543a5fb23a96fd38`

> just looking to see who was doing what and what you could do to help speed things along.  
> — room `aH04eFVUH`, participant `66c09873c30bdebfa67284d8`

### Material staging and supply — 5/111 responses (4.5%), 5 rooms

Teams stocked or pre-positioned ingredients and plates so stations stayed
supplied and the next action was evident.

> We were demonstrating what loop we needed to do by placing items in certain places and delivering it to the other players.  
> — room `Nnox74Yxk`, participant `65f4ab7884f8411c9e11a34e`

> Attempting to put the steaks closer to the pan, the onions closer to the chopping board, and have plates closer ready to go.  
> — room `ncJWJTLYV`, participant `66b033e4f3498b16894e4c3f`

## 3. `coord_challenges`

Forty-seven responses (42.3%) contained at least one substantive challenge:
34 challenge-only responses and 13 challenge-plus-recovery responses.
Forty-four responses explicitly denied a coordination challenge, including 14
that also described successful coordination and three that mentioned only a
minor/contextual issue. Fourteen additional responses described success
without explicitly denying a challenge. Five answers were unclear/off-prompt,
and one described only a contextual issue.

### Communication breakdown and low responsiveness — 13/111 responses (11.7%), 13 rooms

Speech was absent or ineffective in a way participants explicitly linked to
difficulty, nonresponse, or poor shared awareness.

> there was only one person communicating so it was tough to gauge what the other two team members were doing  
> — room `EUY4LdDbh`, participant `69fbe2dbe8ce1539f09722b5`

> people not talking made it hard to sort out who was doing what  
> — room `yCvDlc15V`, participant `6a15d5fb80117206e7200cf7`

### Role uncertainty and unstructured workflow — 12/111 responses (10.8%), 10 rooms

Participants struggled to decide who should do what, where people should work,
or how the workflow should be organized.

> We seemed unsure of how to divide up the tasks. I think over time we divided up who would do the steaks versus who would cook the onion soup and then we all did a little bit of everything within those tasks. The onions were given a little more priority since they were more complex to cook compared to the steaks.  
> — room `9mIaknYSH`, participant `6a17e40e01612348992aa0ec`

> We kind of did whatever at first, then settled into our roles  
> — room `vpcg-aRJX`, participant `558997d8fdf99b7ae5007a6e`

### Game understanding and strategy-learning difficulties — 10/111 responses (9.0%), 7 rooms

Unclear procedures, controls, placement affordances, or efficient techniques
made coordination harder.

> One player did not understand that you could place stuff down on counter tops and it made for slower progress.. I attempted twice to tell the group but some did not understand.  
> — room `1ISDT166k`, participant `664e835c732628231a08fff5`

> Figuring out little tricks that sped things up took our group a longer time to figure out. The group was very cooperative in sharing all of the tips it found.  
> — room `yCvDlc15V`, participant `665dd8f8e48c1702b5d4516d`

### Duplicated work, interference, and missed task coverage — 8/111 responses (7.2%), 8 rooms

Players duplicated tasks, obstructed or took from one another, or left dishes
and steps unattended.

> Multiple people would be doing the same task at the same time.  
> — room `Fme7Gdehk`, participant `682de5392a0c499f1b54639c`

> Yeah, seemed to be pretty jumbled. People bumping into each other and trying to do the same thing. Wait for everyone to get out of the way.  
> — room `UlrRepXO_`, participant `5d093f05c79e5a0016796b18`

### Technical, audio-access, and spatial/interface barriers — 5/111 responses (4.5%), 5 rooms

Lag, game errors, limited microphone access, distant resources, and spatial
congestion constrained coordination.

> I don't think Bear fully grasped the procedure and controls were a little glitchy/laggy  
> — room `OqWzxt3pU`, participant `5fd6dd92bd1eb165c677833c`

> it seemed like some of the other players had issues with their game and could barely play without error. so i just kept playing like I was solo.  
> — room `T5rgzmUBY`, participant `6a0de7ea80a32de2acc70fb8`

### Individualized focus and limited mutual awareness — 5/111 responses (4.5%), 5 rooms

Participants focused on their own activity or had trouble tracking who was
doing what.

> I wish I had paid more attention to who was doing what, but I hyper-focused on trying to do a good job to help the team.  
> — room `vpcg-aRJX`, participant `69eb8a43f759980a069f4c72`

> I think there was little or no team work amongst my group, everyone was minding their own business  
> — room `vybjyFa28`, participant `679e81108eebf65d6f83c490`

### Uneven participation and burden shifting — 4/111 responses (3.6%), 4 rooms

A player contributed little or was hard to work with, leaving teammates to
compensate, work around them, or carry more of the task.

> One of the players did not participate the entire time. Slowed us down alot but Bear did almost nothing.  
> — room `fSD0GoXhr`, participant `6a1886b6d95a0c59d3176ed4`

> the challenge was overcoming the fact that most of the time bear and wolf did not know what they were doing so cat and fox were doing a majority of the work  
> — room `OKJA_efXH`, participant `5fe4e6bf8bcb1f2bd103d1c7`

### Interpersonal friction and negative team climate — 3/111 responses (2.7%), 2 rooms

Taking food or plates, upset reactions, and frustration made coordination
relationally difficult.

> Cat and Fox kept stealing my food. Not team players at all. It made it frustrating to play the game.  
> — room `OKJA_efXH`, participant `6776071db9b6ba9c5d3c522f`

> Yes, some people were taking plates and people were getting frustrated. We just rolled  
> — room `ncJWJTLYV`, participant `69d5edd6bf50920ff5e86076`

## Cross-item interpretation

1. **Silence was conditional.** Voice-based task exchange appeared in 29
   effective-strategy comments, while 21 described tacit observation/action.
   Communication breakdown appeared in 13 challenge comments. Silence worked
   when actions, objects, and roles made task state legible; it became a
   problem when no comparable cue existed or attempts received no response.
2. **Roles were both a solution and a failure point.** Tacit specialization
   appeared in 28 non-verbal comments and role division in 26
   effective-strategy comments, while 12 challenge comments described role or
   workflow uncertainty. Eleven respondents across nine rooms received a role
   theme in both strategy items.
3. **The visible workspace functioned as a second communication channel.**
   Reading visible activity was the largest non-verbal theme. Twelve
   respondents across 10 rooms also described tacit observation/action as an
   effective mechanism.
4. **Objects externalized the plan.** Staged ingredients and plates made
   readiness and future work visible, while handoffs linked participants'
   sequential steps. These mechanisms reduced the amount of planning that had
   to remain in speech or memory.
5. **Stable roles and flexible gap-filling were complementary.** Roles reduced
   uncertainty, while switching and helping handled changing demand,
   congestion, or missed work. Five of the eight respondents who reported
   duplication/interference also described gap-filling or overlap avoidance in
   their non-verbal response.
6. **Some apparent social failures had non-social contributors.** Game
   knowledge, pickup/placement affordances, lag, audio access, layout, and
   congestion could make someone appear unresponsive or increase the burden on
   teammates. “Bot” descriptions were retained only as participant
   perceptions, never as verified player status.

## Interpretive cautions

- These are self-reports and may not match observed behavior.
- Four comments came from nearly every room, so participant responses are not
  statistically independent.
- Twenty-four of the 28 rooms contained both a substantive challenge report
  and an explicit no-challenge response. This is perceptual variation, not a
  linkage error or room-level consensus.
- The prompts are asymmetric: one asks for non-verbal cues, one asks what was
  effective, and one asks about problems. Raw theme counts should not be
  compared as though their evidentiary thresholds were identical.
- Multi-coded counts overlap within each item.
- Short answers required more interpretation and remain marked in the
  row-level status and memo fields.
- Fact-only silence was not coded as a challenge without problem framing.
  Likewise, silence or ordinary work was not treated as tacit coordination
  without an interpretable mechanism.
- Attempted, failed, prescriptive, contextual, and successful-recovery comments
  are separated from ordinary observed strategies in `responseStatus` and
  `contextualCodes`.
- The analysis supports descriptions of perceived mechanisms, not causal
  claims about performance.

## Reproducible outputs

- `matched_comments.csv`: 333 exact comments matched to the 28-room cohort.
- `cohort_participants.csv`: all 112 assigned participant-room-slot-session
  records and postsurvey availability.
- `coded_comments.csv`: final themes, context codes, response status, and
  row-level analytic memos where clarification was needed.
- `theme_counts.csv`: response counts, room coverage, and percentages for
  themes, statuses, and context codes.
- `representative_examples.csv`: the 42 exact examples used in this report.
- `scripts/extract_valid_postsurvey_comments.py`: validated cohort extraction.
- `tests/test_extract_valid_postsurvey_comments.py`: extraction and audit
  tests.

The exact extraction can be rerun with:

```bash
python scripts/extract_valid_postsurvey_comments.py \
  --postsurvey datafiles/participant_exports0723final/postsurvey_items.csv \
  --actual-players datafiles/participant_exports0723final/actual_players_by_room.csv \
  --included-rooms outputs/participant_exports0723_validation/postsurvey_audit/remaining_primary_task_orders.csv \
  --allow-missing-participant 6a036a0e15a20dd5d24965af \
  --output outputs/postsurvey_thematic_analysis_0723final/matched_comments.csv \
  --roster-output outputs/postsurvey_thematic_analysis_0723final/cohort_participants.csv
```
