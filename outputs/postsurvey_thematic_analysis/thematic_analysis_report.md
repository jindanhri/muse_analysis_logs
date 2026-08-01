# Postsurvey thematic analysis: communication and coordination

## Executive summary

Across the 29 valid rooms, participants most often described coordination as
an **observe-and-adapt loop**: watch teammates and the shared workspace, then
fill an uncovered need. Stable roles, staged ingredients or plates, and
relay-like handoffs made that loop more concrete.

When participants described effective communication, the two most common
themes were **role division/shared planning** and **brief real-time task
talk**. Verbal communication was not the only mechanism: many comments
described quiet visual or action-based coordination.

The most common challenges were **communication gaps/low responsiveness** and
**role ambiguity/weak planning**. Silence was not uniformly harmful, however.
Some participants found it obstructive, while others said their teams
coordinated successfully without speaking. Teams often reported that initial
confusion improved through practice, emergent roles, or delegation.

## Cohort and extraction audit

- Source: `datafiles/participant_exports0717final/postsurvey_items.csv`.
- The source contains 2,758 long-format rows: 197 responses for each of 14
  postsurvey items.
- Cohort source: `retained_30_room_proficiency_mapping.csv`.
- Consistent with the repository's other 29-room analyses, room
  `JM7dHcNmL` was excluded from the retained 30-room mapping.
- Final cohort: 29 rooms, four participants per room, and 116 unique
  participant IDs.
- Every included room's four-person mapping exactly matched
  `actual_players_by_room.csv`.
- All 116 participants had exactly one nonblank response to each requested
  item. There were no duplicate or missing participant-item matches.
- Final extract: 348 comments (116 participants × 3 items).
- For each item, 81 responses from participants outside the 29-room cohort
  were excluded.
- The user's `non-verbal_strats` corresponds to the stored field
  `nonverbal_strats`.

## Analytic approach

The unit of analysis was one participant's full comment. Three item-specific
inductive, semantic coding passes were completed over all 116 comments per
item. Comments could receive more than one theme, so theme counts overlap and
percentages must not be added. Counts are descriptive mentions, not
inferential estimates.

The initial codebooks were independently reviewed for source matching,
arithmetic, theme boundaries, and quote accuracy. The final reconciliation
made several conservative changes:

- location or movement was not counted as movement coordination unless a
  response described path, access, collision, or interference management;
- watching alone was not counted as gap-filling without a specific
  complementary action;
- a counterfactual recommendation was not counted as a strategy the team
  actually used;
- lack of verbal talk was not counted as a challenge when the respondent
  explicitly said the team worked well; and
- an individual input slip was not counted as a coordination challenge when
  the respondent explicitly denied having one.

Spelling and punctuation in quotations are retained from the source. Room and
participant IDs are included so each example can be traced to the extracted
comments.

## 1. `nonverbal_strats`

Ninety-one of 116 responses received at least one substantive theme. The
remaining responses comprised six explicit no-strategy answers, 12
unclear/nonresponsive answers, and seven verbal-only or off-prompt answers.
Some substantive responses were terse, mixed verbal/non-verbal, or began with
“none” before naming a strategy.

### Watching and reading the shared workspace — 65 responses (56.0%), 28 rooms

Participants read teammates' movements, positions, current tasks, object
actions, and the live workflow state as coordination cues.

> “Watching what tasks they were doing helped me decide what to do next.”  
> — room `TeDJgLdXM`, participant `6752b6162b3b7cf8885c1939`

> “used visual cues to tell what they were working on”  
> — room `LYgl9Xhhf`, participant `69e6cb5ab106b09f80defc2d`

### Filling gaps and complementing others' work — 39 responses (33.6%), 24 rooms

After seeing what was already covered, participants switched to an uncovered
or urgent task, helped someone who was behind, or avoided duplicating work.

> “If someone was already doing something, I just switched and chose another pending task.”  
> — room `5Zls-JtGn`, participant `6a0f7bc47d616931dfb13e21`

> “I looked at what no one else was doing and tried to do that”  
> — room `LYgl9Xhhf`, participant `63d92dacc885e6167a4a486c`

### Using object placement as a practical signal — 21 responses (18.1%), 15 rooms

Plates and ingredients placed, passed, or left near a station both supported
the workflow and signaled what another player should do next.

> “When I could see they were putting a plate near something and walking away, I knew they intended that to be there for me or someone else to use, for example.”  
> — room `7vQckUpij`, participant `5d45e9143c5a360019b1bd3c`

> “I started putting the plates closer to the pot which had my other teammates follow.”  
> — room `TO_4W6nEk`, participant `6a03a1f2ba130669ddfe4672`

### Settling into stable roles or zones — 20 responses (17.2%), 16 rooms

Task ownership emerged through repeatedly staying with an ingredient, recipe,
station, or area, often without an explicit verbal assignment.

> “I  just stuck to the steak why they worked on the onions”  
> — room `BHChOhKLd`, participant `66ca332e94754270be72c08f`

> “Some stayed with plates, someone stayed with each ingredient and allocated everything as such. ”  
> — room `loWORb3JY`, participant `65cbfcea34c74d80089a7ccd`

### Chaining work through handoffs — 16 responses (13.8%), 13 rooms

One person's partial or completed step cued another person to finish, plate,
or deliver the item.

> “when one person did something such as put a onion or piece on cutting board that was like a que for someone else to pick it up or do whatever comes next with that item”  
> — room `Rh5h4ERlv`, participant `56849d528f456f000c45e1dd`

> “noticing when people would do half of a task and helping them finish”  
> — room `MV_b7wDse`, participant `6a25cea19ba7440aee76aca2`

### Developing routines through flow, imitation, and learning — 14 responses (12.1%), 12 rooms

Repeated actions, rhythm, demonstration, and imitation produced shared
conventions over time.

> “We fell into a natural rhythm.”  
> — room `NaJ7mkBdD`, participant `69c0d846ced7a1bef158b97a`

> “I started passing ingredients over the table and others followed suit”  
> — room `FJo7npG26`, participant `6a5647ecba88f5ae604d5773`

### Coordinating movement and avoiding interference — 11 responses (9.5%), 9 rooms

Participants managed direction, proximity, workstation access, and paths to
avoid collisions, blockage, or competing for the same space.

> “i tried to not bump into them”  
> — room `TeDJgLdXM`, participant `69fd15ecdd5e690e98031782`

> “I watched where the other soup maker was so that I could use the right cutting board for my onions.”  
> — room `MV_b7wDse`, participant `67d0a021830da9af217a23a1`

## 2. `effective_comm_strats`

Eighty-six responses received at least one observed-strategy theme: 68 were
substantive without an absence qualifier, and 18 combined a strategy with
limited or unsuccessful communication. Twenty responses only reported no,
limited, or ineffective communication; nine were unclear/nonresponsive; and
one counterfactual recommendation was retained but excluded from observed
strategy prevalence.

### Role division and shared planning — 32 responses (27.6%), 19 rooms

Teams claimed or assigned tasks, divided by recipe or station, and agreed on
or revised plans.

> “At the start of each round, we claimed what we were going to do. If there was a strategy adjustment, we announced it.”  
> — room `1kbM_bzLq`, participant `69dd20dc3c05d26b100ab4d7`

> “To split into 2 teams , once for each recipe”  
> — room `mMXeND8_2`, participant `5d88f010859c9e0001810e88`

### Real-time task talk — 31 responses (26.7%), 17 rooms

Brief callouts made current work, needs, orders, intentions, and dish
readiness visible to teammates.

> “telling eachother we need more ingredients.”  
> — room `bi3Dh_h1d`, participant `699e2aa021e311012d42674a`

> “Just saying which dish was finished and ready to be served worked well”  
> — room `rjnVRWaqT`, participant `6994ba324907f041e5c966ae`

### Quiet, visual, and action-based coordination — 19 responses (16.4%), 13 rooms

Participants watched and reacted to visible activity, learned by example, or
treated reduced speech as helpful for focus.

> “We talked a little bit. I think we communicated mostly by watching each other and reacting to what we saw.”  
> — room `7vQckUpij`, participant `5d45e9143c5a360019b1bd3c`

> “We all did a bit of everything. So I do not think we needed communication. I think our actions communicated well. ”  
> — room `VR0MaNxeI`, participant `691cbec52d83a21a7b5e3ede`

### Material staging and handoffs — 16 responses (13.8%), 12 rooms

Teams pre-positioned or transferred ingredients and plates to shorten travel,
keep stations supplied, and make the next action evident.

> “Delivering ingredients halfway through to reduce the distance needed to get ingredients”  
> — room `WJN9cLCLh`, participant `69ebefb13fa79ffb15bf3943`

> “staging items on the counter”  
> — room `rjnVRWaqT`, participant `6a0c9b2b506a444f213c61d3`

### Guidance, help-seeking, and leadership — 15 responses (12.9%), 11 rooms

Questions, requests, tips, instruction, delegation, and taking charge oriented
or mobilized teammates.

> “Someone gave me a tip early on that I could set things on the counter and I really needed to know that since it wasn't obvious from the instructions.”  
> — room `7vQckUpij`, participant `63fa2f029381a13d9f2a36a8`

> “Fox taking charge helped. ”  
> — room `mADtR7bv6`, participant `6a1647ddf5e2f04458bbe7c9`

### Adaptive mutual support — 12 responses (10.3%), 9 rooms

Players helped, pitched in, changed jobs, or filled a need rather than staying
only within fixed individual roles.

> “I just watched what needed to be done and who was doing what and filled in the gaps. ”  
> — room `jn5u_cZqG`, participant `5e0725a64f849e0b70844e06`

> “Letting people know that we could each do one thing and interchangeably do others”  
> — room `w0hvdqHSM`, participant `66b00e249d75b352012b545a`

### Relational climate and encouragement — 5 responses (4.3%), 4 rooms

Praise, patience, kindness, greetings, motivation, and humor supported morale
or made communication feel safer.

> “we just kept telling each other great job”  
> — room `3QkrtpWXj`, participant `6a1a11c0068d4ca9baf86936`

> “We spoke to one another patiently, kindly and collaboratively! There was great humor which lightened the mood too and made things very enjoyable!”  
> — room `qVHC6_oYT`, participant `5d7fd2a5987f70001602d95b`

## 3. `coord_challenges`

Sixty responses contained at least one challenge: 43 challenge-only responses
and 17 that also described recovery. Thirty-four explicitly reported no
challenge, including eight that also described successful coordination.
Twelve described successful coordination without explicitly denying a
challenge, and 10 were unclear/nonresponsive.

### Communication gaps and low responsiveness — 20 responses (17.2%), 16 rooms

Little or no speaking became a challenge when attempts went unanswered,
uptake was poor, or participants explicitly wanted more communication.

> “Unfortunately, my group didn't chat. I would've preferred us to communicate more.”  
> — room `jn5u_cZqG`, participant `6a233936d4d9ff4efcb0d5f2`

> “only one other group member responded to communication, so it was very hard to coordinate”  
> — room `w0hvdqHSM`, participant `5f4ee7ff2c5da213f015a27e`

### Role ambiguity and weak task planning — 16 responses (13.8%), 14 rooms

Participants described missing leadership, delegation, task assignments, or
a shared plan, sometimes resulting in largely independent work.

> “Some spoke a bit, some not at all but no one really stepped up to the leadership roll”  
> — room `1kbM_bzLq`, participant `6694251bbfc3e4a246f8125a`

> “Initially, we didn't realize we were supposed to divide up the tasks.”  
> — room `BHChOhKLd`, participant `644937c89b446a14875aed54`

### Controls, mechanics, and game-learning difficulties — 12 responses (10.3%), 10 rooms

Unfamiliar controls, unclear mechanics, trouble picking up items, or not yet
understanding the task made coordination harder.

> “It was hard to figure out where to put unused ingredients and plates”  
> — room `TO_4W6nEk`, participant `6a1250486e1073103e3d191f`

> “We didn't talk much. Sort of just figured out how the game works and used it. The main hurdle was seeing we could put plates and ingredients down.”  
> — room `loWORb3JY`, participant `6a23a402e4379480fb4d5335`

### Duplicated effort and uneven task coverage — 9 responses (7.8%), 7 rooms

Players overlapped on the same work, took over one another's tasks, or
concentrated on one dish while another need was neglected.

> “we would often be doing the same tasks and overlap instead of assigning duties and spreading out the work. Someone in the group delegated some tasks and we got more organized.”  
> — room `1kbM_bzLq`, participant `6a10bb7c8206c422defcbe57`

> “Sometimes, a lot of us would do one task, like cooking steak and the other dish would go completely ignored. We tried to incorporate the landscape to allow for more effective transportation of items.”  
> — room `jzQTUjbT6`, participant `69e7c4d7520b1a91f7a60d9e`

### Time pressure, workload, and monitoring demands — 9 responses (7.8%), 6 rooms

Rushing, deadlines, limited cognitive bandwidth, increased workload, and
difficulty tracking teammates or orders constrained coordination.

> “Getting food delivered on time”  
> — room `WJN9cLCLh`, participant `69ebefb13fa79ffb15bf3943`

> “We had 2 on steaks and 2 on soup and it was difficult to see how well each of us was doing.”  
> — room `MV_b7wDse`, participant `67d0a021830da9af217a23a1`

### Technical, audio, and spatial/interface friction — 8 responses (6.9%), 8 rooms

Latency, microphone availability, background audio, path or layout
constraints, and burdensome inputs impeded interaction.

> “It was annoyingly demanding that i needed to be clicking a lot and it was tiring”  
> — room `GRnOcCOTe`, participant `6a0f07a29756022246f64efc`

> “2 people didn't have mics so I didnt see the point int rying to communicate.”  
> — room `tjN6eNtks`, participant `6a0553f1cb81aadcd605a362`

### Uneven participation and disengagement — 7 responses (6.0%), 5 rooms

Participants reported teammates being AFK, idle, dropped out, or otherwise
not contributing consistently.

> “Yea wolf kept going AFK for long periods of time”  
> — room `mMXeND8_2`, participant `5a8f13595292b80001235e09`

> “It seemed that Fox towards the end dropped out so it was much harder for us to finish. We just had to push through.”  
> — room `w0hvdqHSM`, participant `672fd24711f758e7a04ac043`

### Interpersonal inhibition around directing others — 4 responses (3.4%), 3 rooms

Shyness, lower perceived expertise, or concern about appearing bossy or
controlling led some participants to withhold suggestions or directions.

> “I feel like we were all reserved and quiet. It wasn't really resolved because I didn't want to overstep or make anyone think I was domineering or controlling.”  
> — room `TeDJgLdXM`, participant `6752b6162b3b7cf8885c1939`

> “I tried to coordinate the onions and putting plates to the side and onions to the side but people were kind of doing their own thing even putting onions in a new pot before finishing one. So I just tried to help them out as much as possible and try to get the most done without trying to boss them around too much”  
> — room `jzQTUjbT6`, participant `65031ea9cb2723bf741d4151`

### Cross-cutting outcome: successful adaptation or emergent coordination

Thirty-seven responses (31.9%) across 20 rooms described successful adaptation,
natural rhythm, spontaneous role division, or improvement after delegation or
practice. This is an outcome/context code, not a challenge theme. It includes
17 challenge-plus-recovery responses, 12 success-only responses, and eight
explicit no-challenge responses that also described successful coordination.

> “Not everyone spoke (myself included) but we sort of fell into a rhythm of who was doing what. It all came very naturally.”  
> — room `OH3o5dl0K`, participant `66294c688bad7715018bfd57`

> “no. everyone was silent through the entire task. we understood our roles without having to communicate them.”  
> — room `m5GY9IZQ_`, participant `69ea7367c2fff52ec22449cd`

## Cross-item interpretation

1. **Visibility functioned as a shared language.** The dominant non-verbal
   process was not a discrete gesture system; it was reading visible work and
   acting on it.
2. **Task structure was central.** Role division and planning were the most
   common effective strategy, while role ambiguity was the second most common
   challenge. Duplicated effort was a concrete consequence of weak structure.
3. **Silence was ambivalent.** Silence was harmful when it meant
   unresponsiveness or failed requests, but compatible with success when
   teammates could read the workspace and establish complementary roles.
4. **Coordination developed over time.** Participants repeatedly described
   moving from early confusion toward routines, role specialization, or
   smoother handoffs.
5. **Some “coordination” problems originated outside social interaction.**
   Controls, game knowledge, latency, microphones, layout, and input burden
   could limit teamwork even when intentions were cooperative.

## Interpretive cautions

- Responses are self-reports and may not match observed behavior.
- Counts are at the participant-response level. Four comments came from each
  room, so they are not statistically independent.
- Twenty-three of the 29 rooms included both a challenge report and an
  explicit no-challenge report. These are differing perceptions, not data
  errors, and should not be converted into room-level consensus.
- Multi-coded theme counts overlap.
- Short answers required more interpretation and are marked in the row-level
  coding.
- “NPC” comments were treated only as participants' low-confidence perception
  of disengagement, not as evidence that a player was a bot.
- The prevalence counts support description of this corpus, not claims of
  population prevalence or causal effects.

## Reproducible outputs

- `matched_comments.csv`: all 348 matched raw comments with room and
  participant IDs.
- `coded_comments.csv`: the matched comments plus final themes, contextual
  codes, response status, and row-level analytic memos.
- `theme_counts.csv`: final response counts, room coverage, and percentages
  for substantive themes and separately labeled context/response categories.
- `scripts/extract_valid_postsurvey_comments.py`: validated cohort matching
  and extraction.
- `tests/test_extract_valid_postsurvey_comments.py`: extraction, roster,
  completeness, duplication, and exact-text preservation tests.
