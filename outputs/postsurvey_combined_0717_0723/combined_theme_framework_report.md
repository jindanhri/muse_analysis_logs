# Combined thematic analysis of 0717 and 0723 postsurvey comments

## Result

The two postsurvey datasets were inspected as one corpus for:

- `nonverbal_strats`
- `effective_comm_strats`
- `coord_challenges`

For each item, the combined corpus contains **227 participant comments**:

| Dataset | Valid rooms | Matched participants/comments per item |
|---|---:|---:|
| 0717 | 29 | 116 |
| 0723 | 28 | 111 |
| **Combined** | **57 dataset-room groups** | **227** |

The three items together contain 681 comments. All participant-item keys are unique, all comments are nonblank, and there is no participant-ID or room-ID overlap between the two datasets. In 0717, all 29 rooms have four matched respondents. In 0723, 27 rooms have four matched respondents and one room has three.

The combined comment CSVs are deliberately **uncoded**. Their columns are only:

`dataset, roomId, participantId, item, value`

The `dataset` field identifies whether a comment came from `0717` or `0723`; no theme column was added to those files.

## Step-by-step analytic procedure

1. **Audited the finalized matched extracts.** I used the participant comments already matched to the 29 valid 0717 rooms and 28 valid 0723 rooms, rather than taking every row in the raw exports.
2. **Combined the comments without changing them.** The two sources were stacked separately for each item and given a `dataset` provenance field.
3. **Read each 227-comment item corpus jointly.** The themes below were developed from the combined corpus, not by simply joining two earlier lists of themes.
4. **Generated candidate semantic themes.** Categories were based on the principal coordination mechanism or challenge described in the complete comment.
5. **Tested exhaustiveness and non-overlap.** Every comment was assigned exactly one primary category in an internal audit. This exposed vague answers, explicit non-answers, and boundary cases that otherwise would have been forced into a substantive theme.
6. **Cross-reviewed all three frameworks.** A different reviewer checked source fidelity, definitions, boundary decisions, counts, and representative quotations.
7. **Reconciled ambiguous cases conservatively.** A substantive theme was retained only when the comment contained enough evidence for the mechanism. The final framework and examples below reflect the reconciled decisions.
8. **Kept the participant-comment deliverables uncoded.** The single-primary assignments were used to test the framework, not added to the three combined raw-comment CSVs.

## How “non-overlapping” is implemented

The frameworks are mutually exclusive **within each survey item**. A comment can contain several ideas, but the internal audit assigns it to the one category that best captures its dominant function. This does not mean secondary ideas are absent.

The general rules are:

- A specific enacted mechanism takes precedence over a generic cue or channel.
- Stable patterns are separated from one-time adaptations.
- Concrete actions or failures take precedence over broader descriptions when they are the central point.
- “None,” unclear, off-prompt, hypothetical, and other non-substantive answers have their own response categories.
- When equally explicit independent ideas remain, the category that best explains the comment's claimed coordination consequence is primary. For `coord_challenges`, if neither problem causally or consequentially dominates, the first clearly articulated problem is the fallback.

The frameworks are item-specific. Similar concepts may appropriately appear under different survey items because the questions ask about different phenomena.

---

## 1. `nonverbal_strats`

### Substantive themes

| # | Primary theme | 0717 | 0723 | Total | Definition |
|---:|---|---:|---:|---:|---|
| 1 | Adaptive helping, gap-filling, and overlap avoidance | 24 | 10 | 34 | Flexible task switching or assistance covers a need, corrects an error, or prevents duplication. |
| 2 | Emergent roles and station specialization | 13 | 20 | 33 | Stable ownership of a task, recipe, station, area, or complementary role emerges without requiring a spoken assignment. |
| 3 | Resource staging and spatial provisioning | 13 | 17 | 30 | Ingredients, plates, or cooked items are placed or stockpiled where teammates can access them efficiently. |
| 4 | Sequential handoffs and action chains | 11 | 9 | 20 | One person's partial or completed step cues another person's next step in a relay. |
| 5 | Movement, location, and spatial cues | 8 | 12 | 20 | Direction, path, speed, position, destination, or collision avoidance supplies the primary coordination cue. |
| 6 | Visual monitoring and task-state inference | 11 | 7 | 18 | Participants watch teammates, orders, pace, or task state to understand current or likely next activity. |
| 7 | Routines, imitation, and shared rhythm | 8 | 6 | 14 | Copying, learning, repetition, or temporal flow turns behavior into a shared convention. |
|  | **Substantive total** | **88** | **81** | **169** |  |

### Representative comments

Examples preserve source wording and punctuation; incidental whitespace is normalized for display.

| Theme | 0717 example | 0723 example |
|---|---|---|
| Adaptive helping, gap-filling, and overlap avoidance | “I kept an eye on the menu and pots/pans. When I saw something lacking, I picked up the slack.”<br>`0RsbFFA_P / 6752ce4087caba3e20d3fbde` | “If I saw someone going to do what I was going to do, it would do something else.”<br>`OqWzxt3pU / 695ed617f5fe15c661e8e5f8` |
| Emergent roles and station specialization | “I watched them go to cutting and cooking, so I decided to be on dish duty.”<br>`NaJ7mkBdD / 695fafd7570658ebbfdd5247` | “Mostly if they kept doing one specific task over and over again. If they did, I would trust them to handle that consistently.”<br>`a47pxebMr / 5f4a7a00dc1bde60ab8f7ac5` |
| Resource staging and spatial provisioning | “I started putting the plates closer to the pot which had my other teammates follow.”<br>`TO_4W6nEk / 6a03a1f2ba130669ddfe4672` | “i would put ingredients on tables to make getting them easier for each dish and prep plates for when they are done to save time”<br>`fuphCpn-4 / 629186f7e2f20297ead170be` |
| Sequential handoffs and action chains | “when one person did something such as put a onion or piece on cutting board that was like a que for someone else to pick it up or do whatever comes next with that item”<br>`Rh5h4ERlv / 56849d528f456f000c45e1dd` | “I saw Wolf carrying onions and sitting them next to chopping block, that told me to grab the onion and cut it then deliver to pan while he continues to bring me onions”<br>`fSD0GoXhr / 6a1886b6d95a0c59d3176ed4` |
| Movement, location, and spatial cues | “I took cues from their movements”<br>`GRnOcCOTe / 69fb85a859fa68dad13c7f1a` | “the path everyone was taking told me what they were working on and how efficient”<br>`UlrRepXO_ / 6a05d3f81ad21393e6af41ca` |
| Visual monitoring and task-state inference | “Watching what tasks they were doing helped me decide what to do next.”<br>`TeDJgLdXM / 6752b6162b3b7cf8885c1939` | “watching what they were doing helped show me there next moves”<br>`SyI-6emLi / 69b3ccc7828a0ec77f8b3f8a` |
| Routines, imitation, and shared rhythm | “I think non-verbal was harder but once they delivered things routinely we got into a pattern which was nice”<br>`OH3o5dl0K / 695bf64f397b5ec13ce304b3` | “I watched the smoothness of their movement and tried to do the same.”<br>`ZTvCUFMcv / 656e7a6cc1ef92f28a2c28ae` |

### Main boundary rules

- **Adaptive helping versus roles:** switching, backing up, or covering an immediate need is adaptive helping; repeated ownership, consistency, trust, or station identity is an emergent role.
- **Staging versus handoffs:** making materials accessible or ready is staging; an explicit next actor or next step is a handoff/action chain.
- **Movement versus visual monitoring:** direction, path, speed, or location is a movement/spatial cue; broader watching of teammates or task state is visual monitoring.
- **Observation versus enacted response:** when watching produces a clearly stated help response, role, placement, handoff, or imitation, that downstream mechanism takes precedence.
- **Routine versus concrete workflow:** imitation, repetition, or shared rhythm is primary only when a more specific role, staging arrangement, or handoff does not better explain the comment.

### Response categories needed to cover the full corpus

| Response category | 0717 | 0723 | Total | Use |
|---|---:|---:|---:|---|
| Explicit none or no nonverbal strategy | 8 | 9 | 17 | Direct denial with no interpretable nonverbal follow-up. |
| Verbal-only or speech-centered response | 8 | 7 | 15 | Speech, advice, listening, or lack of talking is described without an independent nonverbal mechanism. |
| Unclear, vague, or off-prompt | 10 | 9 | 19 | The answer is too vague, ambiguous, evaluative, or unrelated to identify a mechanism. |
| Independent or self-focused action without reciprocal coordination | 2 | 5 | 7 | Personal task focus is not causally linked to a teammate cue or reciprocal adjustment. |
| **Response-category total** | **28** | **30** | **58** |  |
| **All comments** | **116** | **111** | **227** |  |

---

## 2. `effective_comm_strats`

### Substantive themes

| # | Primary theme | 0717 | 0723 | Total | Definition |
|---:|---|---:|---:|---:|---|
| 1 | Role division and task specialization | 19 | 19 | 38 | The team assigns, claims, chooses, or settles into durable jobs, recipes, stations, or subteams. |
| 2 | Observation-, action-, and need-led implicit coordination | 16 | 19 | 35 | Visible cues, action-signaling, following, deliberate quiet coordination, or need-responsive helping conveys what to do without detailed speech. |
| 3 | Live verbal task updates, requests, and callouts | 10 | 18 | 28 | Real-time speech communicates current work, needs, readiness, orders, location, or requested action. |
| 4 | Spatial staging and material handoffs | 11 | 4 | 15 | Placing, stocking, passing, or pre-positioning resources coordinates physical workflow. |
| 5 | General verbal/audio communication | 8 | 7 | 15 | Talking, speech, voice, or audio is identified as useful, but no more specific task content is given. |
| 6 | Leadership and directive coordination | 5 | 4 | 9 | A clearly singular or named actor takes charge, directs, narrates, or exercises continuing influence over the team. |
| 7 | Strategy planning and knowledge sharing | 7 | 1 | 8 | Participants exchange tips, game knowledge, efficiency ideas, or future-oriented plans. |
| 8 | Relational support and positive climate | 4 | 0 | 4 | Praise, patience, kindness, encouragement, motivation, or humor supports participation and morale. |
|  | **Substantive total** | **80** | **72** | **152** |  |

### Representative comments

| Theme | 0717 example | 0723 example |
|---|---|---|
| Role division and task specialization | “EVERYONE TOOK ONE ROLE”<br>`TeDJgLdXM / 69f6d77c8cf03a959a9edca2` | “We all picked a section and stuck to it.”<br>`Kv3UdLPPK / 69fbc3bece087d8c93abd3db` |
| Observation-, action-, and need-led implicit coordination | “We talked a little bit. I think we communicated mostly by watching each other and reacting to what we saw.”<br>`7vQckUpij / 5d45e9143c5a360019b1bd3c` | “Nobody really communicated. It was based on observation.”<br>`Nnox74Yxk / 6a0378996980c8d27bcdfa93` |
| Live verbal task updates, requests, and callouts | “Just saying which dish was finished and ready to be served worked well”<br>`rjnVRWaqT / 6994ba324907f041e5c966ae` | “Stating what was being done (to avoid duplication of energy) and what needed to be done”<br>`Mkmc_nXsB / 6a0a29432dc902793627211b` |
| Spatial staging and material handoffs | “Delivering ingredients halfway through to reduce the distance needed to get ingredients”<br>`WJN9cLCLh / 69ebefb13fa79ffb15bf3943` | “Attempting to put the steaks closer to the pan, the onions closer to the chopping board, and have plates closer ready to go.”<br>`ncJWJTLYV / 66b033e4f3498b16894e4c3f` |
| General verbal/audio communication | “voice communication was the best. no time to type.”<br>`OH3o5dl0K / 69b306d0aabcb968f7ca7ec5` | “Actually speaking!”<br>`ZTvCUFMcv / 5f4738bfa043201203a27b4b` |
| Leadership and directive coordination | “Fox taking charge helped.”<br>`mADtR7bv6 / 6a1647ddf5e2f04458bbe7c9` | “All players were friendly and cooperative. The male player seemed to be the first to divide and assign tasks, which everyone agreed with and it worked well.”<br>`vpcg-aRJX / 69eb8a43f759980a069f4c72` |
| Strategy planning and knowledge sharing | “Someone gave me a tip early on that I could set things on the counter and I really needed to know that since it wasn't obvious from the instructions.”<br>`7vQckUpij / 63fa2f029381a13d9f2a36a8` | “Calling out a name and then making a suggestion”<br>`OefYWl1Gp / 6a0516eb6b8a9b19c4df58be` |
| Relational support and positive climate | “we just kept telling each other great job”<br>`3QkrtpWXj / 6a1a11c0068d4ca9baf86936` | No 0723 comment had this as its primary theme. |

### Main boundary rules

- **Roles versus leadership:** distributed allocation, volunteering, or durable job ownership is role division; leadership requires a continuing central director or clearly singular influence.
- **Live verbal updates versus general verbal communication:** task-specific status, need, readiness, location, or requests are live updates; unspecified “talking” or “voice” is general verbal/audio communication.
- **Live verbal updates versus planning:** immediate task-state speech is a live update; transferable knowledge, tips, or future-oriented efficiency ideas are planning/knowledge sharing.
- **Implicit coordination versus generic task execution:** a visible cue, action signal, contingency, or need-responsive adjustment is implicit coordination; “we worked/helped” without an information pathway remains nonspecific task execution.
- **Staging versus accompanying talk or roles:** detailed placement or transfer of materials takes precedence when it is the operative coordination mechanism.
- **Relational support:** praise or encouragement is primary only when relationship-building or morale is the stated communication mechanism.

### Response categories needed to cover the full corpus

| Response category | 0717 | 0723 | Total | Use |
|---|---:|---:|---:|---|
| No or minimal communication/strategy reported | 17 | 24 | 41 | None, silence, or very little communication is reported without an effective alternative. |
| Task execution without a specific communication mechanism | 9 | 4 | 13 | Working or helping is described, but the information pathway is not. |
| Attempted but ineffective/unreciprocated communication | 3 | 4 | 7 | Communication was ignored, unanswered, ineffective, or not sustained. |
| Prescriptive or hypothetical strategy | 1 | 3 | 4 | An ideal rule or counterfactual strategy is proposed without evidence that it was enacted. |
| Unclear or off-prompt | 6 | 4 | 10 | The answer is uninterpretable, uncertain, contextual, or unrelated to an effective communication strategy. |
| **Response-category total** | **36** | **39** | **75** |  |
| **All comments** | **116** | **111** | **227** |  |

---

## 3. `coord_challenges`

### Substantive themes

| # | Primary theme | 0717 | 0723 | Total | Definition |
|---:|---|---:|---:|---:|---|
| 1 | Communication access and responsiveness breakdown | 12 | 10 | 22 | Exchange is absent, one-sided, unacknowledged, inhibited, or ineffective and this impedes coordination. |
| 2 | Role allocation and workflow structuring uncertainty | 8 | 10 | 18 | The team lacks or must develop a structure for who should do what, where people work, or how labor is organized. |
| 3 | Game knowledge, controls, and strategy learning | 8 | 8 | 16 | Participants do not yet understand rules, procedures, controls, affordances, or efficient techniques. |
| 4 | Task duplication, interference, and missed coverage | 9 | 5 | 14 | Work is concretely duplicated, obstructed, mistimed, taken over, or left unattended. |
| 5 | Uneven participation and workload burden | 5 | 3 | 8 | Inactivity, dropout, nonparticipation, or low contribution shifts work onto others. |
| 6 | Limited shared awareness and team orientation | 3 | 3 | 6 | Participants cannot monitor the shared task or orient primarily to individual activity, producing a stated team problem. |
| 7 | Technical, audio, interface, and spatial barriers | 3 | 3 | 6 | External system, access, interface, or layout constraints materially limit coordination. |
| 8 | Interpersonal friction and negative climate | 0 | 3 | 3 | Hostility, upset reactions, perceived selfishness, or frustration is the primary coordination problem. |
|  | **Substantive total** | **48** | **45** | **93** |  |

### Representative comments

| Theme | 0717 example | 0723 example |
|---|---|---|
| Communication access and responsiveness breakdown | “Yes. Nobody would talk to me. I tried over and over. I even told them what to do in case they were listening but not talking. I could hear someone's background noises and that person talking to someone in their house but that's it.”<br>`Rh5h4ERlv / 66dbe0d85afada72ecb65638` | “people not talking made it hard to sort out who was doing what”<br>`yCvDlc15V / 6a15d5fb80117206e7200cf7` |
| Role allocation and workflow structuring uncertainty | “I'm not sure anyone really realized we needed to direct each other on what to do, I know we were all thinking we needed to assign tasks but it was so rushed from the jump that none of us took that initiative.”<br>`FJo7npG26 / 677441a5a25986a441e0f921` | “We seemed unsure of how to divide up the tasks. I think over time we divided up who would do the steaks versus who would cook the onion soup and then we all did a little bit of everything within those tasks. The onions were given a little more priority since they were more complex to cook compared to the steaks.”<br>`9mIaknYSH / 6a17e40e01612348992aa0ec` |
| Game knowledge, controls, and strategy learning | “Yes. In the beginning, we were trying to figure out the controls and understand how the game worked. Once everyone became familiar with it, we communicated more effectively and coordinated our tasks much better.”<br>`WJN9cLCLh / 655f8b52f66411e356ea75f5` | “One player did not understand that you could place stuff down on counter tops and it made for slower progress.. I attempted twice to tell the group but some did not understand.”<br>`1ISDT166k / 664e835c732628231a08fff5` |
| Task duplication, interference, and missed coverage | “Sometimes, a lot of us would do one task, like cooking steak and the other dish would go completely ignored. We tried to incorporate the landscape to allow for more effective transportation of items.”<br>`jzQTUjbT6 / 69e7c4d7520b1a91f7a60d9e` | “Multiple people would be doing the same task at the same time.”<br>`Fme7Gdehk / 682de5392a0c499f1b54639c` |
| Uneven participation and workload burden | “Yea wolf kept going AFK for long periods of time”<br>`mMXeND8_2 / 5a8f13595292b80001235e09` | “One of the players did not participate the entire time. Slowed us down alot but Bear did almost nothing.”<br>`fSD0GoXhr / 6a1886b6d95a0c59d3176ed4` |
| Limited shared awareness and team orientation | “We had 2 on steaks and 2 on soup and it was difficult to see how well each of us was doing.”<br>`MV_b7wDse / 67d0a021830da9af217a23a1` | “I wish I had paid more attention to who was doing what, but I hyper-focused on trying to do a good job to help the team.”<br>`vpcg-aRJX / 69eb8a43f759980a069f4c72` |
| Technical, audio, interface, and spatial barriers | “2 people didn't have mics so I didnt see the point int rying to communicate.”<br>`tjN6eNtks / 6a0553f1cb81aadcd605a362` | “it seemed like some of the other players had issues with their game and could barely play without error. so i just kept playing like I was solo.”<br>`T5rgzmUBY / 6a0de7ea80a32de2acc70fb8` |
| Interpersonal friction and negative climate | No 0717 comment had this as its primary theme. | “Cat and Fox kept stealing my food. Not team players at all. It made it frustrating to play the game.”<br>`OKJA_efXH / 6776071db9b6ba9c5d3c522f` |

### Main boundary rules

- **Minimum challenge threshold:** a substantive challenge requires explicit difficulty, an adverse consequence, a failed attempt, or an unambiguous failure. Silence or independent work stated only as a fact is not automatically coded as a challenge.
- **Recovery does not erase an explicit challenge:** when a comment names a problem and then describes adaptation, the initial causal problem remains primary.
- **Communication versus technical access:** failed or absent interpersonal exchange is a communication breakdown; inability to transmit because of microphone, game, or interface access is a technical barrier.
- **Role uncertainty versus task failure:** uncertainty over how to organize labor is role/workflow structuring; a concrete duplicated, blocked, mistimed, or missed task is task coverage/interference.
- **Learning versus technical barriers:** misunderstanding a learnable rule, control, or strategy is learning; an actual system, hardware, interface, or layout constraint is technical.
- **Participation versus awareness:** inactivity, dropout, or shifted workload is uneven participation; difficulty monitoring the team or a negatively framed individual orientation is shared-awareness failure.
- **Interpersonal friction:** social hostility or frustration is primary only when the relational problem, rather than an operational object conflict, is the comment's main consequence.

### Response categories needed to cover the full corpus

| Response category | 0717 | 0723 | Total | Use |
|---|---:|---:|---:|---|
| Explicit no coordination challenge | 36 | 41 | 77 | The response directly denies a challenge and does not later name a substantive problem. |
| Successful coordination or adaptation only | 14 | 15 | 29 | The response describes successful teamwork, rhythm, roles, learning, or adaptation without a problem-framed initial state. |
| Contextual or minor issue without a coordination challenge | 11 | 8 | 19 | A fact-only condition, personal/ambient issue, or minor caveat is reported without a clear coordination failure. |
| Unclear or off-prompt | 7 | 2 | 9 | The response is too ambiguous, fragmentary, or unrelated to classify as a challenge or clear non-challenge. |
| **Response-category total** | **68** | **66** | **134** |  |
| **All comments** | **116** | **111** | **227** |  |

## Interpretation cautions

- The counts are **primary-category response counts**, not counts of every theme mentioned. A mixed comment contributes once.
- The counts demonstrate framework coverage and make the boundary decisions auditable; they should not be treated as inferential tests of differences between the two collection dates.
- Comments are participant self-reports and participants are clustered within rooms.
- The three prompts have different meanings. In particular, a positive answer to `coord_challenges` was not assumed merely because a participant mentioned silence, independent work, or another condition; the comment needed to state or clearly imply an actual coordination problem.
- A zero in one dataset means no comment had that category as its **primary** theme. It does not prove that the underlying idea never appeared as a secondary feature.

## Deliverables

- `nonverbal_strats_comments.csv`: uncoded combined participant comments for `nonverbal_strats`
- `effective_comm_strats_comments.csv`: uncoded combined participant comments for `effective_comm_strats`
- `coord_challenges_comments.csv`: uncoded combined participant comments for `coord_challenges`
- `theme_framework.csv`: machine-readable theme definitions, assignment rules, category type, and audited counts
- `combined_theme_framework_report.md`: this report, including the procedure, theme lists, boundary rules, and representative comments
