# Whisper-only rooms: hotwords and gameplay-conversation evidence

## Bottom line

There are **9 rooms** where VibeVoice detects no qualifying speech but WhisperX detects speech. They contain **36 eligible player tracks**, of which **28** have WhisperX lexical speech.

Only **5 of 28 Whisper-positive players** contain at least one requested hotword. Across all nine rooms the exact, plural-normalized counts are: **onion=2**, **soup=0**, **steak=4**, **bear=0**, **cat=0**, **wolf=3**, **fox=0**, **pot=0**.

The strongest gameplay evidence is concentrated in `NaJ7mkBdD` and player `8yTQLhxnB` in `T5rgzmUBY`. `UlrRepXO_` and `OKJA_efXH` have plausible but sparse evidence. Several other outputs are more consistent with generic ASR phrases, automated/background audio, or coherent off-task media than with gameplay coordination.

Manual text review rates **7 of 28 players** as high or moderate in gameplay relevance (4 high, 3 moderate). It rates 12 players as high or moderate for coherent audible speech, including off-task or background material. 32/880 assigned WhisperX segments have `avg_logprob < -1` (3.6%); this confidence flag alone cannot distinguish genuine speech from generic hallucinations.

## How likelihood was assessed

- Hotwords are exact token matches after lowercasing and include plural variants: onion(s), soup(s), steak(s), bear(s), cat(s), wolf/wolves, fox(es), and pot(s).
- `audible_speech_plausibility` asks whether the text looks like coherent audible language rather than a short generic decoding artifact. High plausibility can still be background media.
- `gameplay_relevance` asks whether the words specifically support Overcooked-like play: ingredients, animal role names, plates, cutting, movement, progress, or team coordination.
- The likelihood ratings are text-only judgments, not probabilities. Audio review is necessary to determine whether speech was actually audible, who produced it, and whether generic phrases are hallucinated.

## Room-level assessment

| Room | Players W+/all | W words | Hotwords | Gameplay likelihood | Interpretation |
|---|---:|---:|---|---|---|
| session_20260717-182046_FJo7npG26 | 3/4 | 2836 | none | Possible / mixed | One track plausibly reflects game interaction, but the 2,709-word dominant track is coherent off-task material and no requested hotwords occur. |
| session_20260717-203832_NaJ7mkBdD | 4/4 | 107 | onion=1, steak=1 | High | Multiple players contribute mutually reinforcing gameplay evidence: steak, onion, plate, cutting, game glitching, and getting stuck. |
| session_20260723-171426_fSD0GoXhr | 4/4 | 101 | none | Low | No hotwords or cooking actions; evidence is mostly generic thanks, incoherent text, and song-like/background material. |
| session_20260723-172359_UlrRepXO_ | 2/4 | 48 | steak=1 | Moderate | One player mentions steak and interaction/failure cues, but the text is short and contains many generic repeated phrases. |
| session_20260723-173241_Kv3UdLPPK | 4/4 | 43 | none | Very low | No hotwords or task actions; outputs are generic repetitions, a smart door notification, and “Thanks for watching.” |
| session_20260723-190059_OKJA_efXH | 3/4 | 11 | steak=1 | Moderate | “Someone took my steak” is highly game-consistent, but it is the only substantive five-word utterance in an 11-word room transcript. |
| session_20260723-191844_T5rgzmUBY | 3/4 | 1983 | onion=1, steak=1, wolf=3 | High but mixed | One player has strong wolf/onion/steak coordination, while the 1,849-word dominant track is an unrelated history discussion. |
| session_20260723-195105_Nnox74Yxk | 3/4 | 66 | none | Low | No requested hotwords; most output is repeated thanks, and the only coherent track discusses pet treats rather than game tasks. |
| session_20260723-203907_9mIaknYSH | 2/4 | 5 | none | Very low | Only five generic words across two players and no hotwords. |

## Player-level details

Every Whisper-positive player is listed below. Whisper-silent eligible players are listed after each table and remain available in the CSV appendix.

### session_20260717-182046_FJo7npG26

Room assessment: **Possible / mixed** — One track plausibly reflects game interaction, but the 2,709-word dominant track is coherent off-task material and no requested hotwords occur.

| Player | Participant ID | Preset | Vibe status | Words | Hotwords | Audible speech | Gameplay | Evidence |
|---|---|---:|---|---:|---|---|---|---|
| PNevowOMh | 69fa35687c3fea5c0d7c3643 | 4 | matched | 2 | none | Low | Low | Only “Thank you”; insufficient context. |
| ZmWkYo1x- | 6621a2f38453311275d17d65 | 3 | empty | 125 | none | High | Moderate | Coherent interactive speech mentions knowing what to do, carrying, a box, and a game, but no cooking hotwords. |
| vb4B-qdXV | 677441a5a25986a441e0f921 | 1 | empty | 2709 | none | High | None | Long coherent speech, but content centers on cars, videos, a wedding, and other off-task topics; likely background media/conversation. |

Whisper-silent eligible players: `nSkiI1yFt` (participant `6a5647ecba88f5ae604d5773`, preset 2).

### session_20260717-203832_NaJ7mkBdD

Room assessment: **High** — Multiple players contribute mutually reinforcing gameplay evidence: steak, onion, plate, cutting, game glitching, and getting stuck.

| Player | Participant ID | Preset | Vibe status | Words | Hotwords | Audible speech | Gameplay | Evidence |
|---|---|---:|---|---:|---|---|---|---|
| 436oI0Ndk | 66f878234e0e0f8629c315c0 | 2 | matched | 20 | none | Moderate | Moderate | Short but contextual speech references a plate and a previous session. |
| Je3Nyw9o2 | 69b83ca68352037cd621f67f | 4 | empty | 17 | steak=1 | Moderate | High | “Somebody's got to get their steaks” is a direct team-task utterance. |
| fZNcew5UG | 695fafd7570658ebbfdd5247 | 3 | matched | 6 | none | Low | Low | Only greetings, thanks, and an apology. |
| jCKIAvZvA | 69c0d846ced7a1bef158b97a | 1 | matched | 64 | onion=1 | High | High | Explicit game coordination: game glitching, plate, onion, cut it first, and getting stuck. |

### session_20260723-171426_fSD0GoXhr

Room assessment: **Low** — No hotwords or cooking actions; evidence is mostly generic thanks, incoherent text, and song-like/background material.

| Player | Participant ID | Preset | Vibe status | Words | Hotwords | Audible speech | Gameplay | Evidence |
|---|---|---:|---|---:|---|---|---|---|
| -c75R8a55 | 5d88db42c1d06e001a1fdcab | 4 | matched | 3 | none | Low | Low | Only “Thank you” and “Sorry.” |
| 1jvR4bQJd | 6a1886b6d95a0c59d3176ed4 | 1 | matched | 2 | none | Low | Low | Only “Thank you.” |
| 99TH51Ssj | 6a24be9d69598e2374765985 | 3 | matched | 65 | none | High | None | Coherent speech/song-like lyrics, but no cooking or game coordination; likely background media. |
| fsLyl0Vwu | 66e8b1b59be9621d5b1ecdb2 | 2 | empty | 31 | none | Low | Low | Mostly repeated thanks and an incoherent phrase; possible ASR artifact. |

### session_20260723-172359_UlrRepXO_

Room assessment: **Moderate** — One player mentions steak and interaction/failure cues, but the text is short and contains many generic repeated phrases.

| Player | Participant ID | Preset | Vibe status | Words | Hotwords | Audible speech | Gameplay | Evidence |
|---|---|---:|---|---:|---|---|---|---|
| Khyk10f9p | 6a05d3f81ad21393e6af41ca | 2 | empty | 44 | steak=1 | Moderate | Moderate | Mentions steak, whether teammates can hear, lack of success, and an ambiguous “feeding the snake,” mixed with repeated thanks. |
| y2G_HFX6H | 69d53738e40257ab8de64360 | 4 | matched | 4 | none | Low | Low | Only repeated “Thank you.” |

Whisper-silent eligible players: `ZF42k-GOK` (participant `5d093f05c79e5a0016796b18`, preset 1), `v-iLh5hG1` (participant `5dd4767b32288646716dc98a`, preset 3).

### session_20260723-173241_Kv3UdLPPK

Room assessment: **Very low** — No hotwords or task actions; outputs are generic repetitions, a smart door notification, and “Thanks for watching.”

| Player | Participant ID | Preset | Vibe status | Words | Hotwords | Audible speech | Gameplay | Evidence |
|---|---|---:|---|---:|---|---|---|---|
| 1JTQ7PQhj | 69fbc3bece087d8c93abd3db | 1 | matched | 2 | none | Low | Low | Only “Hello” and “you.” |
| FCuoKFjAu | 69eae5f4f5ce43d5a34d388f | 4 | matched | 14 | none | High | None | Appears to capture an automated front-door motion notification, not gameplay conversation. |
| HAM3aFX8q | 6a15e206870d6b35ae4c55c8 | 3 | matched | 4 | none | Low | Low | Only repeated “Thank you.” |
| VRTTlEak0 | 69fd502ade7763b4307a98af | 2 | matched | 23 | none | Low | Low | Repeated “Thank you” plus “Thanks for watching”; likely generic decoding/background-media text. |

### session_20260723-190059_OKJA_efXH

Room assessment: **Moderate** — “Someone took my steak” is highly game-consistent, but it is the only substantive five-word utterance in an 11-word room transcript.

| Player | Participant ID | Preset | Vibe status | Words | Hotwords | Audible speech | Gameplay | Evidence |
|---|---|---:|---|---:|---|---|---|---|
| Nht-aLHEw | 6776071db9b6ba9c5d3c522f | 3 | matched | 5 | steak=1 | Moderate | High | “Someone took my steak” is short but strongly consistent with shared Overcooked-like gameplay. |
| Nrtb3k1Xm | 698bc50128761e2b13d873c3 | 2 | matched | 2 | none | Low | Low | Only “Thank you.” |
| e2zENwSJi | 5fe4e6bf8bcb1f2bd103d1c7 | 1 | matched | 4 | none | Low | Low | Only repeated “Thank you.” |

Whisper-silent eligible players: `ayinRZmfY` (participant `69eb5d9fbfddb861d43a0d0f`, preset 4).

### session_20260723-191844_T5rgzmUBY

Room assessment: **High but mixed** — One player has strong wolf/onion/steak coordination, while the 1,849-word dominant track is an unrelated history discussion.

| Player | Participant ID | Preset | Vibe status | Words | Hotwords | Audible speech | Gameplay | Evidence |
|---|---|---:|---|---:|---|---|---|---|
| 8yTQLhxnB | 6990045689cf6bafc0d83c99 | 4 | matched | 129 | onion=1, steak=1, wolf=3 | High | High | Strong direct evidence: wolf player role, onion, steak, progress, moving, and checking whether an item is done. |
| Myty_SCuO | 698e561001ec343cc230dcdf | 3 | empty | 1849 | none | High | None | Long coherent immigration/history discussion with no task hotwords; likely background media or off-task conversation. |
| qo9bC7jpx | 6a1e1ecb3c7a9d63adedce29 | 1 | matched | 5 | none | Low | Low | Only “No,” “Thank you,” and “Morning.” |

Whisper-silent eligible players: `vWZN5lqD3` (participant `6a0de7ea80a32de2acc70fb8`, preset 2).

### session_20260723-195105_Nnox74Yxk

Room assessment: **Low** — No requested hotwords; most output is repeated thanks, and the only coherent track discusses pet treats rather than game tasks.

| Player | Participant ID | Preset | Vibe status | Words | Hotwords | Audible speech | Gameplay | Evidence |
|---|---|---:|---|---:|---|---|---|---|
| -Zpp2Tj1c | 6a0378996980c8d27bcdfa93 | 3 | matched | 4 | none | Low | Low | Only repeated “Thank you.” |
| CP3PghqeM | 65f4ab7884f8411c9e11a34e | 2 | matched | 16 | none | Low | Low | Eight repetitions of “Thank you.” |
| hE6TpgrgI | 63643728a38eaad0e7a70ee4 | 4 | empty | 46 | none | High | None | Coherent speech mentions gaming, but the conversation is about dried treats and food for a pet rather than game coordination. |

Whisper-silent eligible players: `TIb2LsSC8` (participant `69fce5f3543a5fb23a96fd38`, preset 1).

### session_20260723-203907_9mIaknYSH

Room assessment: **Very low** — Only five generic words across two players and no hotwords.

| Player | Participant ID | Preset | Vibe status | Words | Hotwords | Audible speech | Gameplay | Evidence |
|---|---|---:|---|---:|---|---|---|---|
| 0_WNsLsjN | 69825650f219984e315f7891 | 4 | empty | 3 | none | Low | Low | Only “Thank you. So,” |
| y9yegTK7V | 66fcd1c4584eed5dbd49859c | 1 | matched | 2 | none | Low | Low | Only “Thank you.” |

Whisper-silent eligible players: `lM2dFGalR` (participant `694555b4beadda60a5901ec0`, preset 2), `m01-Bv0El` (participant `6a17e40e01612348992aa0ec`, preset 3).

## Important interpretation details

- Exact hotword absence is not proof of no gameplay. For example, `436oI0Ndk` says “I gave you a plate,” and `ZmWkYo1x-` mentions carrying and a game without using a requested hotword.
- WhisperX sometimes renders likely domain words as homophones. In `NaJ7mkBdD`, `jCKIAvZvA` also says “Got a stick” and “Top stake,” which may be misrecognitions of “steak” but are not included in the exact hotword counts.
- A hotword alone is not decisive. “Steak” in a five-word team utterance is contextually strong, while an isolated word amid repeated generic text is weaker.
- Long coherent off-topic transcripts probably reflect real audible speech or media, but not necessarily the participant or the game. This is especially important for `vb4B-qdXV`, `Myty_SCuO`, and `99TH51Ssj`.

## Appendix

- [`whisper_only_room_player_hotwords.csv`](whisper_only_room_player_hotwords.csv) contains all 36 eligible player tracks, complete Whisper task text, hotword counts, metadata, and manual ratings.
- The analysis is reproducible with [`scripts/analyze_whisper_only_gameplay_evidence.py`](../../scripts/analyze_whisper_only_gameplay_evidence.py).
