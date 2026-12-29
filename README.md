# AlgoScout — Voice Interview & Career Coach

**An agentic backend for interview practice and career coaching: two LangGraph state machines (21 nodes), dual-Groq model routing, Deepgram Aura speech output and Supabase-backed session state — in one FastAPI service.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph-1C3C3C)
![Groq](https://img.shields.io/badge/Groq-8B%20%2B%2070B-F55036)
![Deepgram](https://img.shields.io/badge/Deepgram-Aura%20TTS-E042FF)
![Supabase](https://img.shields.io/badge/Supabase-Postgres-3FCF8E?logo=supabase&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

> **Showcase repository.** The production source is private. This repository documents the architecture, the contract of every node and the coach report-card schema. No source code, prompt text, credentials or live endpoints are published here.

---

## What it does

**Interview mode.** Pick a job and a session length. An AI interviewer greets you by name, asks one question at a time, scores every answer as you speak, raises or lowers difficulty based on a running score, probes when an answer is weak, and closes on a fixed question budget. When the session ends you get a structured report card: 0–100 overall, five scored dimensions, strengths, gaps, drills and a hire-likelihood verdict.

**Coach mode.** Between interviews the same service is a career chat. It routes each message (greeting, emotional, off-topic, profile update, career), grounds answers in the user's real pipeline data, can propose profile edits for confirmation, and refuses coding/off-topic requests outright.

Both modes share one property: the model writes prose, but it never decides state. Counters, budgets, thresholds, routing and grounding are computed in code.

---

## At a glance

| | |
|---|---|
| **Service** | FastAPI (Python 3.11), Server-Sent Events over `text/event-stream` |
| **Orchestration** | LangGraph `StateGraph` — 2 compiled graphs, **21 nodes total** (7 interview + 14 chat) |
| **Fast model** | Groq `llama-3.1-8b-instant` — intent classification, entity extraction, answer scoring |
| **Language model** | Groq `llama-3.3-70b-versatile` — streamed interviewer and coach replies |
| **Speech in** | Browser Web Speech API (`SpeechRecognition`, interim results), sent as text |
| **Speech out** | Deepgram Aura neural TTS (`aura-asteria-en` / `aura-orpheus-en`), audio returned to the browser |
| **State** | Supabase Postgres — profiles, resumes, jobs, `interview_sessions`, `session_conclusions`, `coach_conversations`, `api_usage`, `monitor_logs` |
| **Caching** | Turn-1 session snapshot with a dirty flag for invalidation |
| **Transport** | SSE deltas of 12 characters, OpenAI-style, terminated by `[DONE]` |

---

## Architecture

```mermaid
flowchart LR
    subgraph CLIENT["Browser client"]
        MIC["Microphone<br/>Web Speech API"]
        UI["Interview / coach UI"]
        PLAYER["Audio playback"]
    end

    subgraph SVC["FastAPI service"]
        API["SSE endpoints<br/>/interview · /interview/feedback · /chat"]
        IG["Interview graph<br/>7 nodes"]
        CG["Career chat graph<br/>14 nodes"]
        HEALTH["Health + usage"]
    end

    DB[("Supabase Postgres<br/>profiles · resumes · jobs<br/>interview_sessions · session_conclusions")]
    G8["Groq<br/>llama-3.1-8b-instant"]
    G70["Groq<br/>llama-3.3-70b-versatile"]
    TTS["Server-side TTS proxy<br/>Deepgram Aura"]

    MIC -->|"final transcript"| UI
    UI -->|"text turn + history"| API
    API --> IG
    API --> CG
    IG --> DB
    CG --> DB
    IG -->|"score 1-10"| G8
    CG -->|"classify · extract"| G8
    IG -->|"reply"| G70
    CG -->|"reply"| G70
    API -->|"12-char SSE deltas"| UI
    UI -->|"speak reply"| TTS
    TTS -->|"audio/mpeg"| PLAYER
    HEALTH --> G8
    HEALTH --> DB
```

The client owns the transcript and re-posts the message list each turn; the service owns everything else. That keeps the API stateless per request while the graph rehydrates the session from Postgres.

### The two graphs

| Graph | Nodes | Entry | Terminals | Trigger |
|---|---:|---|---|---|
| Voice interview agent | 7 | `retrieve_profile` | `responder` | `POST /interview` |
| Career chat coach | 14 | `retrieve_profile` | 5 branches (`greeting`, `emotional`, `off_topic`, `profile_update`, `career`) | `POST /chat` |

---

## Graph 1 · Voice interview agent (7 nodes)

```mermaid
flowchart TD
    A["1 retrieve_profile<br/>profile + resume, snapshot on turn 1"] --> B["2 load_job_context<br/>job row + missing_skills"]
    B --> C["3 load_interview_state<br/>question_count + difficulty"]
    C --> D["4 answer_evaluator<br/>score 1-10, EMA update"]
    D --> E["5 build_context<br/>job · skills · gaps · budget · instruction"]
    E --> F["6 session_saver<br/>upsert messages + score"]
    F --> G["7 responder<br/>70B interviewer turn"]
    G --> H(["END"])

    R{{"interview_router<br/>end · probe · next"}} -.->|"instruction"| E
    R -.->|"closing behaviour"| G
```

The graph is deliberately linear: every turn runs all seven nodes. The only branch — `end` / `probe` / `next` — is a pure function of the state, evaluated inside `build_context` and `responder` rather than as a graph edge, so the question budget can never be skipped by a routing mistake.

### Node by node

| # | Node | What it does | Why it is architecturally necessary |
|---:|---|---|---|
| 1 | `retrieve_profile` | Loads the candidate profile and the latest tailored resume. On the first turn it writes both onto the `interview_sessions` row (`cached_profile`, `cached_resume`); later turns read that snapshot instead of querying again. | A 20-question interview would otherwise re-read two tables on every turn for inputs that cannot change mid-session. Turn-1 DB caching removes ~19 redundant round trips per session. |
| 2 | `load_job_context` | Fetches the target job row and lifts `missing_skills` out of its `score_breakdown` into `skills_gap`. | The interview has to interrogate *this* job, not a generic role — and the skill gap is what makes probing targeted instead of random. |
| 3 | `load_interview_state` | Counts assistant messages into `question_count` and derives `difficulty` from `running_score` (≥7.5 hard, ≥5.0 medium, below that easy). | Budget and difficulty are bookkeeping. Computing them in code keeps the budget exact and stops the model from inventing its own sense of progress. |
| 4 | `answer_evaluator` | Scores the latest answer 1–10 with the 8B model and folds it into a running average: `(prev × questions + score) / (questions + 1)`. | One cheap call per turn supplies the adaptation signal. An EMA over answers smooths a single noisy grade, so one weak answer does not collapse the whole interview. |
| 5 | `build_context` | Assembles `interview_context`: role, company, description (first 1,000 chars), candidate skills, experience summary, top-5 gaps, question index against budget, difficulty, and the routing instruction (`probe` / `next` / `end`). | Isolates prompt assembly from generation. This is the single place where budget, difficulty and gaps become instructions — the only node that decides what the interviewer should *do* next. |
| 6 | `session_saver` | Upserts `messages` and the running score into `interview_sessions` **before** the reply is generated. | Durability. If the browser drops or the process restarts, the transcript and score survive, and the report card still has something to grade. |
| 7 | `responder` | Streams the interviewer's turn with the 70B model over the last 12 messages. Translates the `__ALGO_START__` sentinel into the opening greeting, and closes politely when the router says `end`. | Persona, turn-taking and the opening move live here. The 12-message window bounds context cost as sessions grow to 20 questions. |

### Interview state contract

| Field | Set by | Purpose |
|---|---|---|
| `user_id`, `session_id`, `job_id` | request envelope | Identity + session scoping for reads and the cache |
| `messages` | request (client transcript) | Conversation source of truth; last 12 used by the responder |
| `profile`, `resume` | `retrieve_profile` | Immutable session inputs, cached on turn 1 |
| `job`, `skills_gap` | `load_job_context` | Role, description, and the missing-skill priorities |
| `question_count`, `difficulty` | `load_interview_state` | Budget position and difficulty band |
| `running_score` | request (default 5.0), then `answer_evaluator` | Smoothed performance signal |
| `duration_minutes` | request (default 15) | Selects the question budget |
| `interview_context` | `build_context` | The assembled grounding + instruction block |
| `final_response` | `responder` | Streamed reply text |
| `elapsed_seconds`, `last_question_topic` | — | Reserved in the schema; not populated by the current nodes |

### The adaptation loop

```
answer → score 1-10 (8B) → running_score EMA → difficulty band → route → next instruction
```

| Session length | Question budget |
|---:|---:|
| 5 min | 4 |
| 10 min | 7 |
| 15 min | 10 |
| 20 min | 14 |
| 30 min | 20 |

**Routing rule** (`interview_router`, evaluated before every reply):

1. `question_count ≥ budget` → **end** (close and thank the candidate)
2. `running_score < 4.0` → **probe** (stay on the topic, ask for a concrete example)
3. otherwise → **next** (move on at the current difficulty band)

**Difficulty bands:** `running_score ≥ 7.5` hard · `≥ 5.0` medium · `< 5.0` easy.

---

## Graph 2 · Career chat coach (14 nodes)

```mermaid
flowchart TD
    A["1 retrieve_profile"] --> B["2 analyze_history"]
    B --> C["3 smart_classifier"]
    C --> D["4 router"]

    D -->|greeting| G1["5 greeting_responder"] --> E1(["END"])
    D -->|off_topic| G3["6 off_topic_rejector"] --> E3(["END"])
    D -->|profile_update| P1["7 profile_update_detector"] --> P2["8 profile_update_responder"] --> E4(["END"])
    D -->|career| C1["9 career_reasoning"] --> C2["10 resume_grounder"] --> C3["11 apply_tooling"] --> C4["12 consistency_checker"] --> C5["13 responder"] --> E5(["END"])
    D -->|emotional| G2["14 emotional_responder"] --> E2(["END"])
```

### Node by node

| # | Node | What it does | Why it is architecturally necessary |
|---:|---|---|---|
| 1 | `retrieve_profile` | Short-circuits pure greetings (no DB read, flags `_is_greeting`); otherwise reads the session snapshot from `session_conclusions` when `cache_dirty` is false, else fetches profile + latest resume in parallel. | Cheap first turn. Greetings must not touch the cache: a greeting turn would otherwise snapshot an empty profile and poison every later message in that session. |
| 2 | `analyze_history` | Rebuilds the session context: top-5 approved jobs, top-5 pending with score ≥ 7, last 3 interview summaries (score, verdict, hire likelihood, top gaps, sections under 60), prior conclusions, and a top-10 frequency list of missing skills — then writes one compact snapshot back and clears `cache_dirty`. | The coach can only be useful if it answers with real pipeline data. One cached blob also means a 14-node graph costs a single read per session instead of six. |
| 3 | `smart_classifier` | Classifies the turn into `greeting` / `emotional` / `off_topic` / `profile_update` / `career`. A regex pre-check catches "add X to my skills" phrasing before the model runs; greeting is only allowed on the first message; any failure defaults to `career`. | Routing is what stops a career coach from answering a weather question with a bulleted plan, or a frustrated message with a process diagram. The regex net closes a real misroute where skill edits were classified as career questions. |
| 4 | `router` | Pure pass-through that maps `detected_route` onto five conditional edges. | Keeps branching explicit and inspectable, separate from the classification call. |
| 5 | `greeting_responder` | Short, name-aware greeting; explicitly does not dump career data. | The first message sets the tone; an unprompted metrics dump is the fastest way to lose the user. |
| 6 | `off_topic_rejector` | Fixed refusal, **no model call**. | Deterministic scope boundary at zero cost — and it cannot be talked out of it. |
| 7 | `profile_update_detector` | Extracts `{field, proposed, action_type, understood}` from the message, feeding the last 6 turns so pronouns ("add am nah") resolve to the skill actually under discussion. Validates the field against a whitelist, then merges `add` / `remove` against the current value. | Profile edits are the one place the coach writes user data. Extraction in code + field whitelist + list merge means the model proposes a change but cannot silently replace a skills array. |
| 8 | `profile_update_responder` | Confirms what it understood, says the change is prepared for review, and marks the session cache dirty. | The user applies the change, not the model. The dirty flag forces the next turn to re-read a fresh profile instead of serving the stale snapshot. |
| 9 | `career_reasoning` | No model call: derives an experience tier from years of experience and classifies intent by keyword rules into nine intents (resume help, cover letter, interview prep, learning path, salary negotiation, rejection support, positioning, app navigation, general career). | Tier and intent are routing facts, not opinions. Deterministic derivation is free, stable and testable. |
| 10 | `resume_grounder` | For the four resume-relevant intents, builds `resume_context` from the tailored resume: summary, skills, up to 3 roles. | Gates token spend to the turns that actually need resume text; the other five intents skip it entirely. |
| 11 | `apply_tooling` | Assembles `career_context`: candidate profile, a confirmed-skills-only block, target roles, geographic constraint, applied and pending jobs, recurring gaps (for the four gap-sensitive intents), last 3 interview summaries, resume context, prior conclusions, and the per-intent instruction. | A single auditable grounding payload instead of context assembled ad hoc in a prompt. This is also where "never invent skills" is enforced structurally, by listing only confirmed skills. |
| 12 | `consistency_checker` | Records per-intent conclusions (tier, gaps) into `session_conclusions` and carries them forward. | A multi-turn coach that re-reads state every turn will otherwise contradict its own earlier advice. Persisting conclusions keeps the session's story straight. |
| 13 | `responder` | Streams the coach reply with the 70B model over the last 10 messages plus `career_context`. | The only node that writes prose on this branch. Everything upstream is data shaping, which makes output quality debuggable one stage at a time. |
| 14 | `emotional_responder` | Short, plain-text, grounded acknowledgment, two sentences max, no questions, no invented numbers. Detects fatigue/closure signals ("I'm done for today", "take a break") and switches to a 10-word acknowledgment that suggests nothing. | An emotional turn needs a different shape from a strategy answer — and a tired user needs a different shape again. Separate prompts behind this terminal node make both structural guarantees rather than prompt hopes. |

### Routing

| Route | Nodes executed | Output |
|---|---|---|
| `greeting` | 1 → 5 | Short greeting, no data |
| `off_topic` | 1 → 6 | Fixed refusal, no model call |
| `profile_update` | 1 → 7 → 8 | Confirmation + an `action` event carrying the proposed change |
| `career` | 1 → 9 → 10 → 11 → 12 → 13 | Full grounded answer, streamed |
| `emotional` | 1 → 14 | 1–2 sentence acknowledgment, grounded in real data |

### Chat state contract

| Field | Set by | Purpose |
|---|---|---|
| `user_id`, `session_id`, `user_message`, `messages` | request envelope | Identity, session scoping, and the turn being answered |
| `profile`, `resume` | `retrieve_profile` | Session-cached identity and resume |
| `applied_jobs`, `pending_jobs`, `recent_interviews`, `skills_gap` | `analyze_history` | Compact pipeline + interview history |
| `previous_conclusions` | `analyze_history`, `consistency_checker` | Per-intent conclusions carried across turns |
| `detected_route` | `smart_classifier` | Branch selector |
| `detected_intent`, `experience_tier` | `career_reasoning` | Grounding mode + seniority framing |
| `resume_context` | `resume_grounder` | Resume excerpt, present only for the four resume intents |
| `career_context` | `apply_tooling` | Final grounding payload |
| `profile_update` | `profile_update_detector` | Proposed change, emitted to the client as an `action` event |
| `final_response` | one of the five responders | Streamed reply text |
| `_cache_hit`, `_is_greeting` | `retrieve_profile` | Internal control flags |
| `rejected_jobs`, `session_history` | — | Reserved in the schema; not populated by the current nodes |

---

## The voice loop

```mermaid
sequenceDiagram
    autonumber
    participant U as Candidate
    participant B as Browser
    participant F as FastAPI
    participant S as Supabase
    participant G8 as Groq 8B
    participant G70 as Groq 70B
    participant D as Deepgram Aura

    U->>B: answers out loud
    B->>B: Web Speech API, interim + final transcript
    B->>F: POST /interview  (messages, duration, running score)
    F->>S: turn 1: read profile + resume, snapshot to session
    F->>S: job row, skills gap
    F->>G8: score this answer 1-10
    G8-->>F: numeric score
    F->>F: EMA update → difficulty band → route (end / probe / next)
    F->>G70: generate interviewer reply, last 12 messages
    G70-->>F: reply text
    F->>S: upsert messages + running score
    F-->>B: SSE deltas, 12 chars per frame, then [DONE]
    B->>D: synthesize reply (TTS proxy, server-side key)
    D-->>B: audio/mpeg
    B->>U: interviewer speaks
    Note over U,B: closing phrase or budget reached → session ends
    B->>F: POST /interview/feedback  (full transcript)
    F-->>B: report card JSON
```

Two transport details worth knowing:

- The graph runs to completion, then the reply is emitted as **12-character SSE deltas** in OpenAI-style envelopes terminated by `[DONE]`. Chunking is a transport detail applied after generation, not provider token streaming.
- Speech is asymmetric by design: **input is the browser's speech engine**, **output is Deepgram Aura**. The Deepgram key stays server-side behind a TTS proxy, so the browser never sees it.

---

## The coach report card

`POST /interview/feedback` sends the transcript through the 70B model once, asking for JSON only, and saves the result on the session row with a completion timestamp.

```json
{
  "overall_score": 0,
  "overall_verdict": "<one sentence>",
  "sections": [
    { "category": "Communication",           "score": 0, "strength": "<string>", "improvement": "<string>" },
    { "category": "Technical Knowledge",     "score": 0, "strength": "<string>", "improvement": "<string>" },
    { "category": "Confidence & Delivery",   "score": 0, "strength": "<string>", "improvement": "<string>" },
    { "category": "Relevance of Answers",    "score": 0, "strength": "<string>", "improvement": "<string>" },
    { "category": "Storytelling & Examples", "score": 0, "strength": "<string>", "improvement": "<string>" }
  ],
  "top_strengths": ["<string>", "<string>", "<string>"],
  "critical_gaps": ["<string>", "<string>", "<string>"],
  "recommended_drills": [
    { "drill": "<name>", "why": "<reason>", "how": "<method>" }
  ],
  "hire_likelihood": "Strong Yes | Yes | Maybe | No",
  "coach_note": "<string>"
}
```

| Field | Shape | Notes |
|---|---|---|
| `overall_score` | integer 0–100 | Top-line score for the session |
| `overall_verdict` | string | One sentence, verdict first |
| `sections[]` | 5 fixed objects | Same five dimensions every session, so scores are comparable across attempts |
| `top_strengths[]`, `critical_gaps[]` | 3 strings each | Bounded lists keep the card scannable |
| `recommended_drills[]` | `drill` / `why` / `how` | Actionable, not just diagnostic |
| `hire_likelihood` | enum | Four-value scale |
| `coach_note` | string | Short motivational close |

The five categories are fixed in the contract rather than chosen by the model, which is what makes two report cards comparable.

### The card feeds the coach

The report card is not a dead end. `analyze_history` reads the last 3 interview sessions and compresses each into a summary — date, overall score, verdict, hire likelihood, top-3 gaps, and any section below 60 — and `apply_tooling` injects those summaries into the chat context. The coach can therefore say "your last three interviews scored 62, 68, 71, and delivery is the only section under 60" without ever loading a raw transcript into the chat prompt.

That is the loop: **interview produces evidence → evidence becomes summary state → coach acts on it → next interview is targeted at the gaps.**

---

## Service surface

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/interview` | Runs the 7-node graph; returns SSE deltas + `[DONE]` |
| `POST` | `/interview/feedback` | Grades a finished transcript; returns and stores the report card |
| `POST` | `/chat` | Runs the 14-node graph; streams deltas, plus an `action` event when a profile change was proposed |
| `POST` | `/profile/update` | Applies a user-confirmed profile change and marks that user's session caches dirty |
| `GET` | `/health` | Pings Groq (single token) and Supabase; returns `ok` or `degraded`, with `rate_limited` surfaced separately |
| `GET` | `/usage/today` | Aggregates per-feature token usage for the current UTC day |

**Observability.** The prose calls (chat, greeting, emotional, interview turn, feedback) asynchronously log feature, model and estimated token counts to `api_usage`; the 8B classification and scoring calls are deliberately not metered, so per-feature costs stay readable. Chat turns are persisted to `coach_conversations`, and errors plus health transitions go to `monitor_logs`. The health check distinguishes a Groq 429 from a hard failure, so rate limiting is diagnosable rather than a generic outage.

**Out of scope for this document.** The same process also hosts an auto-apply dispatcher that drives browser automation on Modal. It is a separate feature with its own graph and is intentionally not described here.

---

## Design decisions

- **The graph is scaffolding, not a suggestion.** Question budget, difficulty bands, probe threshold and score averaging are code. The model receives them as instructions and cannot renegotiate them mid-session.
- **Two models, two jobs.** `llama-3.1-8b-instant` at temperature 0 handles classification, extraction and the 1–10 score — short, structured, frequent. `llama-3.3-70b-versatile` handles anything the user reads. The interview path also uses its own Groq key so a burst of interview turns cannot exhaust the chat quota.
- **Cache the expensive reads, invalidate honestly.** Both graphs snapshot session data on turn 1 and reuse it. A dirty flag — set by profile edits and by the explicit update endpoint — forces a refresh on the very next turn instead of waiting for a TTL.
- **Greetings never touch the cache.** A greeting with no profile would otherwise be snapshotted as an empty profile and served for the rest of the session.
- **Grounding is structural.** The chat context lists confirmed skills explicitly and instructs that no others may be introduced; a geographic constraint stops on-site US/EU recommendations for a remote-preference candidate. These are state facts assembled in code, not adjectives in a prompt.
- **Failures fall back, they do not cascade.** A classifier exception routes to `career`, an extraction exception clears `profile_update`, a scoring exception keeps the previous average, and a Supabase error never blocks the reply.
- **Continuity is stored.** Per-intent conclusions are persisted, so the coach stays consistent across many turns and re-reads.

---

## Constants verified in code

| Constant | Value |
|---|---|
| Graphs / nodes | 2 graphs · **7 + 14 = 21 nodes** |
| Question budget by duration | `{5: 4, 10: 7, 15: 10, 20: 14, 30: 20}`, default 15 min → 10 |
| Difficulty bands | `running_score ≥ 7.5` hard · `≥ 5.0` medium · `< 5.0` easy |
| Probe threshold | `running_score < 4.0` |
| Score smoothing | EMA over questions: `(prev × q + score) / (q + 1)` |
| Interview context window | last **12** messages |
| Chat context window | last **10** messages |
| Profile extraction window | last **6** turns (pronoun resolution) |
| SSE chunk size | **12** characters |
| Session cache | turn-1 snapshot + `cache_dirty` invalidation |
| Job context | top **5** approved · top **5** pending with score ≥ 7 |
| Interview history in chat | last **3** summaries, sections under 60 flagged |
| Skill gaps | top **10** by frequency |
| Resume grounding | up to **3** roles |
| Job description in prompt | first **1,000** characters |
| Report-card dimensions | **5** fixed categories |

---

## Trade-offs and next steps

- **Provider token streaming.** Replies are currently chunked after the graph finishes. Streaming tokens straight from the provider would cut time-to-first-audio; the SSE contract would not change.
- **Scorer calibration.** The 1–10 answer score is a single-call judgement. A small graded rubric set per role family would make the EMA more stable and the difficulty bands more meaningful.
- **Prompt budgets.** The assembler sends a fixed set of blocks; trimming the skills-gap and job-description sections per intent would reduce input tokens further.
- **Per-user rate limits.** Quotas are currently handled at the provider key level; per-user limits belong in the service.

## Repository contents

| File | Purpose |
|---|---|
| `README.md` | Architecture, node contracts, report-card schema |
| `LICENSE` | MIT |

This repository intentionally contains **no application source, no prompt text, no credentials, no dataset and no live URLs**. It is a design document, not a distribution of the product.

## License

MIT — see [LICENSE](LICENSE).

Built by [Olalere Johnson Adekunle](https://github.com/ALGORITHMX-eng) · 2026
