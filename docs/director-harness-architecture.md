# Director's Harness vs. Brain Size

> **Core Product Thesis:** PanelPress is a **Bring-Your-Own-Brain Director's Harness**. We do not depend on a single frontier model to hand-hold comic quality — we engineer the director's tools, deterministic craft gates, and iterative table-read workflow so **any LLM brain (from a local 7B–35B model to a cloud frontier model) becomes a strong comic director**.

---

## 1. The Problem: Why Raw Model Size Fails on Comics

When a single LLM prompt is asked to invent a plot, manage panel geometry, lock character appearances, write dialogue, place sound effects, and maintain page-to-page continuity in one pass, two predictable failure modes emerge — especially on smaller local models:

1. **Cryptic Telegram & Slop Drift:** Short models compress dialogue into 3-word fragments, copy-paste character catchphrases (`sample_lines`), let off-screen characters speak, teleport characters between rooms without location bridges, or fall back on stock AI clichés (`"Not X, [Name] -- Y"`, `"Too late!"`, `"Enjoy the dark"`).
2. **Cold-Reader Checklist Syndrome (Spine-Dump Exposition):** Even when a model knows the story outline, a single-axis "make sure the plot is clear" rubric pushes it to cram plot bullets verbatim into balloons — producing robotic non-contraction thesis statements (`"Without control, tax ledgers fail. Authority must be upheld."`), self-narrated protagonist flaws (`"I left that override pin for Hale."`), status-log speech (`"Escapement key located. Left coat pocket."`), overcrowded 4–5 balloon panels, and captions that repeat the balloon next to them.

The fix is **not** waiting for a bigger model. The fix is **decoupling narrative craft from image generation** and wrapping every director brain in a structured, verifiable harness.

---

## 2. The 4-Pass Writers' Room Architecture

PanelPress decomposes comic writing into four narrow, verifiable passes (`src/panelpress/writers_room.py`) that preserve 100% of existing rendered panel artwork:

```
Pass 1: Story Spine (No art prompts, no balloons)
   └─ Locks concrete human stakes, protagonist goal/flaw, plain-English
      antagonist plan, climax mechanism, and setup -> payoff chain.
          │
          ▼
Pass 2: Causal Visual Beat Sheet
   └─ Locks page-to-page spatial/causal bridges (entering_from -> page_goal
      -> conflict_turn -> exiting_to), per-slot dramatic function, breakout
      edges, and 25–35% silent breathing room.
          │
          ▼
Pass 3: Scene-by-Scene Subtext Dialogue (1 interior page per LLM call)
   └─ Injects locked Story Spine + previous-page spoken carry-over + visible
      cast per slot + Voice Fingerprints (with `sample_lines` withheld to
      eliminate small-model catchphrase parroting) + Bad (Spine-Dump) vs.
      Good (Subtext Table-Read) few-shot calibration examples.
          │
          ▼
Pass 4: Deterministic Gates + Dual Cold-Reader Blind Table Read + Surgical Editor
   └─ Runs deterministic Anti-Slop & Story Coherence lint + Blind Cold-Reader
      audit (synopsis & spine hidden) scoring BOTH `clarity_score` and
      `naturalness_score`, then surgically edits only flagged pages (or all
      interior pages on global defects) with an automatic regression rollback
      guard.
```

---

## 3. Deterministic Craft Gates (`src/panelpress/script_lint.py`)

Before any model's output is trusted, PanelPress runs fast, zero-LLM deterministic checks across the entire issue:

### Anti-Slop Dialogue Gate (`SLOP_LINT_CODES`)
| Code | What It Catches |
| :--- | :--- |
| `ai_slop_antithesis` | `"Not X, [Name] -- Y"`, `"It's not X -- it's Y"`, `"You think X, but Y"` crutches |
| `ai_slop_cliche` | Stock melodrama (`"Too late, [Name]"`, `"You dare"`, `"Enjoy the dark"`, etc.) |
| `overlong_balloon` | Balloons `>= 15` words (modern comic median is 6 words, p90 is 13) |
| `overcrowded_panel_balloons` | `> 2` balloons in a standard panel slot, or `> 3` in a wide splash/dialogue panel |
| `caption_balloon_duplication` | Captions repeating `>= 50%` of stemmed content words from balloons on the same slot or page |
| `ellipsis_split_balloon` | Same speaker splitting one sentence across consecutive `... / ...` balloons |
| `narrator_dialogue_leak` | `"SPEAKER: ..."` spoken lines leaked into narrator captions |
| `redundant_narrator_caption` | `> 18`-word exposition captions or excessive issue-wide voiceover density |
| `never_says_violation` | Character uttering a phrase forbidden in their Cast Voice Fingerprint `never_says` |
| `low_silent_panel_ratio` | `< 25%` wordless interior panels (target 30–40% visual breathing room) |
| `voice_homogeneity` | All main speakers converging to identical long sentence cadence (`>= 8.5` words/balloon, narrow spread) |

### Story Coherence Gate (`COHERENCE_LINT_CODES`)
| Code | What It Catches |
| :--- | :--- |
| `sample_line_parroting` | Verbatim or high-overlap copy-pasting of Cast Bible `sample_lines` |
| `speaker_not_in_panel` | Speech/shout assigned to a cast member not bound to or drawn in that panel |
| `cryptic_telegram_dialogue` | Over-compressed 3–4 word fragments hiding stakes and cause-and-effect |
| `thin_issue_narrative` | `< 14` spoken words/page across a multi-page speaking issue |
| `unbridged_scene_jump` | Location change across consecutive pages with no place/time bridge caption or orienting line |
| `missing_story_spine` | Multi-page issue lacking a locked `StorySpine` |
| `repeated_line_across_issue` | Identical spoken line looped across multiple panels |

---

## 4. Orthogonal Dual Cold-Reader Gate (`ColdReaderAudit`)

A single plot-clarity score encourages models to dump spine bullets into dialogue. PanelPress therefore evaluates the blind script (with `synopsis` and `story_spine` stripped) on **two orthogonal 0–100 axes**, both of which must score **`>= 78`** to pass:

1. **`clarity_score` (0–100):** Can a first-time reader state in plain English what is happening, what goes wrong if the hero fails, what the villain wants, how characters move between rooms, and how the climax resolves?
2. **`naturalness_score` (0–100, Read-Aloud Table-Read Test):** Do the lines sound like distinct humans talking under pressure? Heavily penalizes textbook spine-dumps, characters reciting their own flaw out loud, robotic non-contraction thesis statements, status-log speech, caption/balloon echo, and homogeneous cadence; rewards contractions, interruptions, deflection, subtext, and contrasting speaker lengths.

Both scores are persisted in `ColdReaderAudit` (`project.latest_story_audit`), verified consistently across `GET` and `POST /api/projects/{slug}/writers-room/story-audit`, and displayed in the Cockpit UI (`Clarity` + `Naturalness` pills).

---

## 5. End-to-End Director Wiring

The harness is not an isolated script — it is wired into every authoring surface in PanelPress:

- **Built-In Showrunner (`src/panelpress/showrunner.py`):** Exposes first-class tools `plan_story_spine`, `audit_story_coherence` (read-only), and `run_writers_room_polish`, backed by a system prompt that directs any attached brain through Spine → Subtext Dialogue → Dual Cold-Reader Audit → Surgical Polish.
- **Longform Chapter Runner (`src/panelpress/chapter_runner.py`):** Supports an opt-in `run_writers_room: true` (`"writers_room"`) stage before cast sheets, rendering, TTS, and export, with graceful deterministic fallback if no writer LLM is configured.
- **Storyboard Scaffolder (`src/panelpress/storyboard_service.py`):** Honors `story_spine` and `page_beats` (enforcing locked silent panels, applying `breakout_edges` and `cross_gutter_lettering`), and enforces per-panel balloon caps (`<= 2` standard, `<= 3` wide splash/dialogue).
- **MCP Server & REST API:** External agent directors (Claude, Gemini, local tool-calling agents) invoke the exact same tools (`plan_story_spine`, `audit_story_coherence`, `rewrite_dialogue_writers_room`) and async job polling (`async_mode=true` → HTTP 202 → `GET /api/jobs/{job_id}`).

---

## 6. Small-Brain Hardening Patterns

To keep 7B–35B local models reliable end-to-end without manual intervention:

- **Single-Page Focused Context:** Pass 3 and Pass 4 edit one page at a time so local models never truncate a 6-page JSON payload.
- **Schema Normalization:** Accepts `{"pages": [...]}`, `{"page": {...}}`, `{"page_number": "Page 3", "slots": {...}}`, bare `{"s1": {...}}` slot maps, uppercase slot keys (`S1`), string captions, and non-numeric `breakout_strength`.
- **Cover-Page Isolation:** `force_page_number=True` prevents a misnumbered page response from overwriting Front/Back Cover slots.
- **Silent-Wipe Retry:** Automatically retries once if a local model empties all balloons/captions on a speaking page.
- **Pass 4 Regression Rollback Guard:** Snapshots `working.pages` before each Pass 4 edit and rolls back if an edit wipes dialogue or degrades deterministic coherence/slop metrics.
- **Global-Edit Trigger Coverage:** `voice_homogeneity`, `overcrowded_panel_balloons`, `caption_balloon_duplication`, `low_silent_panel_ratio`, `cryptic_telegram_dialogue`, `thin_issue_narrative`, and Cold-Reader `naturalness_score < 78` automatically trigger full interior-page Pass 4 review instead of skipping pages.
- **Fast Local/NPU Mode (`fast_local=True`):** Across all local/NPU writer adapters (`tiiny_ai`, `lm_studio`, `ollama`, `mlx_local`), Writers' Room and Cold-Reader passes explicitly cap chain-of-thought thinking tokens (`enable_thinking=False` with automatic HTTP 400 fallback for servers that omit `chat_template_kwargs` / `think`), bound `max_tokens` (`2048–2560`), and cap Pass 4 to 1 surgical editor round — eliminating 13+ minute local reasoning stalls.
- **Async Job Execution:** Local 35B models can still take 3–6 minutes across 4 passes; `async_mode=true` prevents HTTP timeouts and streams live pass progress to the Cockpit UI.

---

## 7. Clean-Room Empirical Benchmarks

### A. Small-Brain Local Autonomy Proof (End-to-End 4-Pass Run, Zero Cloud Assist)

A 4-page comic (1 cover + 3 interior pages) was seeded with simultaneous narrative & dialogue defects: 3x `sample_line_parroting`, `speaker_not_in_panel`, `unbridged_scene_jump`, `missing_story_spine`, `overcrowded_panel_balloons` (4 balloons stacked in one panel), `caption_balloon_duplication`, plus verbatim spine-dump exposition, stock AI clichés, and robot status-log speech.

| Metric | Flawed Baseline | Local 35B MoE (LM Studio) | Local NPU 35B MoE (`Qwen4-35B`, `fast_local=True`) |
| :--- | :---: | :---: | :---: |
| Deterministic Coherence Score | `36` / `10` (`7` defects) | **`94 / 100`** (`0` defects) | **`100 / 100`** (`0` defects) |
| Anti-Slop Defect Count | `2` / `5` | `1` (`0` overcrowded, `0` dup) | **`0`** |
| Sample-Line Parrots / Speaker Errors / Jumps | `3` / `1` / `1` | **`0` / `0` / `0`** | **`0` / `0` / `0`** |
| Story Spine Locked | No | **Yes (autonomous)** | **Yes (autonomous)** |
| Pass 4 Regression Rollback Guard | — | Verified | **Triggered & preserved `100/100` script** |
| Independent Blind Audit (`Clarity` / `Naturalness`) | N/A | **`85` / `82`** (`88` combined) | **`85` / `82`** (`91` combined, **PASS**) |
| JSON Crashes / Cover Corruption / Silent Wipes | — | **`0` / `0` / `0`** | **`0` / `0` / `0`** |
| End-to-End 4-Pass Wall-Clock Latency | — | `525.8s` (2 editor passes) | **`258.7s`** (`fast_local=True`, `enable_thinking=False`) |

### B. Full-Issue Local Origination Proof (100% Local Brain + Local NPU Diffusion)

From a single 1-sentence noir premise, PanelPress's built-in Showrunner and 4-Pass Writers' Room driven by a local 35B MoE brain authored the Cast Bible, Voice Fingerprints, Story Spine, Causal Page Beats, 4 pages (front cover + 3 interior pages, 12 panels), and dynamic cross-gutter lettering — while all 2 cast sheets and 12 panels were rendered on a local NPU (`Z-Image-Turbo`, ~45–80s/panel) with zero cloud LLM writing and zero cloud image generation:

| Verification Axis | Measured Result |
| :--- | :--- |
| Writer Brain / Art Renderer | Local 35B MoE (`lm_studio`) / Local NPU (`Z-Image-Turbo`) |
| Deterministic Coherence / Anti-Slop | **`100 / 100`** (`0` coherence issues, `0` slop issues) |
| Independent Blind Audit (`Clarity` / `Naturalness`) | **`85 / 100`** Clarity, **`80 / 100`** Naturalness (**PASS**, `90` combined) |
| Page Critic Scores (All 4 Pages) | **`100 / 100`** on Pages 1–4 (`0` critic defects) |
| Per-Page Dynamic Musical Score Arc (`v3` + `1.2s` equal-power crossfades) | `noir_detective` → `tense_thriller` → `quiet_melancholy` (`2` transitions) |
| Motion Comic MP4 Loudness (`ffmpeg ebur128`) | `-16.8 LUFS`, `-1.0 dBTP`, `-12.32 dB` score-to-dialogue balance |

### C. 4-Issue Anthology Quality Upgrade (Dual-Gate + Dynamic Page Scores)

| Anthology Issue | Deterministic Coherence | Anti-Slop Issues | Cold-Reader Clarity | Cold-Reader Naturalness | Score Transitions (`1.2s` Equal-Power) | MP4 `ebur128` (`LUFS` / `dBTP` / `Score:Dlg`) | Gate Passed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Issue #01 — Glass Observatory | `100 / 100` | `0` | `85 / 100` | `82 / 100` | `3` (`noir` → `thriller` → `heroic` → `quiet`) | `-17.8` / `-1.2` / `-11.86 dB` | **PASS** |
| Issue #02 — Crimson Lantern Scroll | `100 / 100` | `0` | `90 / 100` | `85 / 100` | `3` (`edo` → `thriller` → `heroic` → `quiet`) | `-17.7` / `-1.1` / `-11.94 dB` | **PASS** |
| Issue #03 — Azure Zephyr Cipher | `100 / 100` | `0` | `85 / 100` | `83 / 100` | `3` (`jazz` → `thriller` → `noir` → `quiet`) | `-17.2` / `-1.0` / `-12.69 dB` | **PASS** |
| Issue #04 — Ashen Reliquary | `100 / 100` | `0` | `85 / 100` | `80 / 100` | `3` (`gothic` → `thriller` → `heroic` → `quiet`) | `-16.8` / `-1.2` / `-11.12 dB` | **PASS** |
