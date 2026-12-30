"""4-Pass Writers' Room, Causal Beat Sheet & Cold-Reader Coherence Engine.

Decouples narrative craft & character voice from image-prompt engineering so ANY
director brain — even a small local 7B-35B model — produces clear, grounded,
emotionally compelling comics instead of cryptic fragments or AI slop:

  Pass 1 — Story Spine: locks concrete human stakes, protagonist goal/flaw,
           plain-English antagonist plan, climax mechanism, and setup/payoff chain.
  Pass 2 — Causal Visual Beat Sheet: locks page-to-page spatial/causal bridges
           (entering_from -> page_goal -> conflict_turn -> exiting_to) plus per-slot
           dramatic function and 25-35% silent breathing room.
  Pass 3 — Scene-by-Scene Grounded Dialogue Pass: writes one page at a time with
           locked spine, previous-page carry-over, visible cast in each panel, and
           Cast Voice Fingerprints (zero sample_line parroting, zero cryptic telegrams).
  Pass 4 — Cold-Reader Blind Table Read + Ruthless Line Editor: runs deterministic
           Anti-Slop + Story Coherence checks AND an optional blind Cold-Reader audit
           (hiding the synopsis/spine) to catch anything a first-time reader wouldn't
           understand, then repairs flagged beats without touching rendered artwork.
"""

from __future__ import annotations

import copy
import inspect
import json
import re
from typing import Any, Literal

from pydantic import Field

from panelpress.adapters.writer import extract_json_object, strip_llm_thinking
from panelpress.models import (
    Balloon,
    Caption,
    ColdReaderAudit,
    PageCausalBeat,
    ProjectState,
    SetupPayoffBeat,
    SlotBeatSpec,
    StorySpine,
)
from panelpress.script_lint import (
    audit_dialogue_slop,
    audit_story_coherence,
    lint_project_script,
)
from panelpress.templates_meta import KOMA_TEMPLATES, resolve_template_id

LOCAL_WRITER_ADAPTERS: frozenset[str] = frozenset(
    {"tiiny_ai", "lm_studio", "ollama", "mlx_local"}
)


def is_local_writer_engine(engine: Any) -> bool:
    """Return True if `engine` uses a local/NPU writer adapter that benefits from thinking-token capping."""
    adapter = str(getattr(engine, "adapter", "") or "").strip().lower()
    return adapter in LOCAL_WRITER_ADAPTERS


def build_writers_room_chat_kwargs(
    engine: Any,
    *,
    fast_local: bool = False,
    pass_kind: Literal["spine", "dialogue", "cold_reader"] = "dialogue",
    max_tokens: int | None = None,
) -> dict[str, Any]:
    """Build adapter-aware chat kwargs for Writers' Room & Cold-Reader calls.

    For local/NPU adapters (`tiiny_ai`, `lm_studio`, `ollama`, `mlx_local`), always caps
    chain-of-thought thinking tokens (`enable_thinking=False`) and bounds `max_tokens` /
    per-call timeouts so 4-pass runs finish predictably instead of stalling on runaway CoT.
    """
    is_local = is_local_writer_engine(engine)
    default_tokens = 4096 if pass_kind == "cold_reader" else 6144
    if not is_local:
        return {"max_tokens": int(max_tokens) if max_tokens is not None else default_tokens}

    if fast_local:
        local_cap = 2560 if pass_kind == "spine" else 2048
        eff_timeout = 180.0
    else:
        local_cap = 3584 if pass_kind == "cold_reader" else 4096
        eff_timeout = 210.0

    eff_tokens = (
        min(int(max_tokens), local_cap) if max_tokens is not None else local_cap
    )
    return {
        "max_tokens": max(512, eff_tokens),
        "enable_thinking": False,
        "timeout": eff_timeout,
    }


def call_writers_room_adapter_chat(
    writer_adapter: Any,
    engine: Any,
    messages: list[dict[str, Any]],
    *,
    model: str | None = None,
    temperature: float = 0.45,
    fast_local: bool = False,
    pass_kind: Literal["spine", "dialogue", "cold_reader"] = "dialogue",
    max_tokens: int | None = None,
) -> tuple[str, str | None]:
    """Invoke `writer_adapter.chat(...)` with local/NPU thinking-cap kwargs safely."""
    extra_kw = build_writers_room_chat_kwargs(
        engine,
        fast_local=fast_local,
        pass_kind=pass_kind,
        max_tokens=max_tokens,
    )
    call_kw: dict[str, Any] = {
        "model": model,
        "temperature": float(temperature),
        **extra_kw,
    }
    try:
        sig = inspect.signature(writer_adapter.chat)
        accepts_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        if not accepts_var_kw:
            allowed = set(sig.parameters.keys())
            call_kw = {k: v for k, v in call_kw.items() if k in allowed}
    except (TypeError, ValueError):
        pass

    reply = writer_adapter.chat(engine, messages, **call_kw)
    used_model = str(reply["model"]) if isinstance(reply, dict) and reply.get("model") else None
    clean_txt, _ = strip_llm_thinking(str((reply or {}).get("content") or ""))
    return clean_txt, used_model


STOCK_AI_BANLIST: tuple[str, ...] = (
    "Not X, [Name] -- Y",
    "It's not X -- it's Y",
    "You think X, but Y",
    "You dare...",
    "Too late, [Name]",
    "Enjoy the dark",
    "Time's up, [Name]",
    "Impossible...!",
    "pays empires for...",
    "borrowed night",
    "ellipsis-split double balloons (... / ...)",
    "SPEAKER: ... inside narrator captions",
    "narrator describing what is already drawn in the panel",
    "copy-pasting Cast Bible sample_lines verbatim",
    "cryptic 3-word telegram jargon that hides what is happening",
    "robotic spine-dump exposition reciting plot bullets, tax ledgers, or own flaw out loud",
    "status-log speech ('Target located. Securing for retrieval.')",
    "stacking >2 balloons in one standard panel or echoing captions in balloons",
)

_TABLE_READ_FEW_SHOT_EXAMPLES: str = (
    "TABLE-READ DIALOGUE EXAMPLES — BAD (SPINE-DUMP / ROBOTIC) vs. GOOD (SUBTEXT / SPOKEN VOICE):\n"
    "1. Stakes without textbook lecturing:\n"
    '   BAD:  "If it holds, the bridge will rot, and river trade will fail."\n'
    '   GOOD: "Three barge crews already turned back. One more night and the piers go under."\n'
    "2. Antagonist motive without robotic non-contraction thesis statements:\n"
    '   BAD:  "Without control, tax ledgers fail. Authority must be upheld."\n'
    '   GOOD: "No tolls, no garrison pay. You think the river guards itself for free?"\n'
    "3. Protagonist flaw shown through defensiveness/subtext — NEVER recited verbatim:\n"
    '   BAD:  "I left that override pin for Hale."\n'
    '   GOOD: "He was the only one with clearance -- quit looking at me like that."\n'
    "4. Action speech instead of robot status-logs:\n"
    '   BAD:  "Escapement key located. Left coat pocket. Securing key for retrieval."\n'
    '   GOOD: "Left coat pocket. Got it -- move!"\n'
    "5. Zero caption/balloon duplication (never say the same fact twice on a page):\n"
    '   BAD:  CAPTION: "Above the clouds, the twin spire awakens and begins its count." + BALLOON: "Twin spire mechanism now counting."\n'
    '   GOOD: Cut the duplicate caption completely OR keep only a 3-word anchor ("Above the clouds.") while the balloon carries the human reaction.\n'
    "6. Distinct speaker cadences (avoid voice_homogeneity — NEVER let every character speak in identical 9-word sentences):\n"
    "   Give one speaker crisp 3-7 word jabs/interruptions with contractions (don't, won't, can't) and another measured 9-13 word probing questions or dry barbs.\n"
)


class WritersRoomSpine(StorySpine):
    """Pass 1 output: grounded narrative spine free of stock AI melodrama."""

    banned_cliches: list[str] = Field(default_factory=lambda: list(STOCK_AI_BANLIST))


# Backwards-compatible alias for Pass 2 per-slot beat specification
VisualBeatSpec = SlotBeatSpec


def _ordered_interior_pages(project: ProjectState) -> list[Any]:
    out: list[Any] = []
    for page in project.pages:
        tpl_id = resolve_template_id(page.template_id)
        if not KOMA_TEMPLATES.get(tpl_id, {}).get("is_cover", False):
            out.append(page)
    return out


def _ordered_slot_ids(page: Any) -> list[str]:
    tpl_id = resolve_template_id(page.template_id)
    meta_ids = [
        sid for sid in KOMA_TEMPLATES.get(tpl_id, {}).get("slot_ids", []) if sid in page.slots
    ]
    return meta_ids or sorted(page.slots.keys())


def _clean_visual_action_for_reader(chunks: list[str], *, max_chars: int = 240) -> str:
    """Strip rendering/style boilerplate so LLMs read *what physically happens* in the panel."""
    raw = "; ".join(c.strip() for c in (chunks or []) if c and c.strip())
    if not raw:
        return "(visual panel)"
    # Remove noisy rendering tags while preserving characters, expressions, props, and locations
    cleaned = re.sub(
        r"\b(?:1boy|1girl|2people|2boys|solo|upper body|no humans|masterpiece|best quality|"
        r"theatrical 90s ova cel-shaded|museum-grade|baroque oil and gouache painting|"
        r"classic franco-belgian ligne claire comic illustration|crisp delicate ink outlines|"
        r"completely text-free)\b,?\s*",
        "",
        raw,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,;")
    return (cleaned or raw)[:max_chars]


def _resolve_visible_speakers_for_slot(project: ProjectState, slot: Any) -> list[str]:
    """Identify which CastMember names are visibly drawn in `slot`."""
    names: list[str] = []
    seen: set[str] = set()
    for cid in getattr(slot, "character_profile_ids", None) or []:
        member = project.cast.get(cid)
        if member and member.name not in seen:
            names.append(member.name)
            seen.add(member.name)
    chunks_low = " ".join(c for c in (slot.chunks or []) if c).lower()
    for cid, member in project.cast.items():
        if member.name in seen:
            continue
        m_low = (member.name or "").strip().lower()
        first = m_low.split(" ", 1)[0] if m_low else ""
        if (
            (m_low and re.search(rf"\b{re.escape(m_low)}\b", chunks_low))
            or (first and len(first) >= 3 and re.search(rf"\b{re.escape(first)}\b", chunks_low))
            or (cid and len(cid) >= 3 and re.search(rf"\b{re.escape(cid.lower())}\b", chunks_low))
        ):
            names.append(member.name)
            seen.add(member.name)
    return names


def format_cast_voice_fingerprints(
    project: ProjectState,
    *,
    include_sample_lines: bool = True,
) -> str:
    """Render all Cast Voice Fingerprints cleanly for Writers' Room LLM passes."""
    if not project.cast:
        return "Cast Voice Fingerprints: (none defined yet)"
    lines = [
        "Cast Voice Fingerprints (every speaker MUST sound unmistakably distinct; "
        "write fresh scene-specific lines — NEVER recycle stock catchphrases):"
    ]
    for cid, m in project.cast.items():
        bits: list[str] = [f"- {m.name} (id={cid})"]
        if m.archetype:
            bits.append(f"role={m.archetype}")
        if m.personality:
            bits.append(f"personality={m.personality}")
        if m.cadence:
            bits.append(f"cadence={m.cadence}")
        elif m.speech_style:
            bits.append(f"speech_style={m.speech_style}")
        if m.subtext_avoidance:
            bits.append(f"talks_around={m.subtext_avoidance}")
        if m.verbal_habits:
            bits.append("verbal_habits=" + ", ".join(m.verbal_habits[:5]))
        if m.never_says:
            bits.append("NEVER_SAYS=" + ", ".join(m.never_says[:5]))
        if include_sample_lines and m.sample_lines:
            bits.append(
                "tone_examples_DO_NOT_COPY="
                + " | ".join(repr(s) for s in m.sample_lines[:3])
            )
        lines.append("; ".join(bits))
    return "\n".join(lines)


def format_story_spine_block(spine: StorySpine | None) -> str:
    """Format a locked StorySpine into a concise, high-signal prompt block."""
    if spine is None:
        return ""
    lines = ["Locked Story Spine (every page MUST keep these stakes & motives crystal clear):"]
    if spine.premise:
        lines.append(f"- Premise: {spine.premise}")
    if spine.concrete_stakes:
        lines.append(f"- Concrete Stakes (what goes wrong if hero fails): {spine.concrete_stakes}")
    if spine.human_conflict:
        lines.append(f"- Human Conflict: {spine.human_conflict}")
    if spine.protagonist_goal:
        lines.append(f"- Protagonist Goal: {spine.protagonist_goal}")
    if spine.protagonist_flaw:
        lines.append(f"- Protagonist Flaw: {spine.protagonist_flaw}")
    if spine.antagonist_plan or spine.antagonist_logic:
        ant = spine.antagonist_plan or spine.antagonist_logic
        if spine.antagonist_plan and spine.antagonist_logic and spine.antagonist_plan != spine.antagonist_logic:
            ant = f"{spine.antagonist_plan} (Why: {spine.antagonist_logic})"
        lines.append(f"- Antagonist Plan & Motive: {ant}")
    if spine.irreversible_turn:
        lines.append(f"- Irreversible Turn: {spine.irreversible_turn}")
    if spine.climax_mechanism:
        lines.append(f"- Climax Mechanism (how hero solves it): {spine.climax_mechanism}")
    if spine.ending_resonance:
        lines.append(f"- Ending Resonance / Hook: {spine.ending_resonance}")
    if spine.setup_payoff_chain:
        pairs = [
            f"{sp.element} (setup p{sp.setup_page} -> payoff p{sp.payoff_page}: {sp.how})"
            for sp in spine.setup_payoff_chain[:6]
            if sp.element
        ]
        if pairs:
            lines.append("- Setup -> Payoff Chain: " + "; ".join(pairs))
    return "\n".join(lines) + "\n\n"


def build_cold_reader_script(project: ProjectState) -> str:
    """Build a blind table-read transcript containing ONLY what a first-time reader sees/hears.

    Deliberately EXCLUDES `project.synopsis` and `project.story_spine` so a Cold-Reader
    audit can honestly test whether the comic makes sense on its own.
    """
    lines: list[str] = [f"TITLE: {project.title}"]
    if project.subtitle:
        lines.append(f"SUBTITLE: {project.subtitle}")
    lines.append("")

    for page in _ordered_interior_pages(project):
        hdr = f" — {page.scene_header}" if page.scene_header else ""
        lines.append(f"=== PAGE {page.page_number}{hdr} ===")
        for sid in _ordered_slot_ids(page):
            slot = page.slots[sid]
            vis = _clean_visual_action_for_reader(slot.chunks, max_chars=180)
            vis_cast = _resolve_visible_speakers_for_slot(project, slot)
            cast_tag = f" [Visible: {', '.join(vis_cast)}]" if vis_cast else ""
            lines.append(f"  [{sid}] ART{cast_tag}: {vis}")
            for cap in slot.captions:
                lines.append(f"    CAPTION: {cap.text}")
            for bal in slot.balloons:
                st = f" ({bal.style})" if bal.style and bal.style != "speech" else ""
                lines.append(f"    {bal.speaker}{st}: \"{bal.text}\"")
            if slot.sfx:
                lines.append("    SFX: " + ", ".join(s.text for s in slot.sfx))
            if not slot.balloons and not slot.captions and not slot.sfx:
                lines.append("    (silent visual beat)")
        lines.append("")
    return "\n".join(lines).strip()


def build_writers_room_prompts(
    project: ProjectState,
    *,
    spine: StorySpine | None = None,
    slop_audit: dict[str, Any] | None = None,
    page_beats: list[PageCausalBeat] | None = None,
    coherence_audit: dict[str, Any] | None = None,
    cold_reader: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Build decoupled prompts for all 4 Writers' Room passes + Cold-Reader audit."""
    cast_block = format_cast_voice_fingerprints(project, include_sample_lines=True)
    # Omit sample_lines from dialogue-writing passes (Pass 3 & Pass 4) to prevent
    # small-model anchor-bias / verbatim catchphrase parroting!
    cast_block_no_samples = format_cast_voice_fingerprints(project, include_sample_lines=False)
    ban_str = "; ".join(STOCK_AI_BANLIST)
    active_spine = spine or project.story_spine
    spine_block = format_story_spine_block(active_spine)

    pass1_spine = (
        "PASS 1 — STORY SPINE (No art prompts, no balloons yet).\n"
        f"Title: {project.title}\n"
        f"Current Synopsis: {project.synopsis or '(draft)'}\n"
        f"{cast_block}\n\n"
        "Return ONLY strict JSON with keys:\n"
        "{\n"
        '  "premise": "1-sentence plain-English hook",\n'
        '  "concrete_stakes": "What specific bad thing happens to real people or the world if the hero fails?",\n'
        '  "human_conflict": "The personal tension or history between protagonist and antagonist",\n'
        '  "protagonist_goal": "What the hero is physically trying to do right now",\n'
        '  "protagonist_flaw": "The personal blind spot or guilt complicating their choice",\n'
        '  "antagonist_logic": "Why the antagonist believes their move is worth the cost",\n'
        '  "antagonist_plan": "Plain-English description of what the villain is physically stealing/doing and why",\n'
        '  "irreversible_turn": "The mid-issue escalation that locks both sides in",\n'
        '  "climax_mechanism": "The exact physical action/clever trick that resolves the threat",\n'
        '  "ending_resonance": "Quiet aftermath and clear sequel hook earned by the panels",\n'
        '  "setup_payoff_chain": [{"element": "prop/fact", "setup_page": 2, "payoff_page": 5, "how": "how setup pays off"}]\n'
        "}\n"
        "Rules: Use concrete, plain-English stakes and motives that a first-time reader can grasp in 5 seconds. "
        "NO vague code-phrases (e.g. 'clean ledger' without explaining what debt/crime is being erased), "
        "NO cartoon villain monologues, NO generic secret-syndicate slogans."
    )

    pass2_beats = (
        "PASS 2 — CAUSAL PAGE-BY-PAGE VISUAL BEAT SHEET.\n"
        f"{spine_block}"
        f"{cast_block}\n\n"
        "Plan every interior page and panel so the story flows with rock-solid cause-and-effect "
        "and ZERO unexplained location teleports.\n"
        "Hard rules:\n"
        "- For each interior page, define: `page_number`, `scene_location`, `entering_from` "
        "(exact physical/causal bridge from the previous page), `page_goal` (the ONE clear thing the reader learns), "
        "`conflict_turn`, `exiting_to`, and `slot_beats`.\n"
        "- Mark 25-35% of interior panels (pure impacts, macro object inserts, silent reaction shots) as `silent: true`.\n"
        "- NEVER silence a panel that needs to bridge a location change or explain a crucial plot turn.\n"
        "- For every speaking panel, set `must_convey` (the concrete story fact or emotional reaction that line must communicate).\n"
        "- Reserve captions strictly for crisp time/place bridges (3-7 words) or ironic counterpoint (max 2-3 across the entire issue).\n"
        "- Flag 1-2 dramatic panels per page with `cross_gutter_lettering: true` and 1 hero action panel per 2 pages "
        "with `breakout_edges: ['top']` or `['right']`.\n"
        "Return ONLY strict JSON: {\"pages\": [{\"page_number\": int, \"scene_location\": str, \"entering_from\": str, "
        "\"page_goal\": str, \"conflict_turn\": str, \"exiting_to\": str, "
        "\"slot_beats\": {\"s1\": {\"silent\": bool, \"dramatic_function\": str, \"must_convey\": str, "
        "\"emotional_subtext\": str, \"cross_gutter_lettering\": bool, \"breakout_edges\": []}}}]}"
    )

    beats_block = ""
    active_beats = page_beats if page_beats is not None else (project.page_beats or [])
    if active_beats:
        beat_lines = ["Locked Causal Beat Sheet:"]
        for pb in active_beats:
            beat_lines.append(
                f"- Page {pb.page_number} ({pb.scene_location or 'scene'}): "
                f"from={pb.entering_from or 'opening'} | goal={pb.page_goal} | "
                f"turn={pb.conflict_turn} | next={pb.exiting_to}"
            )
        beats_block = "\n".join(beat_lines) + "\n\n"

    pass3_dialogue = (
        "PASS 3 — GROUNDED SUBTEXT DIALOGUE PASS (Do NOT touch image prompts or artwork).\n"
        f"{spine_block}"
        f"{beats_block}"
        f"{cast_block_no_samples}\n\n"
        f"{_TABLE_READ_FEW_SHOT_EXAMPLES}\n"
        "Hard Craft Rules (Clarity + Read-Aloud Naturalness — works for BOTH comic readers and Audio Drama listeners):\n"
        "1. CLEAR, NATURAL SPOKEN ENGLISH (NO SPINE-DUMPS): Write dialogue people would actually say out loud under pressure — "
        "use contractions (don't, won't, can't, that's), interruptions, deflection, and distinct voice lengths across speakers "
        "(target 5-12 words/balloon, hard max 14 words, AT MOST 2 BALLOONS PER STANDARD PANEL or 3 on a wide splash/dialogue panel). "
        "NEVER recite Story Spine bullets, trade economics, or a character's own flaw verbatim like a book report! "
        "Convey stakes, villain motive, and climax mechanics through concrete personal friction and lived details.\n"
        "2. CONVERSATIONAL CAUSE-AND-EFFECT & VOICE CONTRAST: Every line after the first must directly answer, challenge, "
        "interrupt, or react to the previous speaker or the visual action in the panel — NO disconnected one-liners, "
        "NO repeating the same catchphrase across pages, and NEVER converge all speakers to the same average sentence length.\n"
        "3. VISIBLE SPEAKERS ONLY: Only assign a speech/shout balloon to a character who is actually drawn in that panel "
        "(listed in `visible_characters`).\n"
        "4. EXPLICIT LOCATION BRIDGES (ZERO DUPLICATION): Whenever a page moves to a new location from the previous page, "
        "include either a crisp 3-7 word place/time caption OR an orienting opening line — NEVER duplicate the same words in both a caption and a balloon on the same page.\n"
        "5. RESPECT SILENT PANELS & ZERO VISUAL-NARRATION CAPTIONS: Any slot marked `LOCKED_SILENT_PANEL: true` MUST "
        "return `balloons: []` and `captions: []`. NEVER write a caption that describes drawn action (e.g. 'He staggers') "
        "or duplicates an SFX (e.g. 'CRACK!'). Keep 28-38% of interior panels wordless!\n"
        "6. CLEAR PRONOUNS & OBJECT NAMES: Never use vague pronouns ('her', 'him', 'it') without an explicit antecedent "
        "in the scene, and keep key prop names consistent across pages.\n"
        f"7. STRICT BANLIST: {ban_str}.\n"
        "8. Return ONLY valid JSON: {\"pages\": [{\"page_number\": int, \"dynamic_gutter_crossing\": true, "
        "\"slots\": {\"s1\": {\"balloons\": [{\"speaker\": str, \"text\": str, \"style\": \"speech|whisper|shout|thought\", "
        "\"cross_gutter\": bool}], \"captions\": [{\"text\": str, \"cross_gutter\": bool}], \"breakout_edges\": []}}}]}"
    )

    slop_issues = (slop_audit or {}).get("issues") or []
    coh_issues = (coherence_audit or {}).get("issues") or []
    cr_confusions = (cold_reader or {}).get("confusions") or []
    cr_nat_issues = (cold_reader or {}).get("naturalness_issues") or []
    cr_defects = (cold_reader or {}).get("panel_defects") or []
    cr_summary = (cold_reader or {}).get("cold_reader_summary") or ""
    cr_clarity = (cold_reader or {}).get("clarity_score")
    cr_naturalness = (cold_reader or {}).get("naturalness_score")

    defect_bundle = {
        "slop_issues": slop_issues,
        "coherence_issues": coh_issues,
        "cold_reader_summary": cr_summary,
        "cold_reader_clarity_score": cr_clarity,
        "cold_reader_naturalness_score": cr_naturalness,
        "cold_reader_confusions": cr_confusions,
        "cold_reader_naturalness_issues": cr_nat_issues,
        "cold_reader_panel_defects": cr_defects,
    }
    issues_json = json.dumps(defect_bundle, indent=2)

    pass4_editor = (
        "PASS 4 — COLD-READER STORY EDITOR & TABLE-READ DIALOGUE POLISHER.\n"
        f"{spine_block}"
        f"{cast_block_no_samples}\n\n"
        f"{_TABLE_READ_FEW_SHOT_EXAMPLES}\n"
        f"The deterministic gates + Cold-Reader Blind Table Read flagged these EXACT defects:\n{issues_json}\n\n"
        "Fix EVERY flagged defect surgically:\n"
        "- Eliminate every spine-dump thesis statement, robot status-log line, self-narrated protagonist flaw, cliché, antithesis crutch, ellipsis-split double balloon, narrator dialogue leak, and never_says violation.\n"
        "- Fix `overcrowded_panel_balloons` (max 2 balloons per standard panel, max 3 on wide dialogue/splash) by cutting filler or shifting turns cleanly.\n"
        "- Fix `caption_balloon_duplication` by deleting redundant captions that echo spoken balloons on the same slot/page.\n"
        "- Fix `voice_homogeneity` by giving speakers sharply different sentence lengths, contractions, questions vs. clipped commands, and emotional registers.\n"
        "- Replace every parroted sample_line and every repeated catchphrase with fresh scene-specific spoken dialogue.\n"
        "- Fix every Cold-Reader confusion and naturalness issue so BOTH `clarity_score` AND `naturalness_score` exceed 80/100.\n"
        "- Restore 28-38% silent interior panels by emptying pure impact/reaction slots (`balloons: [], captions: []`) and deleting visual-narration captions.\n"
        "- Return ONLY valid JSON in the exact same `{pages: [...]}` structure."
    )

    cold_reader_prompt = (
        "COLD-READER BLIND TABLE READ (Dual Clarity + Read-Aloud Naturalness Critic).\n"
        "You are reading this comic script ALOUD for the VERY FIRST TIME. You have NO synopsis and NO outline.\n"
        "Judge ONLY what is actually written in the panels, captions, balloons, SFX, and brief visual actions.\n"
        "Be brutally honest like a senior graphic-novel editor and voice director.\n\n"
        "Score TWO orthogonal 0-100 dimensions (BOTH must be >= 78 to pass):\n"
        "A. `clarity_score` (0-100): Causal plot comprehension page-to-page — do stakes, physical moves, character motives, and climax payoff make clear sense without a synopsis?\n"
        "B. `naturalness_score` (0-100, the Read-Aloud Table-Read test): Do lines sound like real, distinct human characters talking under pressure?\n"
        "   HEAVILY PENALIZE `naturalness_score` (< 70) if you spot ANY of:\n"
        "   - On-the-nose spine-dump exposition (characters lecturing about plot stakes, bridge rot/river trade economics, or tax ledgers like a book report)\n"
        "   - Characters stating their own protagonist flaw or secret guilt verbatim out loud\n"
        "   - Robotic non-contraction thesis statements or status-log speech ('Key located. Securing for retrieval.')\n"
        "   - Stiff repeated cadence where every speaker talks in identical 8-10 word declarative sentences\n"
        "   - Caption and balloon repeating the same information on the same panel/page\n"
        "   REWARD `naturalness_score` (>= 82) for spoken contractions, interruptions, deflection, distinct character voice lengths/registers, and emotional subtext.\n\n"
        "Also score the 5 sub-axes from 0 to 20 each:\n"
        "1. `clarity_and_stakes` (0-20)\n"
        "2. `causal_continuity` (0-20)\n"
        "3. `character_motivation` (0-20)\n"
        "4. `dialogue_naturalness` (0-20)\n"
        "5. `setup_and_payoff` (0-20)\n\n"
        "Return ONLY strict JSON (keep each string concise, 1-2 sentences max, at most 5 panel_defects, no markdown preamble):\n"
        "{\n"
        '  "cold_reader_summary": "2-3 sentences of what you actually understood happened (explicitly note gaps if confused)",\n'
        '  "clarity_score": int,\n'
        '  "naturalness_score": int,\n'
        '  "scores": {"clarity_and_stakes": int, "causal_continuity": int, "character_motivation": int, "dialogue_naturalness": int, "setup_and_payoff": int},\n'
        '  "confusions": ["exact plot/continuity gap that confused a first-time reader"],\n'
        '  "naturalness_issues": ["exact robotic, spine-dump, or homogeneous line that failed the read-aloud test"],\n'
        '  "panel_defects": [{"page_number": int, "slot_id": "s1", "category": "stakes|continuity|motive|dialogue|naturalness|payoff", "issue": str, "concrete_fix": str}],\n'
        '  "verdict": "1-sentence editorial verdict"\n'
        "}"
    )

    return {
        "pass1_spine": pass1_spine,
        "pass2_visual_beats": pass2_beats,
        "pass3_dialogue": pass3_dialogue,
        "pass4_line_editor": pass4_editor,
        "cold_reader_audit": cold_reader_prompt,
    }


def _build_single_page_dialogue_prompt(
    project: ProjectState,
    page: Any,
    *,
    spine: StorySpine | None,
    page_beat: PageCausalBeat | None,
    prev_page_recap: str,
    total_interior_pages: int,
    interior_index: int,
) -> tuple[str, str]:
    """Build a focused 1-page Pass 3 prompt so small LLMs stay razor-sharp on local scene continuity."""
    base_sys = build_writers_room_prompts(project, spine=spine)["pass3_dialogue"]
    system_prompt = (
        base_sys
        + "\n\nFOCUSED SINGLE-PAGE MODE: Write ONLY the single interior page requested below. "
        "Return ONLY valid JSON: {\"page_number\": int, \"dynamic_gutter_crossing\": true, \"slots\": {...}} "
        "(or {\"pages\": [{...}]} with that page)."
    )

    slots_snapshot: dict[str, Any] = {}
    ordered_sids = _ordered_slot_ids(page)
    locked_silent_sids: set[str] = set()
    for sid in ordered_sids:
        sl = page.slots[sid]
        slot_beat = page_beat.slot_beats.get(sid) if page_beat else None
        vis_chars = _resolve_visible_speakers_for_slot(project, sl)
        if slot_beat and slot_beat.silent:
            locked_silent_sids.add(sid)
        elif not vis_chars and sl.sfx and sl.shot_scale == "extreme_close_up":
            locked_silent_sids.add(sid)
        elif not sl.balloons and not sl.captions and sl.sfx and len(ordered_sids) >= 4:
            locked_silent_sids.add(sid)
    # Cap locked silent slots per page to at most ~40% so speaking beats always have room
    max_silent_on_page = max(1, int(len(ordered_sids) * 0.4)) if len(ordered_sids) >= 3 else 0
    if len(locked_silent_sids) > max_silent_on_page:
        locked_silent_sids = set(list(locked_silent_sids)[:max_silent_on_page])

    for sid in ordered_sids:
        sl = page.slots[sid]
        slot_beat = page_beat.slot_beats.get(sid) if page_beat else None
        slots_snapshot[sid] = {
            "shot_scale": sl.shot_scale,
            "panel_type": sl.panel_type,
            "visible_characters": _resolve_visible_speakers_for_slot(project, sl),
            "visual_action": _clean_visual_action_for_reader(sl.chunks, max_chars=240),
            "existing_sfx": [s.text for s in sl.sfx],
            "LOCKED_SILENT_PANEL": sid in locked_silent_sids,
            "beat_plan": slot_beat.model_dump(mode="json") if slot_beat else None,
        }

    opening_stakes_hint = (
        "CRITICAL: Because this is one of the opening pages, dramatize the Locked Story Spine's "
        "`concrete_stakes` and `antagonist_plan` clearly in spoken dialogue so a first-time reader "
        "immediately understands what breaks if the hero fails and what the villain wants."
        if interior_index <= 1
        else "CRITICAL: Pay off the Locked Story Spine cleanly, keep prop names and pronouns unambiguous, "
        "and bridge any location shift from the previous page in a 3-7 word caption or opening line."
    )
    page_payload = {
        "page_number": page.page_number,
        "interior_position": f"{interior_index + 1} of {total_interior_pages}",
        "scene_header": page.scene_header,
        "template_id": page.template_id,
        "previous_page_recap": prev_page_recap or "(Opening interior page of the issue — establish stakes fast!)",
        "page_causal_beat": (
            {
                "scene_location": page_beat.scene_location,
                "entering_from": page_beat.entering_from,
                "page_goal": page_beat.page_goal,
                "conflict_turn": page_beat.conflict_turn,
                "exiting_to": page_beat.exiting_to,
            }
            if page_beat
            else None
        ),
        "slots": slots_snapshot,
    }
    user_prompt = (
        f"Artwork is ALREADY DRAWN. {opening_stakes_hint}\n"
        "Slots with `LOCKED_SILENT_PANEL: true` MUST have `balloons: []` and `captions: []` (let the art and SFX breathe!).\n"
        "Write crisp, vivid, emotionally reactive dialogue for THIS page only:\n"
        + json.dumps(page_payload, indent=2)
    )
    return system_prompt, user_prompt


def deterministic_line_editor(project: ProjectState) -> dict[str, Any]:
    """Deterministically eliminate structural AI-slop defects without changing any artwork.

    - Merges ellipsis-split double balloons (`foo...` + `...bar`) into one tight balloon.
    - Converts `"SPEAKER: ..."` narrator caption leaks into proper speech balloons (or trims).
    - Removes duplicate consecutive whitespace and cleans typographic quotes to ASCII.
    """
    merged_splits = 0
    converted_leaks = 0
    speaker_prefix_re = re.compile(
        r"^\s*([A-Z][A-Z0-9\-]{1,18}(?:\s+[A-Z][A-Z0-9\-]{1,18})?)\s*:\s+(.+)$"
    )
    legit_prefixes = {
        "log", "note", "file", "case", "date", "time", "loc", "day", "act", "scene", "chapter", "entry",
    }

    for page in project.pages:
        for slot in page.slots.values():
            # 1. Merge ellipsis-split consecutive balloons by same speaker & move Narrator balloons to captions
            new_balloons: list[Balloon] = []
            for bal in slot.balloons:
                txt = str(bal.text or "").strip()
                if str(bal.speaker or "").strip().lower() in {"narration", "narrator", "caption"}:
                    if txt:
                        slot.captions.append(Caption(text=txt, cross_gutter=bool(bal.cross_gutter)))
                    continue
                if (
                    new_balloons
                    and new_balloons[-1].speaker.strip().lower() == bal.speaker.strip().lower()
                    and (
                        new_balloons[-1].text.strip().endswith("...")
                        or new_balloons[-1].text.strip().endswith("\u2026")
                    )
                    and (txt.startswith("...") or txt.startswith("\u2026"))
                ):
                    head = re.sub(r"(?:\.\.\.|\u2026)+\s*$", "", new_balloons[-1].text.strip())
                    tail = re.sub(r"^\s*(?:\.\.\.|\u2026)+", "", txt).strip()
                    if tail:
                        combined = f"{head}, {tail}" if head and head[-1].isalnum() else f"{head} {tail}"
                        new_balloons[-1].text = re.sub(r"\s{2,}", " ", combined).strip()
                        merged_splits += 1
                        continue
                new_balloons.append(bal)
            slot.balloons = new_balloons

            # 2. Convert narrator caption dialogue leaks ("SPEAKER: line") into speech balloons
            #    and drop redundant captions that literally duplicate an SFX in the same slot (e.g. CAP: CRACK!).
            slot_sfx_norm = {
                re.sub(r"[^a-z0-9]+", "", str(x.text or "").lower())
                for x in (slot.sfx or [])
                if str(x.text or "").strip()
            }
            kept_captions: list[Caption] = []
            for cap in slot.captions:
                cap_clean_sfx = re.sub(r"[^a-z0-9]+", "", str(cap.text or "").lower())
                if cap_clean_sfx and cap_clean_sfx in slot_sfx_norm:
                    continue
                m = speaker_prefix_re.match(str(cap.text or "").strip())
                if m and m.group(1).strip().lower() not in legit_prefixes:
                    raw_spk = m.group(1).strip()
                    raw_line = m.group(2).strip()
                    resolved_spk = raw_spk.title()
                    for cid, cm in project.cast.items():
                        if raw_spk.lower() in {cid.lower(), (cm.name or "").strip().lower()}:
                            resolved_spk = cm.name
                            break
                    if raw_line.isupper() and len(raw_line) >= 6:
                        raw_line = raw_line[0].upper() + raw_line[1:].lower()
                    slot.balloons.append(
                        Balloon(
                            speaker=resolved_spk,
                            text=raw_line,
                            style="speech",
                            cross_gutter=bool(cap.cross_gutter),
                        )
                    )
                    converted_leaks += 1
                else:
                    kept_captions.append(cap)
            slot.captions = kept_captions

    lint_report = lint_project_script(project, auto_clean=True)
    slop_after = audit_dialogue_slop(project)
    return {
        "merged_ellipsis_splits": merged_splits,
        "converted_narrator_leaks": converted_leaks,
        "lint_auto_cleaned": lint_report.auto_cleaned_count,
        "slop_audit": slop_after,
    }


def _parse_page_number(raw: Any, *, default: int = 0) -> int:
    """Safely parse integer page numbers even when small LLMs emit 'Page 2' or '2'."""
    if isinstance(raw, bool) or raw is None:
        return default
    if isinstance(raw, int):
        return raw
    if isinstance(raw, float):
        return int(raw)
    s = str(raw).strip()
    if not s:
        return default
    try:
        return int(s)
    except ValueError:
        m = re.search(r"(\d+)", s)
        return int(m.group(1)) if m else default


def _parse_breakout_strength(raw: Any, *, default: float = 0.72) -> float:
    if isinstance(raw, bool) or raw is None or raw == "":
        return default
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return default
    return max(0.0, min(1.0, val))


def apply_dialogue_rewrite_payload(
    project: ProjectState,
    payload: dict[str, Any],
    *,
    enable_dynamic_layout: bool = True,
) -> dict[str, Any]:
    """Apply a Writers' Room JSON dialogue/layout payload onto `project` without touching art renders."""
    pages_in = payload.get("pages")
    if not isinstance(pages_in, list):
        if _parse_page_number(payload.get("page_number")) > 0 and isinstance(payload.get("slots"), dict):
            pages_in = [payload]
        else:
            raise ValueError("Writers' Room payload must contain a 'pages' list")

    pages_by_num = {p.page_number: p for p in project.pages}
    updated_slots = 0
    for pg_spec in pages_in:
        if not isinstance(pg_spec, dict):
            continue
        pnum = _parse_page_number(pg_spec.get("page_number"))
        page = pages_by_num.get(pnum)
        if page is None:
            continue
        tpl_id = resolve_template_id(page.template_id)
        is_cover = bool(KOMA_TEMPLATES.get(tpl_id, {}).get("is_cover", False))
        if enable_dynamic_layout and not is_cover:
            if "dynamic_gutter_crossing" in pg_spec:
                page.dynamic_gutter_crossing = bool(pg_spec["dynamic_gutter_crossing"])
            else:
                page.dynamic_gutter_crossing = True

        slots_in = pg_spec.get("slots")
        if not isinstance(slots_in, dict):
            continue
        slot_lookup = {k.lower(): k for k in page.slots.keys()}
        for raw_sid, sl_spec in slots_in.items():
            sid = slot_lookup.get(str(raw_sid or "").strip().lower())
            if sid is None or not isinstance(sl_spec, dict):
                continue
            slot = page.slots[sid]
            if "balloons" in sl_spec and isinstance(sl_spec["balloons"], list):
                new_bs: list[Balloon] = []
                for rb in sl_spec["balloons"]:
                    if not isinstance(rb, dict) or not str(rb.get("text") or "").strip():
                        continue
                    raw_spk = str(rb.get("speaker") or "Character").strip()
                    resolved_spk = raw_spk
                    for cid, cm in project.cast.items():
                        if raw_spk.lower() in {cid.lower(), (cm.name or "").strip().lower()}:
                            resolved_spk = cm.name
                            break
                    new_bs.append(
                        Balloon(
                            speaker=resolved_spk,
                            text=str(rb["text"]).strip(),
                            style=str(rb.get("style") or "speech").strip().lower(),
                            position=str(rb.get("position") or "auto"),
                            cross_gutter=bool(rb.get("cross_gutter", False)),
                        )
                    )
                slot.balloons = new_bs
            if "captions" in sl_spec and isinstance(sl_spec["captions"], list):
                new_cs: list[Caption] = []
                for rc in sl_spec["captions"]:
                    if isinstance(rc, str):
                        clean_cap = rc.strip()
                        if clean_cap:
                            new_cs.append(Caption(text=clean_cap))
                        continue
                    if not isinstance(rc, dict) or not str(rc.get("text") or "").strip():
                        continue
                    new_cs.append(
                        Caption(
                            text=str(rc["text"]).strip(),
                            position=str(rc.get("position") or "auto"),
                            cross_gutter=bool(rc.get("cross_gutter", False)),
                        )
                    )
                slot.captions = new_cs
            if enable_dynamic_layout and not is_cover and "breakout_edges" in sl_spec:
                raw_edges = sl_spec.get("breakout_edges") or []
                clean_edges = [
                    str(e).strip().lower()
                    for e in raw_edges
                    if str(e).strip().lower() in {"top", "bottom", "left", "right"}
                ]
                slot.breakout_edges = clean_edges
                if clean_edges:
                    slot.breakout_strength = _parse_breakout_strength(sl_spec.get("breakout_strength"))
                else:
                    slot.breakout_strength = 0.0
            updated_slots += 1

    det_res = deterministic_line_editor(project)
    return {
        "updated_slots": updated_slots,
        **det_res,
    }


def _serialize_project_for_writers_room(project: ProjectState) -> str:
    """Compact JSON snapshot of interior pages, visual actions, visible cast, and current dialogue."""
    pages_out: list[dict[str, Any]] = []
    for page in _ordered_interior_pages(project):
        slots_out: dict[str, Any] = {}
        for sid in _ordered_slot_ids(page):
            sl = page.slots[sid]
            slots_out[sid] = {
                "shot_scale": sl.shot_scale,
                "panel_type": sl.panel_type,
                "visible_characters": _resolve_visible_speakers_for_slot(project, sl),
                "visual_summary": _clean_visual_action_for_reader(sl.chunks, max_chars=240),
                "balloons": [
                    {"speaker": b.speaker, "style": b.style, "text": b.text}
                    for b in sl.balloons
                ],
                "captions": [{"text": c.text} for c in sl.captions],
                "sfx": [s.text for s in sl.sfx],
            }
        pages_out.append(
            {
                "page_number": page.page_number,
                "template_id": page.template_id,
                "scene_header": page.scene_header,
                "slots": slots_out,
            }
        )
    return json.dumps({"title": project.title, "synopsis": project.synopsis, "pages": pages_out}, indent=2)


def summarize_writers_room_pages(project: ProjectState) -> list[dict[str, Any]]:
    """Compact page/slot dialogue + breakout summary for dry-run previews (no render paths)."""
    out: list[dict[str, Any]] = []
    for page in _ordered_interior_pages(project):
        slots_out: dict[str, Any] = {}
        for sid in _ordered_slot_ids(page):
            sl = page.slots[sid]
            slots_out[sid] = {
                "balloons": [
                    {
                        "speaker": b.speaker,
                        "style": b.style,
                        "text": b.text,
                        "cross_gutter": bool(b.cross_gutter),
                    }
                    for b in sl.balloons
                ],
                "captions": [
                    {"text": c.text, "cross_gutter": bool(c.cross_gutter)}
                    for c in sl.captions
                ],
                "breakout_edges": list(sl.breakout_edges),
                "breakout_strength": float(sl.breakout_strength),
            }
        out.append(
            {
                "page_number": page.page_number,
                "template_id": page.template_id,
                "dynamic_gutter_crossing": bool(page.dynamic_gutter_crossing),
                "slots": slots_out,
            }
        )
    return out


def _safe_extract_json(raw_text: Any) -> dict[str, Any] | None:
    try:
        parsed = extract_json_object(str(raw_text or ""))
        return parsed if isinstance(parsed, dict) else None
    except ValueError:
        return None


def _coerce_page_payload(
    parsed: Any,
    *,
    default_page_number: int,
    force_page_number: bool = False,
) -> dict[str, Any] | None:
    """Normalize small-LLM single-page JSON variants into `{pages: [...]}` or `{page_number, slots}`."""
    if not isinstance(parsed, dict):
        return None
    if isinstance(parsed.get("pages"), list):
        pages_list = [p for p in parsed["pages"] if isinstance(p, dict)]
        if not pages_list:
            return None
        if force_page_number and len(pages_list) == 1:
            single = dict(pages_list[0])
            single["page_number"] = default_page_number
            return {"pages": [single]}
        return {"pages": pages_list}
    if isinstance(parsed.get("page"), dict) and isinstance(parsed["page"].get("slots"), dict):
        out = dict(parsed["page"])
        if force_page_number or _parse_page_number(out.get("page_number")) <= 0:
            out["page_number"] = default_page_number
        return out
    if isinstance(parsed.get("slots"), dict):
        out = dict(parsed)
        if force_page_number or _parse_page_number(out.get("page_number")) <= 0:
            out["page_number"] = default_page_number
        return out
    bare_slots = {
        str(k): v
        for k, v in parsed.items()
        if re.fullmatch(r"s[1-9]", str(k), flags=re.IGNORECASE) and isinstance(v, dict)
    }
    if bare_slots:
        pnum = default_page_number if force_page_number else _parse_page_number(
            parsed.get("page_number"), default=default_page_number
        )
        return {
            "page_number": pnum,
            "dynamic_gutter_crossing": bool(parsed.get("dynamic_gutter_crossing", True)),
            "slots": bare_slots,
        }
    return None


def _parse_spine_from_dict(raw: Any, *, fallback: StorySpine | None = None) -> WritersRoomSpine | None:
    if not isinstance(raw, dict):
        return WritersRoomSpine.model_validate(fallback.model_dump()) if fallback else None
    spine_keys = {
        "premise",
        "concrete_stakes",
        "human_conflict",
        "protagonist_goal",
        "protagonist_flaw",
        "antagonist_logic",
        "antagonist_plan",
        "irreversible_turn",
        "climax_mechanism",
        "ending_resonance",
    }
    if not any(str(raw.get(k) or "").strip() for k in spine_keys):
        return WritersRoomSpine.model_validate(fallback.model_dump()) if fallback else None
    clean: dict[str, Any] = {}
    for k in spine_keys:
        if k in raw and raw[k] is not None:
            clean[k] = str(raw[k]).strip()
    raw_sp = raw.get("setup_payoff_chain")
    if isinstance(raw_sp, list):
        clean["setup_payoff_chain"] = [
            SetupPayoffBeat.model_validate(item).model_dump()
            if isinstance(item, dict)
            else {"element": str(item).strip(), "setup_page": 1, "payoff_page": 1, "how": ""}
            for item in raw_sp[:10]
            if item
        ]
    return WritersRoomSpine.model_validate(clean)


def _parse_page_beats_from_dict(raw: Any, project: ProjectState) -> list[PageCausalBeat]:
    if not isinstance(raw, dict):
        return []
    pages_in = raw.get("pages")
    if not isinstance(pages_in, list):
        return []
    valid_pnums = {p.page_number for p in _ordered_interior_pages(project)}
    beats: list[PageCausalBeat] = []
    for item in pages_in:
        if not isinstance(item, dict):
            continue
        pnum = _parse_page_number(item.get("page_number"))
        if pnum not in valid_pnums:
            continue
        has_causal = any(
            str(item.get(k) or "").strip()
            for k in ("scene_location", "entering_from", "page_goal", "conflict_turn", "exiting_to")
        ) or isinstance(item.get("slot_beats"), dict)
        if not has_causal:
            continue
        slot_beats_out: dict[str, SlotBeatSpec] = {}
        raw_sb = item.get("slot_beats")
        if isinstance(raw_sb, dict):
            for sid, sdict in raw_sb.items():
                if not isinstance(sdict, dict):
                    continue
                slot_beats_out[str(sid)] = SlotBeatSpec(
                    page_number=pnum,
                    slot_id=str(sid),
                    silent=bool(sdict.get("silent", False)),
                    dramatic_function=str(sdict.get("dramatic_function") or "").strip(),
                    visual_story_beat=str(sdict.get("visual_story_beat") or "").strip(),
                    must_convey=str(sdict.get("must_convey") or "").strip(),
                    emotional_subtext=str(sdict.get("emotional_subtext") or "").strip(),
                    visible_speakers=[str(x).strip() for x in (sdict.get("visible_speakers") or []) if str(x).strip()],
                    cross_gutter_lettering=bool(sdict.get("cross_gutter_lettering", False)),
                    breakout_edges=[
                        str(e).strip().lower()
                        for e in (sdict.get("breakout_edges") or [])
                        if str(e).strip().lower() in {"top", "bottom", "left", "right"}
                    ],
                )
        beats.append(
            PageCausalBeat(
                page_number=pnum,
                scene_location=str(item.get("scene_location") or "").strip(),
                entering_from=str(item.get("entering_from") or "").strip(),
                page_goal=str(item.get("page_goal") or "").strip(),
                conflict_turn=str(item.get("conflict_turn") or "").strip(),
                exiting_to=str(item.get("exiting_to") or "").strip(),
                slot_beats=slot_beats_out,
            )
        )
    return beats


def plan_story_spine_and_beats_with_llm(
    project: ProjectState,
    *,
    llm_call: Any,
    seed_spine: StorySpine | None = None,
    seed_page_beats: list[PageCausalBeat] | None = None,
) -> dict[str, Any]:
    """Run Pass 1 (Story Spine) + Pass 2 (Causal Beat Sheet) via `llm_call(system, user) -> str`."""
    snapshot = _serialize_project_for_writers_room(project)
    prompts = build_writers_room_prompts(project, spine=seed_spine)

    # Pass 1: Story Spine
    spine: WritersRoomSpine | None = (
        WritersRoomSpine.model_validate(seed_spine.model_dump()) if seed_spine is not None else None
    )
    if spine is None:
        raw_p1 = llm_call(
            prompts["pass1_spine"],
            f"Analyze this issue's visual panels and synopsis, then lock its concrete Story Spine:\n{snapshot}",
        )
        parsed_p1 = _safe_extract_json(raw_p1)
        spine = _parse_spine_from_dict(parsed_p1, fallback=project.story_spine)

    # Pass 2: Causal Page Beat Sheet (preserve explicit seed_page_beats if supplied)
    if seed_page_beats is not None:
        page_beats = list(seed_page_beats)
    else:
        p2_prompts = build_writers_room_prompts(project, spine=spine)
        raw_p2 = llm_call(
            p2_prompts["pass2_visual_beats"],
            f"Map each interior page's causal bridge and per-slot beats for these drawn panels:\n{snapshot}",
        )
        parsed_p2 = _safe_extract_json(raw_p2)
        page_beats = _parse_page_beats_from_dict(parsed_p2, project)

    if spine is not None:
        project.story_spine = spine
    if page_beats:
        project.page_beats = page_beats

    return {
        "story_spine": spine.model_dump(mode="json") if spine else None,
        "page_beats": [pb.model_dump(mode="json") for pb in page_beats],
    }


def run_cold_reader_audit(
    project: ProjectState,
    *,
    llm_call: Any | None = None,
) -> dict[str, Any]:
    """Run deterministic Story Coherence + optional LLM Cold-Reader Blind Table Read."""
    det = audit_story_coherence(project)
    result: dict[str, Any] = {
        "deterministic": det,
        "cold_reader": None,
        "combined_score": int(det["coherence_score"]),
        "passed": bool(det["passed"]),
    }
    if llm_call is None:
        return result

    blind_script = build_cold_reader_script(project)
    prompts = build_writers_room_prompts(project)
    raw_cr = llm_call(
        prompts["cold_reader_audit"],
        f"Read this comic script cold (you have NO synopsis) and audit story comprehension & dialogue:\n\n{blind_script}",
    )
    parsed = _safe_extract_json(raw_cr)
    if not isinstance(parsed, dict) or (
        not isinstance(parsed.get("scores"), dict)
        and not isinstance(parsed.get("clarity_score"), (int, float))
        and not isinstance(parsed.get("naturalness_score"), (int, float))
    ):
        result["cold_reader"] = {
            "error": "Cold-Reader LLM did not return valid JSON with a 'scores' object or dual scores.",
            "raw_excerpt": str(raw_cr or "")[:400],
        }
        return result

    raw_scores = parsed.get("scores") if isinstance(parsed.get("scores"), dict) else {}
    axis_keys = (
        "clarity_and_stakes",
        "causal_continuity",
        "character_motivation",
        "dialogue_naturalness",
        "setup_and_payoff",
    )
    clean_scores: dict[str, int] = {}
    for k in axis_keys:
        val = raw_scores.get(k, 12)
        try:
            clean_scores[k] = max(0, min(20, int(round(float(val)))))
        except (TypeError, ValueError):
            clean_scores[k] = 12

    has_explicit_clarity = isinstance(parsed.get("clarity_score"), (int, float)) and not isinstance(
        parsed.get("clarity_score"), bool
    )
    has_explicit_nat = isinstance(parsed.get("naturalness_score"), (int, float)) and not isinstance(
        parsed.get("naturalness_score"), bool
    )
    derived_clarity = int(
        round(
            (
                clean_scores["clarity_and_stakes"]
                + clean_scores["causal_continuity"]
                + clean_scores["character_motivation"]
                + clean_scores["setup_and_payoff"]
            )
            * 100.0
            / 80.0
        )
    )
    derived_naturalness = clean_scores["dialogue_naturalness"] * 5

    clarity_score = (
        max(0, min(100, int(round(float(parsed["clarity_score"])))))
        if has_explicit_clarity
        else max(0, min(100, derived_clarity))
    )
    naturalness_score = (
        max(0, min(100, int(round(float(parsed["naturalness_score"])))))
        if has_explicit_nat
        else max(0, min(100, derived_naturalness))
    )
    if has_explicit_clarity and has_explicit_nat:
        llm_total = max(0, min(100, int(round(0.5 * clarity_score + 0.5 * naturalness_score))))
    elif raw_scores:
        llm_total = sum(clean_scores.values())
    else:
        llm_total = max(0, min(100, int(round(0.5 * clarity_score + 0.5 * naturalness_score))))

    confusions = [str(c).strip() for c in (parsed.get("confusions") or []) if str(c).strip()][:12]
    naturalness_issues = [
        str(c).strip() for c in (parsed.get("naturalness_issues") or []) if str(c).strip()
    ][:12]
    panel_defects = [
        d for d in (parsed.get("panel_defects") or []) if isinstance(d, dict)
    ][:20]

    cr_passed = bool(
        clarity_score >= 78
        and naturalness_score >= 78
        and llm_total >= 78
    )
    cr_model = ColdReaderAudit(
        cold_reader_summary=str(parsed.get("cold_reader_summary") or "").strip(),
        scores=clean_scores,
        clarity_score=clarity_score,
        naturalness_score=naturalness_score,
        llm_score=llm_total,
        confusions=confusions,
        naturalness_issues=naturalness_issues,
        panel_defects=panel_defects,
        verdict=str(parsed.get("verdict") or "").strip(),
        passed=cr_passed,
    )
    cr_block = cr_model.model_dump(mode="json")
    combined = int(round(0.45 * int(det["coherence_score"]) + 0.55 * llm_total))
    result["cold_reader"] = cr_block
    result["clarity_score"] = clarity_score
    result["naturalness_score"] = naturalness_score
    result["combined_score"] = max(0, min(100, combined))
    result["passed"] = bool(
        result["combined_score"] >= 78
        and bool(det["passed"])
        and llm_total >= 75
        and clarity_score >= 78
        and naturalness_score >= 78
    )
    return result


def _summarize_previous_page_for_carryover(page: Any, page_beat: PageCausalBeat | None) -> str:
    lines: list[str] = [f"Previous Page {page.page_number} ({page.scene_header or 'scene'}):"]
    if page_beat and page_beat.exiting_to:
        lines.append(f"  Exited toward: {page_beat.exiting_to}")
    spoken: list[str] = []
    for sid in _ordered_slot_ids(page):
        sl = page.slots[sid]
        for cap in sl.captions:
            spoken.append(f"[{sid} CAP] {cap.text}")
        for bal in sl.balloons:
            spoken.append(f"[{sid} {bal.speaker}] \"{bal.text}\"")
    if spoken:
        lines.append("  Final beats: " + " | ".join(spoken[-3:]))
    return "\n".join(lines)


def _payload_has_any_text_for_page(payload: dict[str, Any], page_number: int) -> bool:
    """Return True if a single-page or multi-page payload writes at least one balloon or caption."""
    pages_list = payload.get("pages")
    if isinstance(pages_list, list):
        target_specs = [
            p for p in pages_list if isinstance(p, dict) and _parse_page_number(p.get("page_number")) == page_number
        ] or [p for p in pages_list if isinstance(p, dict)]
    else:
        target_specs = [payload]
    for pg_spec in target_specs:
        slots = pg_spec.get("slots")
        if not isinstance(slots, dict):
            continue
        for sl_spec in slots.values():
            if not isinstance(sl_spec, dict):
                continue
            for rb in sl_spec.get("balloons") or []:
                if isinstance(rb, dict) and str(rb.get("text") or "").strip():
                    return True
            for rc in sl_spec.get("captions") or []:
                if isinstance(rc, str) and rc.strip():
                    return True
                if isinstance(rc, dict) and str(rc.get("text") or "").strip():
                    return True
    return False


def rewrite_project_dialogue_with_llm(
    project: ProjectState,
    *,
    llm_call: Any,
    spine: StorySpine | None = None,
    max_editor_passes: int = 2,
    pipeline_mode: Literal["auto", "standard", "full_4pass"] = "auto",
    run_cold_reader: bool = False,
    fast_local: bool = False,
    progress_cb: Any | None = None,
    cancel_event: Any | None = None,
) -> dict[str, Any]:
    """Run decoupled Writers' Room passes via `llm_call(system, user) -> str`.

    Preserves 100% of existing rendered panel images while rewriting dialogue, captions,
    and dynamic cross-gutter/breakout cues.

    Modes:
    - `"standard"`: Pass 3 (whole-issue) + Pass 4 line editor loop.
    - `"full_4pass"`: Pass 1 (Story Spine) -> Pass 2 (Causal Beat Sheet) ->
      Pass 3 (Scene-by-Scene page-by-page dialogue with continuity carry-over) ->
      Pass 4 (Anti-Slop + Story Coherence + optional Cold-Reader repair loop).
    - `"auto"` (default): uses `full_4pass` on multi-page issues (`>= 2` interior pages)
      when no spine is pre-supplied, gracefully falling back to whole-issue application if
      a lightweight caller/mock returns a full `{"pages": [...]}` payload directly.
    """
    def _check_cancel() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("Writers' Room rewrite cancelled")

    def _report(pct: float, detail: str) -> None:
        if callable(progress_cb):
            try:
                progress_cb(pct, detail)
            except Exception:
                pass

    _check_cancel()
    before_audit = audit_dialogue_slop(project)
    coherence_before = audit_story_coherence(project)
    working = copy.deepcopy(project)
    interior_pages = _ordered_interior_pages(working)
    passes_executed: list[str] = []

    use_full_4pass = (
        pipeline_mode == "full_4pass"
        or (pipeline_mode == "auto" and len(interior_pages) >= 2 and spine is None and working.story_spine is None)
    )
    active_spine: WritersRoomSpine | None = (
        WritersRoomSpine.model_validate(spine.model_dump())
        if spine is not None
        else (
            WritersRoomSpine.model_validate(working.story_spine.model_dump())
            if working.story_spine is not None
            else None
        )
    )
    page_beats: list[PageCausalBeat] = list(working.page_beats or [])
    pre_captured_pages_payload: dict[str, Any] | None = None

    # Pass 1 + Pass 2: Lock Story Spine & Causal Beat Sheet
    if use_full_4pass and interior_pages:
        snapshot = _serialize_project_for_writers_room(working)
        prompts_p1 = build_writers_room_prompts(working, spine=active_spine)
        if active_spine is None:
            _check_cancel()
            _report(8.0, "Pass 1/4: Locking Story Spine...")
            raw_p1 = llm_call(
                prompts_p1["pass1_spine"],
                f"Analyze this issue's visual panels and synopsis, then lock its concrete Story Spine:\n{snapshot}",
            )
            parsed_p1 = _safe_extract_json(raw_p1)
            parsed_spine = _parse_spine_from_dict(parsed_p1)
            if parsed_spine is not None:
                active_spine = parsed_spine
                working.story_spine = active_spine
                passes_executed.append("pass1_spine")
            elif isinstance(parsed_p1, dict) and isinstance(parsed_p1.get("pages"), list):
                # Lightweight/mock writer directly returned a dialogue pages payload
                pre_captured_pages_payload = parsed_p1

        if pre_captured_pages_payload is None and not page_beats:
            _check_cancel()
            _report(18.0, "Pass 2/4: Planning Causal Page Beat Sheet...")
            prompts_p2 = build_writers_room_prompts(working, spine=active_spine)
            raw_p2 = llm_call(
                prompts_p2["pass2_visual_beats"],
                f"Map each interior page's causal bridge and per-slot beats for these drawn panels:\n{snapshot}",
            )
            parsed_p2 = _safe_extract_json(raw_p2)
            parsed_beats = _parse_page_beats_from_dict(parsed_p2, working)
            if parsed_beats:
                page_beats = parsed_beats
                working.page_beats = page_beats
                passes_executed.append("pass2_causal_beats")
            elif isinstance(parsed_p2, dict) and isinstance(parsed_p2.get("pages"), list):
                pre_captured_pages_payload = parsed_p2

    if active_spine is not None:
        working.story_spine = active_spine

    # Pass 3: Dialogue Rewrite (Scene-by-Scene in full_4pass for small-brain focus, else whole-issue)
    updated_slots = 0
    merged_splits = 0
    converted_leaks = 0

    if pre_captured_pages_payload is not None:
        _report(45.0, "Pass 3/4: Applying dialogue draft...")
        p3_res = apply_dialogue_rewrite_payload(working, pre_captured_pages_payload, enable_dynamic_layout=True)
        updated_slots = int(p3_res.get("updated_slots") or 0)
        merged_splits = int(p3_res.get("merged_ellipsis_splits") or 0)
        converted_leaks = int(p3_res.get("converted_narrator_leaks") or 0)
        passes_executed.append("pass3_dialogue_whole_issue")
    elif use_full_4pass and len(interior_pages) >= 2:
        beats_by_pnum = {pb.page_number: pb for pb in page_beats}
        prev_recap = ""
        all_pnums = {p.page_number for p in interior_pages}
        total_int = len(interior_pages)
        for idx, pg in enumerate(interior_pages):
            _check_cancel()
            pct = 25.0 + (40.0 * idx / float(max(1, total_int)))
            _report(pct, f"Pass 3/4: Writing dialogue for page {pg.page_number} ({idx + 1}/{total_int})...")
            pb = beats_by_pnum.get(pg.page_number)
            orig_had_text = any(bool(sl.balloons or sl.captions) for sl in pg.slots.values())
            sys_p, usr_p = _build_single_page_dialogue_prompt(
                working,
                pg,
                spine=active_spine,
                page_beat=pb,
                prev_page_recap=prev_recap,
                total_interior_pages=total_int,
                interior_index=idx,
            )
            raw_pg = llm_call(sys_p, usr_p)
            coerced_pg = _coerce_page_payload(
                _safe_extract_json(raw_pg),
                default_page_number=pg.page_number,
                force_page_number=True,
            )
            silent_wipe = bool(
                coerced_pg is not None
                and orig_had_text
                and len(pg.slots) >= 2
                and not _payload_has_any_text_for_page(coerced_pg, pg.page_number)
            )
            if coerced_pg is None or silent_wipe:
                # One focused retry for small brains that slipped JSON schema or wiped a speaking page
                reminder = (
                    f'\n\nREMINDER: Write spoken dialogue for non-locked speaking slots on page {pg.page_number} '
                    f'and return ONLY a single valid JSON object: {{"page_number": {pg.page_number}, '
                    f'"dynamic_gutter_crossing": true, "slots": {{"s1": {{"balloons": [...], "captions": []}}}}}}.'
                )
                raw_retry = llm_call(sys_p, usr_p + reminder)
                retry_coerced = _coerce_page_payload(
                    _safe_extract_json(raw_retry),
                    default_page_number=pg.page_number,
                    force_page_number=True,
                )
                if retry_coerced is not None:
                    coerced_pg = retry_coerced
            if coerced_pg is None:
                raise ValueError(
                    f"Writers' Room Pass 3 (page {pg.page_number}) returned JSON missing 'slots' or 'pages'"
                )
            if isinstance(coerced_pg.get("pages"), list):
                returned_pnums = {
                    _parse_page_number(x.get("page_number"))
                    for x in coerced_pg["pages"]
                    if isinstance(x, dict)
                }
                p_res = apply_dialogue_rewrite_payload(working, coerced_pg, enable_dynamic_layout=True)
                updated_slots += int(p_res.get("updated_slots") or 0)
                merged_splits += int(p_res.get("merged_ellipsis_splits") or 0)
                converted_leaks += int(p_res.get("converted_narrator_leaks") or 0)
                if all_pnums.issubset(returned_pnums):
                    passes_executed.append("pass3_dialogue_whole_issue")
                    break
            else:
                p_res = apply_dialogue_rewrite_payload(working, coerced_pg, enable_dynamic_layout=True)
                updated_slots += int(p_res.get("updated_slots") or 0)
                merged_splits += int(p_res.get("merged_ellipsis_splits") or 0)
                converted_leaks += int(p_res.get("converted_narrator_leaks") or 0)
            prev_recap = _summarize_previous_page_for_carryover(pg, pb)
        else:
            passes_executed.append("pass3_dialogue_page_by_page")
    else:
        _check_cancel()
        _report(35.0, "Pass 3: Writing issue dialogue...")
        prompts = build_writers_room_prompts(working, spine=active_spine, page_beats=page_beats)
        script_snapshot = _serialize_project_for_writers_room(working)
        raw_p3 = llm_call(
            prompts["pass3_dialogue"],
            f"Here is the current issue (visuals are ALREADY DRAWN; rewrite ONLY dialogue, captions, and cross_gutter/breakout_edges):\n{script_snapshot}",
        )
        parsed_p3 = extract_json_object(str(raw_p3 or ""))
        if not isinstance(parsed_p3, dict) or not isinstance(parsed_p3.get("pages"), list):
            raise ValueError("Writers' Room Pass 3 did not return valid JSON with a 'pages' list")
        p3_res = apply_dialogue_rewrite_payload(working, parsed_p3, enable_dynamic_layout=True)
        updated_slots = int(p3_res.get("updated_slots") or 0)
        merged_splits = int(p3_res.get("merged_ellipsis_splits") or 0)
        converted_leaks = int(p3_res.get("converted_narrator_leaks") or 0)
        passes_executed.append("pass3_dialogue_whole_issue")

    # Pass 4: Cold-Reader + Anti-Slop + Coherence Line Editor loop
    editor_passes_run = 0
    latest_cr: dict[str, Any] | None = None
    rolled_back_any_p4 = False
    eff_max_editor_passes = max(0, int(max_editor_passes))
    if fast_local:
        eff_max_editor_passes = min(eff_max_editor_passes, 1)

    for ed_idx in range(eff_max_editor_passes):
        _check_cancel()
        cur_slop = audit_dialogue_slop(working)
        cur_coh = audit_story_coherence(working)
        cr_payload: dict[str, Any] | None = None
        if run_cold_reader:
            _report(70.0 + ed_idx * 10.0, f"Pass 4/4: Running Cold-Reader Blind Table Read (round {ed_idx + 1})...")
            cr_full = run_cold_reader_audit(working, llm_call=llm_call)
            latest_cr = cr_full
            cr_payload = cr_full.get("cold_reader") if isinstance(cr_full.get("cold_reader"), dict) else None
            passes_executed.append("cold_reader_audit")

        needs_edit = not cur_slop["passed"]
        if use_full_4pass and not cur_coh["passed"]:
            needs_edit = True
        if run_cold_reader and cr_payload and not cr_payload.get("passed", True):
            needs_edit = True
        if not needs_edit:
            break

        editor_passes_run += 1
        _report(75.0 + ed_idx * 10.0, f"Pass 4/4: Running surgical line editor (pass {editor_passes_run})...")
        pre_edit_pages = copy.deepcopy(working.pages)
        pre_edit_key = (
            int(cur_coh["coherence_score"]),
            -int(cur_slop["slop_issue_count"]),
            -int(cur_coh["issue_count"]),
        )
        pre_edit_balloons = int(cur_slop["balloon_count"])

        p4_prompts = build_writers_room_prompts(
            working,
            spine=active_spine,
            slop_audit=cur_slop,
            page_beats=page_beats,
            coherence_audit=cur_coh,
            cold_reader=cr_payload,
        )
        applied_any_p4 = False
        if use_full_4pass and len(interior_pages) >= 2:
            # Surgical per-page Pass 4 so small local brains never truncate a whole-issue JSON blob!
            flagged_pnums: set[int] = set()
            for iss in (cur_slop.get("issues") or []) + (cur_coh.get("issues") or []):
                loc = str(iss.get("location") or "")
                m_p = re.search(r"p(\d+)", loc)
                if m_p:
                    flagged_pnums.add(int(m_p.group(1)))
            if isinstance(cr_payload, dict):
                for pd in cr_payload.get("panel_defects") or []:
                    if isinstance(pd, dict) and pd.get("page_number"):
                        pnum_pd = _parse_page_number(pd.get("page_number"))
                        if pnum_pd > 0:
                            flagged_pnums.add(pnum_pd)
            need_global_edit = any(
                iss.get("code")
                in {
                    "low_silent_panel_ratio",
                    "cryptic_telegram_dialogue",
                    "thin_issue_narrative",
                    "voice_homogeneity",
                    "overcrowded_panel_balloons",
                    "caption_balloon_duplication",
                }
                for iss in (cur_slop.get("issues") or []) + (cur_coh.get("issues") or [])
            ) or (
                isinstance(cr_payload, dict)
                and (
                    (
                        isinstance(cr_payload.get("naturalness_score"), (int, float))
                        and not isinstance(cr_payload.get("naturalness_score"), bool)
                        and float(cr_payload["naturalness_score"]) < 78.0
                    )
                    or (
                        not cr_payload.get("passed", True)
                        and bool(cr_payload.get("naturalness_issues"))
                    )
                )
            )
            target_pages = (
                interior_pages
                if (need_global_edit or not flagged_pnums)
                else [p for p in interior_pages if p.page_number in flagged_pnums]
            )
            target_pnums = {p.page_number for p in target_pages}
            covered_pnums: set[int] = set()
            p4_sys = (
                p4_prompts["pass4_line_editor"]
                + "\n\nSURGICAL SINGLE-PAGE EDIT: Return ONLY valid JSON for the single requested page: "
                "{\"page_number\": int, \"dynamic_gutter_crossing\": true, \"slots\": {...}} "
                "(or {\"pages\": [{...}]})."
            )
            for pg in target_pages:
                if pg.page_number in covered_pnums:
                    continue
                _check_cancel()
                pg_snap = {
                    "page_number": pg.page_number,
                    "scene_header": pg.scene_header,
                    "slots": {
                        sid: {
                            "visible_characters": _resolve_visible_speakers_for_slot(working, pg.slots[sid]),
                            "visual_summary": _clean_visual_action_for_reader(pg.slots[sid].chunks, max_chars=200),
                            "balloons": [
                                {"speaker": b.speaker, "style": b.style, "text": b.text}
                                for b in pg.slots[sid].balloons
                            ],
                            "captions": [{"text": c.text} for c in pg.slots[sid].captions],
                            "sfx": [s.text for s in pg.slots[sid].sfx],
                        }
                        for sid in _ordered_slot_ids(pg)
                    },
                }
                raw_p4 = llm_call(
                    p4_sys,
                    f"Edit ONLY Page {pg.page_number} to fix all flagged defects affecting this page (and silence pure SFX/reaction panels if silent ratio < 30%):\n"
                    + json.dumps(pg_snap, indent=2),
                )
                parsed_p4 = _coerce_page_payload(
                    _safe_extract_json(raw_p4),
                    default_page_number=pg.page_number,
                    force_page_number=True,
                )
                if parsed_p4 is not None:
                    p4_res = apply_dialogue_rewrite_payload(working, parsed_p4, enable_dynamic_layout=True)
                    updated_slots = max(updated_slots, int(p4_res.get("updated_slots") or 0))
                    merged_splits += int(p4_res.get("merged_ellipsis_splits") or 0)
                    converted_leaks += int(p4_res.get("converted_narrator_leaks") or 0)
                    applied_any_p4 = True
                    if isinstance(parsed_p4.get("pages"), list):
                        for p_item in parsed_p4["pages"]:
                            if isinstance(p_item, dict):
                                covered_pnums.add(_parse_page_number(p_item.get("page_number")))
                    else:
                        covered_pnums.add(pg.page_number)
                    if target_pnums.issubset(covered_pnums):
                        break
        else:
            cur_snapshot = _serialize_project_for_writers_room(working)
            raw_p4 = llm_call(
                p4_prompts["pass4_line_editor"],
                f"Current draft needing story & line edits:\n{cur_snapshot}",
            )
            parsed_p4 = _safe_extract_json(raw_p4)
            if isinstance(parsed_p4, dict) and (
                isinstance(parsed_p4.get("pages"), list)
                or (_parse_page_number(parsed_p4.get("page_number")) > 0 and isinstance(parsed_p4.get("slots"), dict))
            ):
                p4_res = apply_dialogue_rewrite_payload(working, parsed_p4, enable_dynamic_layout=True)
                updated_slots = max(updated_slots, int(p4_res.get("updated_slots") or 0))
                merged_splits += int(p4_res.get("merged_ellipsis_splits") or 0)
                converted_leaks += int(p4_res.get("converted_narrator_leaks") or 0)
                applied_any_p4 = True

        if applied_any_p4:
            post_slop = audit_dialogue_slop(working)
            post_coh = audit_story_coherence(working)
            post_edit_key = (
                int(post_coh["coherence_score"]),
                -int(post_slop["slop_issue_count"]),
                -int(post_coh["issue_count"]),
            )
            wiped_dialogue = pre_edit_balloons > 0 and int(post_slop["balloon_count"]) == 0
            if wiped_dialogue or post_edit_key < pre_edit_key:
                # Regression rollback guard: never let a small-brain Pass 4 edit degrade the script
                working.pages = pre_edit_pages
                interior_pages = _ordered_interior_pages(working)
                rolled_back_any_p4 = True
                passes_executed.append(f"pass4_editor_{editor_passes_run}_rolled_back")
                break
            passes_executed.append(f"pass4_editor_{editor_passes_run}")

    if run_cold_reader and (latest_cr is None or (editor_passes_run > 0 and not rolled_back_any_p4)):
        _check_cancel()
        _report(95.0, "Running final Cold-Reader verification...")
        latest_cr = run_cold_reader_audit(working, llm_call=llm_call)
        passes_executed.append("cold_reader_final")

    if latest_cr is not None:
        working.latest_story_audit = latest_cr

    after_audit = audit_dialogue_slop(working)
    coherence_after = audit_story_coherence(working)
    _report(100.0, "Writers' Room rewrite complete.")

    # Commit updated pages & durable Writers' Room state back into `project` in place
    project.pages = working.pages
    if working.story_spine is not None:
        project.story_spine = working.story_spine
    if working.page_beats:
        project.page_beats = working.page_beats
    if working.latest_story_audit is not None:
        project.latest_story_audit = working.latest_story_audit

    return {
        "before": before_audit,
        "after": after_audit,
        "coherence_before": coherence_before,
        "coherence_after": coherence_after,
        "cold_reader_after": latest_cr,
        "story_spine": working.story_spine.model_dump(mode="json") if working.story_spine else None,
        "page_beats": [pb.model_dump(mode="json") for pb in working.page_beats],
        "pipeline_mode": "full_4pass" if use_full_4pass else "standard",
        "fast_local": bool(fast_local),
        "passes_executed": passes_executed,
        "editor_passes_run": editor_passes_run,
        "updated_slots": updated_slots,
        "merged_ellipsis_splits": merged_splits,
        "converted_narrator_leaks": converted_leaks,
    }
