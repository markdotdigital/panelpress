import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { ProjectState } from "../types/api";
import { CastBibleModal } from "./CastBibleModal";
import { DirectorChatPane } from "./DirectorChatPane";
import { WorldbookModal } from "./WorldbookModal";

function makeProject(overrides: Partial<ProjectState> = {}): ProjectState {
  const base: ProjectState = {
    schema_version: 1,
    slug: "story-upgrades-demo",
    title: "Clockwork Demo",
    subtitle: "",
    issue_badge: "ISSUE #01",
    synopsis: "",
    autonomy_level: 2,
    writing_pacing: "co_write",
    default_image_engine_id: "blueprint-local",
    default_writer_engine_id: "writer-1",
    cast: {
      elena: {
        id: "elena",
        name: "Elena Vance",
        canonical_hair_lock: "dark chestnut bob",
        palette_locks: [],
        negative_hair_bans: [],
        default_wardrobe: "charcoal coat",
        accessories: "",
        archetype: "Sharp-tongued watchmaker",
        personality: "Fiercely loyal",
        speech_style: "Clipped dry wit",
        relationships: "Distrusts the Clockmaker",
        lora_name: null,
        lora_strength: 0.75,
        sheet_paths: [],
        variant_sheets: {},
      },
    },
    pages: [
      {
        page_number: 1,
        template_id: "turning_point_4panel",
        scene_header: "WORKSHOP",
        cover_meta: null,
        composite_path: null,
        slots: {},
        snapshots: [],
      },
    ],
    worldbook: [
      {
        id: "wb_1",
        title: "Guild Tax",
        category: "world_rule",
        keywords: ["tax", "chronometer"],
        always_on: true,
        enabled: true,
        priority: 80,
        content: "Every stolen minute doubles in debt.",
      },
    ],
    worldbook_max_chars: 3000,
    authors_note: {
      content: "Keep scenes tight and plain.",
      enabled: true,
      depth: 1,
      plain_text_only: true,
    },
    suggest_story_options: true,
    chat_history: [],
    chat_threads: [
      {
        thread_id: "thr_main",
        title: "Main",
        created_at: "2026-12-21T00:00:00Z",
        updated_at: "2026-12-21T00:00:01Z",
        messages: [
          {
            turn_id: "t_u1",
            role: "user",
            content: "Pitch page 1",
            model: null,
            engine_id: null,
            mode: null,
            elapsed_sec: null,
            reasoning: null,
            tool_trace: [],
            plan_id: null,
            created_at: "2026-12-21T00:00:00Z",
          },
          {
            turn_id: "t_a1",
            role: "assistant",
            content: "Elena enters the rain-soaked guild hall.",
            model: "fake-35b",
            engine_id: "writer-1",
            mode: "tiiny_ai",
            elapsed_sec: 1.2,
            reasoning: null,
            tool_trace: [],
            plan_id: null,
            story_options: ["Inspect the ledger", "Confront the clerk"],
            triggered_worldbook_ids: ["wb_1"],
            swipes: [
              {
                content: "Elena enters the rain-soaked guild hall.",
                reasoning: null,
                model: "fake-35b",
                engine_id: "writer-1",
                mode: "tiiny_ai",
                elapsed_sec: 1.2,
                plan_id: null,
                tool_trace: [],
                story_options: ["Inspect the ledger", "Confront the clerk"],
                triggered_worldbook_ids: ["wb_1"],
                created_at: "2026-12-21T00:00:01Z",
              },
              {
                content: "Alternate take: Elena climbs through the skylight.",
                reasoning: null,
                model: "fake-35b",
                engine_id: "writer-1",
                mode: "tiiny_ai",
                elapsed_sec: 1.4,
                plan_id: null,
                tool_trace: [],
                story_options: [],
                triggered_worldbook_ids: ["wb_1"],
                created_at: "2026-12-21T00:00:02Z",
              },
            ],
            active_swipe_index: 0,
            created_at: "2026-12-21T00:00:01Z",
          },
        ],
      },
    ],
    active_thread_id: "thr_main",
    action_plans: [],
    pdf_path: null,
    continuity_sheet_path: null,
    created_at: "2026-12-21T00:00:00Z",
    updated_at: "2026-12-21T00:00:01Z",
  };
  return { ...base, ...overrides };
}

describe("Story Director Upgrades UI", () => {
  it("renders Worldbook launcher, Author's Note toggle, Lore pill, swipe controls, and clickable story options", () => {
    const project = makeProject();
    const html = renderToStaticMarkup(
      <DirectorChatPane
        project={project}
        engines={[]}
        activePageNumber={1}
        activeSlotId="s1"
        lastPlanPreview={null}
        onChangeAutonomy={vi.fn(async () => {})}
        onChangeWriterEngine={vi.fn(async () => {})}
        onSendChat={vi.fn(async () => {})}
        onOpenWorldbook={vi.fn()}
        onSaveAuthorsNote={vi.fn(async () => {})}
        onToggleSuggestStoryOptions={vi.fn(async () => {})}
        onSwipeTurn={vi.fn(async () => {})}
        onSelectTurnSwipe={vi.fn(async () => {})}
      />
    );
    expect(html).toContain('data-testid="director-open-worldbook-btn"');
    expect(html).toContain("Worldbook (1)");
    expect(html).toContain('data-testid="authors-note-toggle"');
    expect(html).toContain('data-testid="suggest-story-options-toggle"');
    expect(html).toContain('data-testid="turn-lore-pill-t_a1"');
    expect(html).toContain("Lore: 1");
    expect(html).toContain('data-testid="turn-swipe-counter"');
    expect(html).toContain("1/2");
    expect(html).toContain('data-testid="turn-swipe-reroll"');
    expect(html).toContain('data-testid="director-story-options"');
    expect(html).toContain("Inspect the ledger");
    expect(html).toContain('data-testid="director-story-option-edit-0"');
    // Static quick-reply chips stay hidden while Continue the Story options are showing
    expect(html).not.toContain('data-testid="director-chip-write-render-page"');
    // Touch targets bumped for mobile swipe ergonomics
    expect(html).toContain("min-h-[32px] min-w-[32px]");
    expect(html).toContain("min-h-[32px] px-2.5");
  });

  it("renders WorldbookModal with entries, budget counter, import/export, and test triggers", () => {
    const project = makeProject();
    const html = renderToStaticMarkup(
      <WorldbookModal
        open={true}
        onClose={vi.fn()}
        project={project}
        activePageNumber={1}
        onSaveWorldbook={vi.fn(async () => {})}
      />
    );
    expect(html).toContain('data-testid="worldbook-modal"');
    expect(html).toContain("Guild Tax");
    expect(html).toContain("Always On");
    expect(html).toContain('data-testid="worldbook-budget-label"');
    expect(html).toContain('data-testid="worldbook-import-btn"');
    expect(html).toContain('data-testid="worldbook-export-btn"');
    expect(html).toContain('data-testid="worldbook-test-triggers-btn"');
    expect(html).toContain('data-testid="worldbook-save-btn"');
  });

  it("renders collapsed Story Persona section in CastBibleModal with director-only note", () => {
    const project = makeProject();
    const html = renderToStaticMarkup(
      <CastBibleModal
        open={true}
        onClose={vi.fn()}
        project={project}
        cacheBust={1}
        onSaveCast={vi.fn(async () => {})}
        onGenerateCastSheet={vi.fn(async () => {})}
        onRemoveCastSheet={vi.fn(async () => {})}
      />
    );
    expect(html).toContain('data-testid="cast-persona-section-elena"');
    expect(html).toContain("Story Persona (Director Chat)");
    expect(html).toContain('data-testid="cast-archetype-elena"');
    expect(html).toContain('data-testid="cast-speech-style-elena"');
    expect(html).toContain("never sent to image generators");
  });

  it("dedupes superseded zero-action swipe plans so only one NO CHANGES card renders", () => {
    const base = makeProject();
    const origThread = base.chat_threads![0];
    const swipedAssistant = {
      ...origThread.messages[1],
      plan_id: "plan_ro_take2",
      swipes: [
        { ...origThread.messages[1].swipes![0], plan_id: "plan_ro_take1" },
        { ...origThread.messages[1].swipes![1], plan_id: "plan_ro_take2" },
      ],
      active_swipe_index: 1,
    };
    const project = makeProject({
      chat_threads: [
        {
          ...origThread,
          messages: [origThread.messages[0], swipedAssistant],
        },
      ],
      action_plans: [
        {
          plan_id: "plan_ro_take1",
          summary: "No mutations staged (tiiny_ai)",
          autonomy_level: 2,
          actions: [],
          requires_approval: false,
          approval_reasons: [],
          status: "applied",
          created_at: "2026-12-21T00:00:01Z",
        },
        {
          plan_id: "plan_ro_take2",
          summary: "No mutations staged (tiiny_ai)",
          autonomy_level: 2,
          actions: [],
          requires_approval: false,
          approval_reasons: [],
          status: "applied",
          created_at: "2026-12-21T00:00:02Z",
        },
        {
          plan_id: "plan_ro_orphan",
          summary: "No mutations staged (tiiny_ai)",
          autonomy_level: 2,
          actions: [],
          requires_approval: false,
          approval_reasons: [],
          status: "applied",
          created_at: "2026-12-21T00:00:03Z",
        },
      ],
    });
    const html = renderToStaticMarkup(
      <DirectorChatPane
        project={project}
        engines={[]}
        activePageNumber={1}
        activeSlotId="s1"
        lastPlanPreview={null}
        onChangeAutonomy={vi.fn(async () => {})}
        onChangeWriterEngine={vi.fn(async () => {})}
        onSendChat={vi.fn(async () => {})}
        onSwipeTurn={vi.fn(async () => {})}
        onSelectTurnSwipe={vi.fn(async () => {})}
      />
    );
    const occurrences = html.split("Read-only reply").length - 1;
    expect(occurrences).toBe(1);
  });
});
