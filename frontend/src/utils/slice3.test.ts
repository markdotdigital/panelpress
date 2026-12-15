import { afterEach, describe, expect, it, vi } from "vitest";
import {
  ApiError,
  approvePlan,
  isApprovalRequiredResponse,
  listPlans,
  rejectPlan,
  runShowrunnerTurn,
  runSlotQa,
  sendDirectorChat,
} from "../api/client";
import type { ActionPlan, PlannedAction, VlmQaReport } from "../types/api";
import {
  buildApprovalAlertFrom202,
  formatActionTarget,
  INITIAL_SHOWRUNNER_STREAM,
  isQaPassed,
  mergeActionPlans,
  reduceShowrunnerEvent,
} from "./slice3";

function makeAction(overrides: Partial<PlannedAction> = {}): PlannedAction {
  return {
    action_id: "act_1",
    kind: "edit_text_prompt",
    target_page: 2,
    target_slot_id: "s1",
    targets_locked_or_approved: false,
    requires_protected_node: false,
    summary: "Update chunk 1 subject tags",
    diff_preview: { chunks: ["heroine, dark coat"] },
    tool_name: "update_panel_slot",
    tool_args: { page_number: 2, slot_id: "s1" },
    ...overrides,
  };
}

function makePlan(overrides: Partial<ActionPlan> = {}): ActionPlan {
  return {
    plan_id: "plan_1",
    summary: "Edit page 2 panel 1",
    autonomy_level: 2,
    actions: [makeAction()],
    requires_approval: true,
    approval_reasons: ["Manual apply required at L2"],
    status: "proposed",
    created_at: "2026-12-01T00:00:00Z",
    ...overrides,
  };
}

describe("Slice 3 helpers & reducers", () => {
  it("normalizes VlmQaReport passed vs pass alias", () => {
    expect(isQaPassed(null)).toBe(false);
    expect(isQaPassed(undefined)).toBe(false);
    expect(isQaPassed({ passed: true } as VlmQaReport)).toBe(true);
    expect(isQaPassed({ pass: true } as VlmQaReport)).toBe(true);
    expect(isQaPassed({ passed: false, pass: true } as VlmQaReport)).toBe(false);
  });

  it("formats PlannedAction targets cleanly", () => {
    expect(formatActionTarget(makeAction({ target_page: 2, target_slot_id: "s1" }))).toBe(
      "P2 · S1"
    );
    expect(formatActionTarget(makeAction({ target_page: 3, target_slot_id: null }))).toBe(
      "P3"
    );
    expect(formatActionTarget(makeAction({ target_page: null, target_slot_id: "s4" }))).toBe(
      "S4"
    );
    expect(formatActionTarget(makeAction({ target_page: null, target_slot_id: null }))).toBe(
      "Project"
    );
  });

  it("merges persisted and live ActionPlans with status precedence", () => {
    const proposed = makePlan({ plan_id: "plan_1", status: "proposed" });
    const applied = makePlan({ plan_id: "plan_1", status: "applied" });
    const liveNew = makePlan({ plan_id: "plan_2", status: "proposed" });

    const mergedTerminal = mergeActionPlans([applied], proposed);
    expect(mergedTerminal).toHaveLength(1);
    expect(mergedTerminal[0].status).toBe("applied");

    const mergedUpgrade = mergeActionPlans([proposed], applied);
    expect(mergedUpgrade).toHaveLength(1);
    expect(mergedUpgrade[0].status).toBe("applied");

    const mergedAppend = mergeActionPlans([applied], liveNew);
    expect(mergedAppend.map((p) => p.plan_id)).toEqual(["plan_1", "plan_2"]);
  });

  it("reduces Showrunner SSE events and resets buffer on new turn after completion", () => {
    let state = reduceShowrunnerEvent(INITIAL_SHOWRUNNER_STREAM, "showrunner.step", {
      step: 1,
      phase: "thinking",
      label: "Thinking · Step 1",
    });
    expect(state.active).toBe(true);
    expect(state.stepPhase).toBe("thinking");
    expect(state.stepLabel).toBe("Thinking · Step 1");

    state = reduceShowrunnerEvent(state, "showrunner.thought", {
      step: 1,
      thought: "Inspecting P2 S1",
      reasoning: "Checking lock state",
    });
    state = reduceShowrunnerEvent(state, "showrunner.token", {
      step: 1,
      token: "Hello",
    });
    state = reduceShowrunnerEvent(state, "showrunner.token", {
      step: 1,
      token: " ",
    });
    state = reduceShowrunnerEvent(state, "showrunner.token", {
      step: 2,
      token: "world",
    });
    state = reduceShowrunnerEvent(state, "showrunner.tool_call", {
      step: 2,
      tool_name: "inspect_page",
      arguments: { page_number: 2 },
      ok: true,
      summary: "Inspected P2",
      kind: "read",
    });

    expect(state.active).toBe(true);
    expect(state.currentStep).toBe(2);
    expect(state.thoughts).toHaveLength(1);
    expect(state.tokens).toBe("Hello world");
    expect(state.toolCalls).toHaveLength(1);
    expect(state.toolCalls[0].tool_name).toBe("inspect_page");

    const plan = makePlan({ plan_id: "plan_live" });
    state = reduceShowrunnerEvent(state, "showrunner.plan_proposed", {
      plan,
      auto_applied: false,
    });
    expect(state.active).toBe(false);
    expect(state.stepLabel).toBeNull();
    expect(state.stepPhase).toBeNull();
    expect(state.latestPlan?.plan_id).toBe("plan_live");

    // Next turn arriving via SSE while !prev.active must wipe previous turn buffer
    const nextTurn = reduceShowrunnerEvent(state, "showrunner.thought", {
      step: 1,
      thought: "Starting fresh turn",
    });
    expect(nextTurn.active).toBe(true);
    expect(nextTurn.currentStep).toBe(1);
    expect(nextTurn.tokens).toBe("");
    expect(nextTurn.toolCalls).toEqual([]);
    expect(nextTurn.latestPlan).toBeNull();
    expect(nextTurn.thoughts).toEqual([
      { step: 1, thought: "Starting fresh turn", reasoning: null },
    ]);
  });

  it("detects 202 and approval_needed payloads and extracts alert metadata", () => {
    expect(isApprovalRequiredResponse(202, {})).toBe(true);
    expect(isApprovalRequiredResponse(200, { approval_needed: true })).toBe(true);
    expect(isApprovalRequiredResponse(200, { approval_required: true })).toBe(true);
    expect(isApprovalRequiredResponse(200, { status: "approval_needed" })).toBe(true);
    expect(isApprovalRequiredResponse(200, { ok: true })).toBe(false);

    const alert = buildApprovalAlertFrom202(
      {
        engine_id: "local-gpu",
        scope: "batch",
        panel_id: "p2_s1",
        job_id: "job_9",
        detail: { reason: "Battery below threshold" },
      },
      "fallback"
    );
    expect(alert.engine_id).toBe("local-gpu");
    expect(alert.scope).toBe("batch");
    expect(alert.panel_id).toBe("p2_s1");
    expect(alert.job_id).toBe("job_9");
    expect(alert.reason).toBe("Battery below threshold");
  });
});

describe("Slice 3 API client methods", () => {
  const originalFetch = globalThis.fetch;

  afterEach(() => {
    globalThis.fetch = originalFetch;
    vi.restoreAllMocks();
  });

  it("calls showrunner, plan, qa, and preserved director chat endpoints", async () => {
    const mockFetch = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/showrunner/turn")) {
        return new Response(JSON.stringify({ ok: true, plan: makePlan() }), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      if (url.endsWith("/plans")) {
        return new Response(JSON.stringify({ ok: true, plans: [makePlan()] }), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      if (url.endsWith("/approve")) {
        return new Response(
          JSON.stringify({ ok: false, approval_needed: true, engine_id: "gpu-node" }),
          { status: 202, headers: { "content-type": "application/json" } }
        );
      }
      if (url.endsWith("/reject")) {
        return new Response(
          JSON.stringify({ ok: true, plan: makePlan({ status: "rejected" }) }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      if (url.endsWith("/qa")) {
        return new Response(
          JSON.stringify({ detail: { message: "Slot is locked" } }),
          { status: 409, headers: { "content-type": "application/json" } }
        );
      }
      return new Response(JSON.stringify({ ok: true }), {
        status: 200,
        headers: { "content-type": "application/json" },
      });
    });
    globalThis.fetch = mockFetch as unknown as typeof fetch;

    const turnRes = await runShowrunnerTurn("demo", { prompt: "Polish P2" });
    expect(turnRes.ok).toBe(true);

    const plans = await listPlans("demo");
    expect(plans).toHaveLength(1);

    const approveRes = await approvePlan("demo", "plan_1", { action_ids: ["act_1"] });
    expect(approveRes.status).toBe(202);
    expect(isApprovalRequiredResponse(approveRes.status, approveRes.data)).toBe(true);

    const rejectRes = await rejectPlan("demo", "plan_1", { reason: "Skip" });
    expect(rejectRes.plan.status).toBe("rejected");

    await expect(runSlotQa("demo", "s1", { page_number: 2, auto_reroll: true })).rejects.toThrowError(
      ApiError
    );
    try {
      await runSlotQa("demo", "s1", { page_number: 2 });
    } catch (err) {
      expect(err).toBeInstanceOf(ApiError);
      expect((err as ApiError).status).toBe(409);
      expect((err as ApiError).message).toBe("Slot is locked");
    }

    const legacyRes = await sendDirectorChat("demo", { prompt: "Outline" });
    expect(legacyRes.ok).toBe(true);
  });
});
