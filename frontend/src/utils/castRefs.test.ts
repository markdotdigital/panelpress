import { describe, expect, it } from "vitest";
import type { CastMember, Slot } from "../types/api";
import { countMissingCastSheets, getMissingCastMembersForSlots, memberHasSheet } from "./castRefs";

function makeMember(id: string, name: string, sheets: string[] = []): CastMember {
  return {
    id,
    name,
    canonical_hair_lock: "",
    negative_hair_bans: [],
    default_wardrobe: "",
    accessories: "",
    lora_name: null,
    lora_strength: 0.75,
    sheet_paths: sheets,
    variant_sheets: {},
  };
}

function makeSlot(overrides: Partial<Slot> = {}): Slot {
  return {
    slot_id: "s1",
    panel_id: "p1_s1",
    panel_type: "character",
    shot_scale: "medium_shot",
    chunks: ["", "", "", ""],
    negative_prompt: "",
    character_profile_ids: [],
    reference_images: [],
    lora_name: null,
    lora_strength: 0.75,
    crop_center: [0.5, 0.5],
    approval_state: "draft",
    locked: false,
    active_render_id: null,
    renders: [],
    balloons: [],
    captions: [],
    sfx: [],
    seed: null,
    engine_id: null,
    model: null,
    sampler: null,
    steps: null,
    cfg_scale: null,
    clip_skip: null,
    shift: null,
    ...overrides,
  };
}

describe("castRefs utilities", () => {
  it("detects missing cast sheets including variant_sheets", () => {
    const empty = makeMember("papa", "Papa Bear");
    const withSheet = makeMember("mama", "Mama Bear", ["cast/mama.png"]);
    const withVariant: CastMember = {
      ...makeMember("baby", "Baby Bear"),
      variant_sheets: { winter: ["cast/baby_winter.png"] },
    };
    expect(memberHasSheet(empty)).toBe(false);
    expect(memberHasSheet(withSheet)).toBe(true);
    expect(memberHasSheet(withVariant)).toBe(true);
    expect(
      countMissingCastSheets({ papa: empty, mama: withSheet, baby: withVariant })
    ).toBe(1);
  });

  it("resolves missing cast members by pins, text/speaker scan, gaze filter, and single-cast fallback", () => {
    const cast = {
      papa: makeMember("papa", "Papa Bear"),
      mama: makeMember("mama", "Mama Bear", ["cast/mama.png"]),
      goldi: makeMember("goldi", "Goldilocks"),
    };

    // Pinned + text mention + gaze-phrase exclusion
    const s1 = makeSlot({
      slot_id: "s1",
      character_profile_ids: ["papa"],
      chunks: ["Papa Bear looking at goldi from the porch", "", "", ""],
    });
    expect(getMissingCastMembersForSlots([s1], cast).map((m) => m.id)).toEqual(["papa"]);

    // Shared interaction pulls goldi too
    const s2 = makeSlot({
      slot_id: "s2",
      chunks: ["Papa Bear standing next to Goldilocks", "", "", ""],
      balloons: [{ id: "b1", speaker: "Mama Bear", text: "Hi!", position: "top_left", coords: null, lock_coords: false, tail_target: null }],
    });
    expect(getMissingCastMembersForSlots([s1, s2], cast).map((m) => m.id)).toEqual([
      "papa",
      "goldi",
    ]);

    // Environment slot is skipped
    const envSlot = makeSlot({
      slot_id: "s3",
      panel_type: "environment",
      character_profile_ids: ["papa"],
      chunks: ["Goldilocks cottage exterior", "", "", "no humans"],
    });
    expect(getMissingCastMembersForSlots([envSlot], cast)).toEqual([]);

    // Single-cast fallback
    const singleCast = { goldi: makeMember("goldi", "Goldilocks") };
    const unpinned = makeSlot({ chunks: ["A girl entering the forest", "", "", ""] });
    expect(getMissingCastMembersForSlots([unpinned], singleCast).map((m) => m.id)).toEqual([
      "goldi",
    ]);

    // Explicit reference skips single-cast fallback
    const withRef = makeSlot({
      chunks: ["A girl entering the forest", "", "", ""],
      reference_images: ["panels/p1_s1.png"],
    });
    expect(getMissingCastMembersForSlots([withRef], singleCast)).toEqual([]);
  });
});
