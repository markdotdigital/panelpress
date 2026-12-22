import { describe, expect, it } from "vitest";
import type { CastMember, LocationProfile, Slot } from "../types/api";
import {
  countMissingCastSheets,
  getMissingCastMembersForSlots,
  memberHasSheet,
  previewSlotReferencePaths,
  resolveSlotCastMembers,
} from "./castRefs";

function makeMember(
  id: string,
  name: string,
  sheets: string[] = [],
  extra: Partial<CastMember> = {}
): CastMember {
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
    ...extra,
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
    character_states: {},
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
  it("detects missing cast sheets including variant_sheets and wardrobe_states", () => {
    const empty = makeMember("papa", "Papa Bear");
    const withSheet = makeMember("mama", "Mama Bear", ["cast/mama.png"]);
    const withVariant = makeMember("baby", "Baby Bear", [], {
      variant_sheets: { winter: ["cast/baby_winter.png"] },
    });
    const withState = makeMember("goldi", "Goldilocks", ["cast/goldi.png"], {
      wardrobe_states: {
        raincoat: {
          id: "raincoat",
          label: "Yellow Raincoat",
          wardrobe: "yellow raincoat",
          accessories: "",
          sheet_notes: "",
          sheet_paths: [],
        },
      },
    });
    expect(memberHasSheet(empty)).toBe(false);
    expect(memberHasSheet(withSheet)).toBe(true);
    expect(memberHasSheet(withVariant)).toBe(true);
    expect(memberHasSheet(withState, "raincoat")).toBe(false);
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

    // Pinned slot returns immediately without text scan
    const s1 = makeSlot({
      slot_id: "s1",
      character_profile_ids: ["papa"],
      chunks: ["Papa Bear standing next to Goldilocks on the porch", "", "", ""],
    });
    expect(getMissingCastMembersForSlots([s1], cast).map((m) => m.id)).toEqual(["papa"]);

    // Shared interaction pulls goldi too when unpinned
    const s2 = makeSlot({
      slot_id: "s2",
      chunks: ["Papa Bear standing next to Goldilocks", "", "", ""],
      balloons: [
        {
          id: "b1",
          speaker: "Mama Bear",
          text: "Hi!",
          position: "top_left",
          coords: null,
          lock_coords: false,
          tail_target: null,
        },
      ],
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

  it("blocks stopword 'the', shared name tokens, prop-only cues, and expanded gaze phrases", () => {
    const cast = {
      theo: makeMember("theo", "Theo the Baker", ["cast/theo.png"]),
      elena: makeMember("elena", "Elena Vance", ["cast/elena.png"]),
      marcus: makeMember("marcus", "Marcus Vance", ["cast/marcus.png"]),
    };

    // Stopword 'the' and 'baker' — 'the' in prompt must NOT pull Theo
    const stopwordSlot = makeSlot({
      chunks: ["Elena sitting at the wooden counter in the dark cafe", "", "", ""],
    });
    expect(resolveSlotCastMembers(stopwordSlot, cast).map((m) => m.id)).toEqual(["elena"]);

    // Shared surname 'Vance' must NOT pull Marcus when only Elena or surname appears
    const surnameSlot = makeSlot({
      chunks: ["Agent Vance checking a wristwatch", "", "", ""],
    });
    expect(resolveSlotCastMembers(surnameSlot, cast)).toEqual([]);

    // Prop-only cue skips scanning completely
    const propSlot = makeSlot({
      chunks: ["Close view of a brass pocket watch on a ledger, no face visible", "", "", ""],
    });
    expect(resolveSlotCastMembers(propSlot, cast)).toEqual([]);

    // Expanded gaze phrases do not pull target
    const gazeSlot = makeSlot({
      chunks: ["Elena glaring at Marcus and nodding at Theo toward marcus", "", "", ""],
    });
    expect(resolveSlotCastMembers(gazeSlot, cast).map((m) => m.id)).toEqual(["elena"]);

    // Pinned character_profile_ids skips text scan even if other names & shared tokens appear
    const pinnedSlot = makeSlot({
      character_profile_ids: ["marcus"],
      chunks: ["Marcus and Elena talking together at the dock", "", "", ""],
    });
    expect(resolveSlotCastMembers(pinnedSlot, cast).map((m) => m.id)).toEqual(["marcus"]);
  });

  it("previews state sheets, single-figure preference over turnaround composites, and missing warnings", () => {
    const cast: Record<string, CastMember> = {
      elena: makeMember("elena", "Elena Vance", ["cast/elena_turnaround_ren_1.png"], {
        variant_sheets: {
          turnaround_views: [
            "cast/elena_front_1.png",
            "cast/elena_side_1.png",
            "cast/elena_back_1.png",
          ],
        },
        wardrobe_states: {
          gala: {
            id: "gala",
            label: "Evening Gala",
            wardrobe: "emerald silk gown",
            accessories: "",
            sheet_notes: "",
            sheet_paths: ["cast/elena_gala_ren_2.png"],
          },
          winter: {
            id: "winter",
            label: "Winter Coat",
            wardrobe: "wool overcoat",
            accessories: "",
            sheet_notes: "",
            sheet_paths: [],
          },
        },
      }),
      theo: makeMember("theo", "Theo Mercer", ["cast/theo_turnaround_ren_1.png"]),
      marcus: makeMember("marcus", "Marcus Vance", []),
    };
    const locations: Record<string, LocationProfile> = {
      observatory: {
        id: "observatory",
        name: "Hilltop Observatory",
        visual_description: "domed glass roof",
        lighting_mood: "moonlight",
        art_style: "",
        sheet_paths: ["locations/observatory.png"],
        notes: "",
      },
    };

    // Prefers turnaround_views[0] over _turnaround_ composite; uses state sheet when bound
    const galaSlot = makeSlot({
      character_profile_ids: ["elena", "theo", "marcus"],
      character_states: { elena: "gala" },
      location_id: "observatory",
    });
    expect(previewSlotReferencePaths(galaSlot, cast, locations)).toEqual([
      {
        kind: "cast",
        path: "cast/elena_gala_ren_2.png",
        label: "Elena Vance",
        profileId: "elena",
        stateId: "gala",
      },
      {
        kind: "cast",
        path: "cast/theo_turnaround_ren_1.png",
        label: "Theo Mercer",
        profileId: "theo",
        isTurnaroundFallback: true,
      },
      {
        kind: "cast",
        path: "",
        label: "Marcus Vance",
        profileId: "marcus",
        missingSheet: true,
      },
      {
        kind: "location",
        path: "locations/observatory.png",
        label: "Location: Hilltop Observatory",
      },
    ]);

    // Default look on elena prefers front view instead of turnaround composite
    const defaultSlot = makeSlot({
      character_profile_ids: ["elena"],
    });
    expect(previewSlotReferencePaths(defaultSlot, cast, locations)).toEqual([
      {
        kind: "cast",
        path: "cast/elena_front_1.png",
        label: "Elena Vance",
        profileId: "elena",
      },
    ]);

    // State without sheet flags missingSheet while falling back to base single-figure view
    const winterSlot = makeSlot({
      character_profile_ids: ["elena"],
      character_states: { elena: "winter" },
    });
    expect(previewSlotReferencePaths(winterSlot, cast, locations)).toEqual([
      {
        kind: "cast",
        path: "cast/elena_front_1.png",
        label: "Elena Vance",
        profileId: "elena",
        stateId: "winter",
        missingSheet: true,
      },
    ]);
  });
});
