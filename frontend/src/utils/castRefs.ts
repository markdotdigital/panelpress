import type { CastMember, CastSheetQaReport, LocationProfile, Slot } from "../types/api";

const SHARED_SCENE_TOKENS = [
  "together",
  "both",
  "standing in front of",
  "reaching out",
  "touching",
  "kissing",
  "hugging",
  "holding",
  "embracing",
  "beside",
  "next to",
  "1girl, 1boy",
  "2girls",
  "2boys",
  "couple",
];

const PROP_ONLY_CUES = ["no face visible", "close view of", "no humans"];

const GAZE_PHRASE_RE =
  /\b(?:looking\s+at|staring\s+at|glancing\s+at|gaz(?:e|ing)\s+at|glar(?:e|ing)\s+at|smirk(?:ing)?\s+at|smil(?:e|ing)\s+at|nod(?:ding)?\s+at|watching|thinking\s+(?:of|about)|hearing|listening\s+to|speaking\s+to|talking\s+to|eyes\s+on|facing|toward)\s+[a-z0-9_-]+\b/g;

export const CAST_NAME_STOPWORDS = new Set<string>([
  "the",
  "and",
  "for",
  "with",
  "from",
  "into",
  "onto",
  "over",
  "under",
  "man",
  "woman",
  "boy",
  "girl",
  "person",
  "people",
  "figure",
  "lady",
  "lord",
  "owner",
  "stage",
  "part",
  "free",
  "use",
  "personal",
  "maid",
  "ceo",
  "queen",
  "king",
  "boss",
  "dark",
  "black",
  "white",
  "red",
  "blue",
  "gold",
  "silver",
  "gray",
  "grey",
  "ledger",
  "hero",
  "villain",
  "guard",
  "agent",
  "chief",
  "captain",
  "doctor",
  "prof",
  "professor",
  "brother",
  "sister",
  "father",
  "mother",
  "young",
  "old",
  "tall",
  "short",
  "big",
  "little",
  "new",
  "last",
  "first",
  "one",
  "two",
  "three",
]);

function escapeRegex(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function fileStemLower(rawPath: string): string {
  const base = (rawPath.split("/").pop() ?? "").trim();
  const dot = base.lastIndexOf(".");
  return (dot > 0 ? base.slice(0, dot) : base).toLowerCase();
}

function fileBasename(rawPath: string): string {
  return (rawPath.split("/").pop() ?? rawPath).trim() || rawPath;
}

export function isTurnaroundSheetPath(
  sheetPath: string,
  qaReport?: CastSheetQaReport | null
): boolean {
  if (!sheetPath.trim()) return false;
  if (fileStemLower(sheetPath).includes("_turnaround_")) {
    return true;
  }
  if (qaReport?.effective_layout === "turnaround") {
    const qaPath = (qaReport.sheet_path ?? "").trim().replace(/^\/+/, "");
    if (!qaPath || qaPath === sheetPath.trim().replace(/^\/+/, "")) {
      return true;
    }
  }
  return false;
}

function pickPreferredSheetFromLists(
  sheetPaths: string[] | undefined,
  variantSheets?: Record<string, string[]>,
  qaReport?: CastSheetQaReport | null
): { path: string | null; isTurnaroundFallback: boolean } {
  const primary = (sheetPaths ?? []).map((sp) => sp.trim()).filter(Boolean);
  for (const sp of primary) {
    if (!isTurnaroundSheetPath(sp, qaReport)) {
      return { path: sp, isTurnaroundFallback: false };
    }
  }

  if (variantSheets) {
    const turnaroundViews = (variantSheets.turnaround_views ?? [])
      .map((sp) => sp.trim())
      .filter(Boolean);
    if (turnaroundViews.length > 0 && !isTurnaroundSheetPath(turnaroundViews[0], null)) {
      return { path: turnaroundViews[0], isTurnaroundFallback: false };
    }
    for (const vlist of Object.values(variantSheets)) {
      for (const rawSp of vlist ?? []) {
        const sp = rawSp.trim();
        if (sp && !isTurnaroundSheetPath(sp, null)) {
          return { path: sp, isTurnaroundFallback: false };
        }
      }
    }
  }

  if (primary.length > 0) {
    return { path: primary[0], isTurnaroundFallback: true };
  }

  if (variantSheets) {
    for (const vlist of Object.values(variantSheets)) {
      for (const rawSp of vlist ?? []) {
        const sp = rawSp.trim();
        if (sp) {
          return { path: sp, isTurnaroundFallback: true };
        }
      }
    }
  }

  return { path: null, isTurnaroundFallback: false };
}

/** Return true when `member` (or optional `stateId`) has at least one non-empty sheet path. */
export function memberHasSheet(member: CastMember, stateId?: string): boolean {
  const cleanStateId = stateId?.trim();
  if (cleanStateId && member.wardrobe_states?.[cleanStateId]) {
    return (member.wardrobe_states[cleanStateId].sheet_paths ?? []).some((sp) =>
      Boolean(sp && sp.trim())
    );
  }
  if ((member.sheet_paths ?? []).some((sp) => Boolean(sp && sp.trim()))) {
    return true;
  }
  for (const vlist of Object.values(member.variant_sheets ?? {})) {
    if ((vlist ?? []).some((sp) => Boolean(sp && sp.trim()))) {
      return true;
    }
  }
  return false;
}

/** Count cast members in `cast` that have no character sheet yet. */
export function countMissingCastSheets(cast: Record<string, CastMember>): number {
  return Object.values(cast).filter((member) => !memberHasSheet(member)).length;
}

/**
 * Resolve ordered `CastMember`s depicted in `slot`, mirroring backend `resolve_slot_cast_members`.
 */
export function resolveSlotCastMembers(
  slot: Slot,
  cast: Record<string, CastMember>,
  options?: { hasExplicitRefs?: boolean }
): CastMember[] {
  if (slot.panel_type === "environment") {
    return [];
  }

  const castList = Object.values(cast);
  if (castList.length === 0) {
    return [];
  }

  const matched: CastMember[] = [];
  const matchedIds = new Set<string>();
  const addMember = (member: CastMember) => {
    if (!matchedIds.has(member.id)) {
      matchedIds.add(member.id);
      matched.push(member);
    }
  };

  // 1. Pinned character_profile_ids (authoritative — never merge loose text scan)
  const pinnedIds = (slot.character_profile_ids ?? [])
    .map((pid) => pid.trim())
    .filter(Boolean);
  if (pinnedIds.length > 0) {
    for (const rawPid of pinnedIds) {
      const target = rawPid.toLowerCase();
      for (const member of castList) {
        if (member.id.toLowerCase() === target || member.name.toLowerCase() === target) {
          addMember(member);
          break;
        }
      }
    }
    return matched;
  }

  // 2. Text & speaker mention scan for unpinned slots
  const dlgSpeakers = (slot.balloons ?? [])
    .filter((b) => String(b.speaker ?? "").trim().toLowerCase() !== "caption")
    .map((b) => String(b.speaker ?? ""));
  const scanText = [...(slot.chunks ?? []).filter(Boolean), ...dlgSpeakers]
    .join(" ")
    .toLowerCase();

  if (PROP_ONLY_CUES.some((cue) => scanText.includes(cue))) {
    return [];
  }

  const tokenMemberCounts = new Map<string, number>();
  const cleanedNames = new Map<string, string>();
  for (const member of castList) {
    const pname = member.name.trim().toLowerCase();
    const pnameClean = pname.replace(/\([^)]*\)/g, " ").trim();
    cleanedNames.set(member.id, pnameClean);
    const seenTokens = new Set(
      pnameClean.split(/[^a-z0-9]+/).filter((tok) => tok.length >= 4)
    );
    for (const tok of seenTokens) {
      tokenMemberCounts.set(tok, (tokenMemberCounts.get(tok) ?? 0) + 1);
    }
  }
  const sharedTokens = new Set<string>();
  for (const [tok, cnt] of tokenMemberCounts.entries()) {
    if (cnt >= 2) {
      sharedTokens.add(tok);
    }
  }

  const hasShared = SHARED_SCENE_TOKENS.some((tok) => scanText.includes(tok));
  const effScanText = hasShared ? scanText : scanText.replace(GAZE_PHRASE_RE, " ");

  const scanMatches: Array<{ pos: number; idx: number; member: CastMember }> = [];
  castList.forEach((member, idx) => {
    const pnameClean = cleanedNames.get(member.id) ?? "";
    let matchPos: number | null = null;

    const idMatch = new RegExp(`\\b${escapeRegex(member.id.toLowerCase())}\\b`).exec(
      effScanText
    );
    if (idMatch) {
      matchPos = idMatch.index;
    }
    if (matchPos === null && pnameClean) {
      const pnMatch = new RegExp(`\\b${escapeRegex(pnameClean)}\\b`).exec(effScanText);
      if (pnMatch) {
        matchPos = pnMatch.index;
      }
    }
    if (matchPos === null && pnameClean) {
      for (const tok of pnameClean.split(/[^a-z0-9]+/)) {
        if (
          tok.length >= 4 &&
          !CAST_NAME_STOPWORDS.has(tok) &&
          !sharedTokens.has(tok)
        ) {
          const tokMatch = new RegExp(`\\b${escapeRegex(tok)}\\b`).exec(effScanText);
          if (tokMatch) {
            matchPos = tokMatch.index;
            break;
          }
        }
      }
    }
    if (matchPos !== null) {
      scanMatches.push({ pos: matchPos, idx, member });
    }
  });

  scanMatches.sort((a, b) => a.pos - b.pos || a.idx - b.idx);
  for (const item of scanMatches) {
    addMember(item.member);
  }

  // 3. Single-cast fallback
  const hasExplicitRefs =
    options?.hasExplicitRefs ??
    (slot.reference_images ?? []).some((r) => Boolean(r && r.trim()));
  if (matched.length === 0 && !hasExplicitRefs && castList.length === 1) {
    addMember(castList[0]);
  }

  return matched;
}

/**
 * Resolve cast members depicted across `slots` that have no character sheet yet,
 * mirroring backend `find_missing_cast_sheets_for_slot`.
 */
export function getMissingCastMembersForSlots(
  slots: Slot[],
  cast: Record<string, CastMember>
): CastMember[] {
  const castList = Object.values(cast);
  if (castList.length === 0 || slots.length === 0) return [];

  const missingOrdered: CastMember[] = [];
  const seenMissingIds = new Set<string>();

  for (const slot of slots) {
    const hasExplicitRefs = (slot.reference_images ?? []).some((r) =>
      Boolean(r && r.trim())
    );
    for (const member of resolveSlotCastMembers(slot, cast, { hasExplicitRefs })) {
      const stateId = slot.character_states?.[member.id];
      if (!memberHasSheet(member, stateId) && !seenMissingIds.has(member.id)) {
        seenMissingIds.add(member.id);
        missingOrdered.push(member);
      }
    }
  }

  return missingOrdered;
}

export interface SlotReferencePreviewItem {
  kind: "explicit" | "cast" | "location";
  path: string;
  label: string;
  profileId?: string;
  stateId?: string;
  missingSheet?: boolean;
  isTurnaroundFallback?: boolean;
}

/**
 * Preview exact visual references that will be passed for `slot`, mirroring backend
 * `resolve_slot_reference_images` priority and turnaround fallback detection.
 */
export function previewSlotReferencePaths(
  slot: Slot,
  cast: Record<string, CastMember>,
  locations?: Record<string, LocationProfile>
): SlotReferencePreviewItem[] {
  const items: SlotReferencePreviewItem[] = [];
  const seenPaths = new Set<string>();
  const representedMemberIds = new Set<string>();

  const sheetPathToMember = new Map<string, CastMember>();
  for (const member of Object.values(cast)) {
    for (const sp of member.sheet_paths ?? []) {
      if (sp?.trim()) sheetPathToMember.set(sp.trim(), member);
    }
    for (const vlist of Object.values(member.variant_sheets ?? {})) {
      for (const sp of vlist ?? []) {
        if (sp?.trim()) sheetPathToMember.set(sp.trim(), member);
      }
    }
    for (const st of Object.values(member.wardrobe_states ?? {})) {
      for (const sp of st.sheet_paths ?? []) {
        if (sp?.trim()) sheetPathToMember.set(sp.trim(), member);
      }
    }
  }

  // 1. Explicit slot reference images
  for (const rawRef of slot.reference_images ?? []) {
    const cleanRef = (rawRef ?? "").trim();
    if (!cleanRef || seenPaths.has(cleanRef)) continue;
    seenPaths.add(cleanRef);

    let owner = sheetPathToMember.get(cleanRef);
    if (!owner) {
      const stem = fileStemLower(cleanRef);
      for (const member of Object.values(cast)) {
        const mid = member.id.toLowerCase();
        const matchesStateStem = Object.keys(member.wardrobe_states ?? {}).some((stId) =>
          stem.startsWith(`${mid}_${stId.toLowerCase()}_`)
        );
        if (
          stem.startsWith(`${mid}_sheet_`) ||
          stem.startsWith(`${mid}_turnaround_`) ||
          matchesStateStem
        ) {
          owner = member;
          break;
        }
      }
    }

    if (owner) {
      representedMemberIds.add(owner.id);
      const isTurnaround = isTurnaroundSheetPath(cleanRef, owner.latest_sheet_qa);
      items.push({
        kind: "explicit",
        path: cleanRef,
        label: owner.name,
        profileId: owner.id,
        ...(isTurnaround ? { isTurnaroundFallback: true } : {}),
      });
    } else {
      items.push({
        kind: "explicit",
        path: cleanRef,
        label: fileBasename(cleanRef),
      });
    }
  }

  const locObj =
    slot.location_id && locations ? locations[slot.location_id] : undefined;
  const locPath =
    (locObj?.sheet_paths ?? []).map((sp) => sp.trim()).find(Boolean) ?? null;

  if (slot.panel_type === "environment") {
    if (locObj && locPath && !seenPaths.has(locPath)) {
      seenPaths.add(locPath);
      items.push({
        kind: "location",
        path: locPath,
        label: `Location: ${locObj.name}`,
      });
    }
    return items;
  }

  // 2. Resolved cast sheets (state-aware + non-turnaround preference)
  const resolvedMembers = resolveSlotCastMembers(slot, cast, {
    hasExplicitRefs: items.length > 0,
  });
  for (const member of resolvedMembers) {
    if (representedMemberIds.has(member.id)) continue;
    const rawStateId = slot.character_states?.[member.id]?.trim();
    const stateObj = rawStateId ? member.wardrobe_states?.[rawStateId] : undefined;

    let picked: { path: string | null; isTurnaroundFallback: boolean } = {
      path: null,
      isTurnaroundFallback: false,
    };
    let stateMissing = false;

    if (stateObj) {
      picked = pickPreferredSheetFromLists(
        stateObj.sheet_paths,
        undefined,
        stateObj.latest_sheet_qa
      );
      if (!picked.path) {
        stateMissing = true;
        picked = pickPreferredSheetFromLists(
          member.sheet_paths,
          member.variant_sheets,
          member.latest_sheet_qa
        );
      }
    } else {
      picked = pickPreferredSheetFromLists(
        member.sheet_paths,
        member.variant_sheets,
        member.latest_sheet_qa
      );
    }

    if (picked.path) {
      if (!seenPaths.has(picked.path)) {
        seenPaths.add(picked.path);
        items.push({
          kind: "cast",
          path: picked.path,
          label: member.name,
          profileId: member.id,
          ...(rawStateId ? { stateId: rawStateId } : {}),
          ...(stateMissing ? { missingSheet: true } : {}),
          ...(picked.isTurnaroundFallback ? { isTurnaroundFallback: true } : {}),
        });
      }
    } else {
      items.push({
        kind: "cast",
        path: "",
        label: member.name,
        profileId: member.id,
        ...(rawStateId ? { stateId: rawStateId } : {}),
        missingSheet: true,
      });
    }
  }

  // 3. Location plate preview
  if (locObj && locPath && !seenPaths.has(locPath)) {
    seenPaths.add(locPath);
    items.push({
      kind: "location",
      path: locPath,
      label: `Location: ${locObj.name}`,
    });
  }

  return items;
}
