import type { CastMember, Slot } from "../types/api";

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

const GAZE_PHRASE_RE =
  /\b(?:looking\s+at|staring\s+at|glancing\s+at|watching|thinking\s+(?:of|about)|hearing|listening\s+to|eyes\s+on|facing)\s+[a-z0-9_-]+\b/g;

function escapeRegex(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/** Return true when `member` has at least one non-empty sheet or variant sheet path. */
export function memberHasSheet(member: CastMember): boolean {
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
 * Resolve cast members depicted across `slots` that have no character sheet yet,
 * mirroring backend `resolve_slot_cast_members`.
 */
export function getMissingCastMembersForSlots(
  slots: Slot[],
  cast: Record<string, CastMember>
): CastMember[] {
  const castList = Object.values(cast);
  if (castList.length === 0 || slots.length === 0) return [];

  const missingOrdered: CastMember[] = [];
  const seenMissingIds = new Set<string>();

  const recordIfMissing = (member: CastMember) => {
    if (!memberHasSheet(member) && !seenMissingIds.has(member.id)) {
      seenMissingIds.add(member.id);
      missingOrdered.push(member);
    }
  };

  for (const slot of slots) {
    if (slot.panel_type === "environment") continue;

    const slotMatched: CastMember[] = [];
    const slotMatchedIds = new Set<string>();
    const addSlotMember = (member: CastMember) => {
      if (!slotMatchedIds.has(member.id)) {
        slotMatchedIds.add(member.id);
        slotMatched.push(member);
      }
    };

    const pinnedTokens = new Set(
      (slot.character_profile_ids ?? [])
        .map((pid) => pid.trim().toLowerCase())
        .filter(Boolean)
    );
    for (const rawPid of slot.character_profile_ids ?? []) {
      const target = rawPid.trim().toLowerCase();
      if (!target) continue;
      for (const member of castList) {
        if (member.id.toLowerCase() === target || member.name.toLowerCase() === target) {
          addSlotMember(member);
          break;
        }
      }
    }

    const dlgSpeakers = (slot.balloons ?? [])
      .filter((b) => String(b.speaker ?? "").trim().toLowerCase() !== "caption")
      .map((b) => String(b.speaker ?? ""));
    const scanText = [...(slot.chunks ?? []).filter(Boolean), ...dlgSpeakers]
      .join(" ")
      .toLowerCase();
    const hasShared = SHARED_SCENE_TOKENS.some((tok) => scanText.includes(tok));
    const effScanText = hasShared ? scanText : scanText.replace(GAZE_PHRASE_RE, " ");

    const scanMatches: Array<{ pos: number; idx: number; member: CastMember }> = [];
    castList.forEach((member, idx) => {
      if (slotMatchedIds.has(member.id) || pinnedTokens.has(member.id.toLowerCase())) {
        return;
      }
      const pname = member.name.trim().toLowerCase();
      const pnameClean = pname.replace(/\([^)]*\)/g, " ").trim();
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
          if (tok.length >= 3) {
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
      addSlotMember(item.member);
    }

    const hasExplicitRefs = (slot.reference_images ?? []).some((r) => Boolean(r && r.trim()));
    if (slotMatched.length === 0 && !hasExplicitRefs && castList.length === 1) {
      addSlotMember(castList[0]);
    }

    for (const member of slotMatched) {
      recordIfMissing(member);
    }
  }

  return missingOrdered;
}
