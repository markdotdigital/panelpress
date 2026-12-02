import type { FontCatalogEntry } from "../types/api";

const STYLE_ELEMENT_ID = "panelpress-bundled-fonts";

export const DEFAULT_BUNDLED_FONTS: FontCatalogEntry[] = [
  {
    id: "comic_neue",
    name: "Comic Neue",
    category: "Comic Dialogue",
    license: "SIL OFL 1.1",
    recommended_roles: ["dialogue", "caption"],
    regular_file: "ComicNeue-Regular.ttf",
    bold_file: "ComicNeue-Bold.ttf",
    regular_url: "/api/fonts/ComicNeue-Regular.ttf",
    bold_url: "/api/fonts/ComicNeue-Bold.ttf",
  },
  {
    id: "comic_relief",
    name: "Comic Relief",
    category: "Comic Book",
    license: "SIL OFL 1.1",
    recommended_roles: ["dialogue", "caption"],
    regular_file: "ComicRelief-Regular.ttf",
    bold_file: "ComicRelief-Bold.ttf",
    regular_url: "/api/fonts/ComicRelief-Regular.ttf",
    bold_url: "/api/fonts/ComicRelief-Bold.ttf",
  },
  {
    id: "bangers",
    name: "Bangers",
    category: "Comic Display",
    license: "SIL OFL 1.1",
    recommended_roles: ["title", "sfx"],
    regular_file: "Bangers-Regular.ttf",
    bold_file: null,
    regular_url: "/api/fonts/Bangers-Regular.ttf",
    bold_url: null,
  },
  {
    id: "luckiest_guy",
    name: "Luckiest Guy",
    category: "Comic SFX",
    license: "Apache-2.0",
    recommended_roles: ["sfx", "title"],
    regular_file: "LuckiestGuy-Regular.ttf",
    bold_file: null,
    regular_url: "/api/fonts/LuckiestGuy-Regular.ttf",
    bold_url: null,
  },
  {
    id: "mouse_memoirs",
    name: "Mouse Memoirs",
    category: "Comic Book",
    license: "SIL OFL 1.1",
    recommended_roles: ["title", "sfx", "dialogue"],
    regular_file: "MouseMemoirs-Regular.ttf",
    bold_file: null,
    regular_url: "/api/fonts/MouseMemoirs-Regular.ttf",
    bold_url: null,
  },
  {
    id: "acme",
    name: "Acme",
    category: "Comic Book",
    license: "SIL OFL 1.1",
    recommended_roles: ["title", "sfx", "dialogue"],
    regular_file: "Acme-Regular.ttf",
    bold_file: null,
    regular_url: "/api/fonts/Acme-Regular.ttf",
    bold_url: null,
  },
  {
    id: "creepster",
    name: "Creepster",
    category: "Horror / SFX",
    license: "SIL OFL 1.1",
    recommended_roles: ["sfx", "title"],
    regular_file: "Creepster-Regular.ttf",
    bold_file: null,
    regular_url: "/api/fonts/Creepster-Regular.ttf",
    bold_url: null,
  },
  {
    id: "bubblegum_sans",
    name: "Bubblegum Sans",
    category: "1930s / Comic Book",
    license: "SIL OFL 1.1",
    recommended_roles: ["dialogue", "title", "sfx"],
    regular_file: "BubblegumSans-Regular.ttf",
    bold_file: null,
    regular_url: "/api/fonts/BubblegumSans-Regular.ttf",
    bold_url: null,
  },
  {
    id: "mystery_quest",
    name: "Mystery Quest",
    category: "1960s / Whimsical",
    license: "SIL OFL 1.1",
    recommended_roles: ["title", "sfx", "dialogue"],
    regular_file: "MysteryQuest-Regular.ttf",
    bold_file: null,
    regular_url: "/api/fonts/MysteryQuest-Regular.ttf",
    bold_url: null,
  },
  {
    id: "walter_turncoat",
    name: "Walter Turncoat",
    category: "Hand-Lettered / Noir",
    license: "Apache-2.0",
    recommended_roles: ["dialogue", "title", "sfx"],
    regular_file: "WalterTurncoat-Regular.ttf",
    bold_file: null,
    regular_url: "/api/fonts/WalterTurncoat-Regular.ttf",
    bold_url: null,
  },
  {
    id: "mclaren",
    name: "McLaren",
    category: "Playful Comic",
    license: "SIL OFL 1.1",
    recommended_roles: ["dialogue", "title"],
    regular_file: "McLaren-Regular.ttf",
    bold_file: null,
    regular_url: "/api/fonts/McLaren-Regular.ttf",
    bold_url: null,
  },
  {
    id: "patrick_hand_sc",
    name: "Patrick Hand SC",
    category: "Handwriting Small Caps",
    license: "SIL OFL 1.1",
    recommended_roles: ["dialogue", "caption", "title"],
    regular_file: "PatrickHandSC-Regular.ttf",
    bold_file: null,
    regular_url: "/api/fonts/PatrickHandSC-Regular.ttf",
    bold_url: null,
  },
  {
    id: "patrick_hand",
    name: "Patrick Hand",
    category: "Handwriting Comic",
    license: "SIL OFL 1.1",
    recommended_roles: ["dialogue", "caption"],
    regular_file: "PatrickHand-Regular.ttf",
    bold_file: null,
    regular_url: "/api/fonts/PatrickHand-Regular.ttf",
    bold_url: null,
  },
  {
    id: "dekko",
    name: "Dekko",
    category: "Comic Handwriting",
    license: "SIL OFL 1.1",
    recommended_roles: ["dialogue", "caption"],
    regular_file: "Dekko-Regular.ttf",
    bold_file: null,
    regular_url: "/api/fonts/Dekko-Regular.ttf",
    bold_url: null,
  },
];

export function fontFamilyToken(fontId: string): string {
  return `PanelPressFont_${fontId.replace(/[^a-zA-Z0-9_]/g, "_")}`;
}

export function cssFontFamilyFor(
  fontId: string | null | undefined,
  fonts: FontCatalogEntry[],
  fallback = "sans-serif"
): string {
  if (!fontId) return fallback;
  const known = fonts.find((f) => f.id === fontId);
  const id = known?.id ?? fontId;
  return `"${fontFamilyToken(id)}", ${fallback}`;
}

export function ensureFontFacesLoaded(fonts: FontCatalogEntry[]): void {
  if (typeof document === "undefined") return;
  const rules: string[] = [];
  for (const font of fonts) {
    const family = fontFamilyToken(font.id);
    if (font.regular_url) {
      rules.push(
        `@font-face{font-family:"${family}";src:url("${font.regular_url}") format("truetype");font-weight:400;font-style:normal;font-display:swap;}`
      );
      if (!font.bold_url) {
        rules.push(
          `@font-face{font-family:"${family}";src:url("${font.regular_url}") format("truetype");font-weight:700;font-style:normal;font-display:swap;}`
        );
      }
    }
    if (font.bold_url) {
      rules.push(
        `@font-face{font-family:"${family}";src:url("${font.bold_url}") format("truetype");font-weight:700;font-style:normal;font-display:swap;}`
      );
    }
  }
  const css = rules.join("\n");
  let styleEl = document.getElementById(STYLE_ELEMENT_ID) as HTMLStyleElement | null;
  if (!styleEl) {
    styleEl = document.createElement("style");
    styleEl.id = STYLE_ELEMENT_ID;
    document.head.appendChild(styleEl);
  }
  if (styleEl.textContent !== css) {
    styleEl.textContent = css;
  }
}
