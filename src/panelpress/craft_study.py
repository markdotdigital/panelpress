"""Reusable clean-room comic craft analyzer (`analyze_page_cv`, VLM critique, distillation).

Extracts purely abstract, transferable visual-grammar statistics (panel layout
geometry, aspect-ratio rhythm, tonal/color scripts, depth layering, lighting,
negative-space lettering, and dialogue pacing) from local `.cbz` or `.pdf`
volumes without storing copyrighted artwork, dialogue, or trademarked titles.
"""

from __future__ import annotations

import base64
import io
import json
import math
import re
import ssl
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from PIL import Image, ImageOps

from panelpress.adapters.writer import strip_llm_thinking

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

CRAFT_VLM_SYSTEM_PROMPT = (
    "You are a comic cinematography and visual-storytelling analyst. "
    "Examine this comic page strictly as an abstract craft specimen. "
    "DO NOT name characters, comic series, creators, publishers, or story plot. "
    "DO NOT quote or transcribe dialogue words. "
    "Return ONLY valid minified JSON with these exact keys:\n"
    "{"
    '"page_archetype":"splash|widescreen_tiers|asymmetric_grid|tight_grid|vertical_drop|dialogue_duel|quiet_decompression|action_cascade|inset_reveal|cover_or_other",'
    '"panel_count_visual":int,'
    '"camera_techniques":["..."],'
    '"depth_layering":"concise description of foreground/midground/background staging",'
    '"lighting_and_color_script":"concise description of shadow spotting, color temperature, saturation strategy",'
    '"negative_space_lettering":"how balloons/captions use quiet zones or avoid focal faces",'
    '"dialogue_craft":"silent_beat|minimal_subtext|counterpoint_caption|rapid_banter|monologue_sparse|mixed",'
    '"avg_words_per_balloon_est":int,'
    '"transition_type":"moment_to_moment|action_to_action|subject_to_subject|scene_to_scene|aspect_to_aspect|non_sequitur|single_frame",'
    '"transferable_principles":["1-2 crisp abstract visual-storytelling rules"]'
    "}"
)


def _natural_sort_key(name: str) -> list[Any]:
    parts = re.split(r"(\d+)", name.lower())
    return [int(p) if p.isdigit() else p for p in parts]


def list_cbz_image_entries(cbz_path: Path, *, skip_front: int = 0, skip_back: int = 0) -> list[str]:
    """Return naturally sorted image entry names inside a `.cbz` archive."""
    with zipfile.ZipFile(cbz_path, "r") as zf:
        names = [
            n
            for n in zf.namelist()
            if not n.endswith("/")
            and not Path(n).name.startswith(".")
            and "__MACOSX" not in n
            and Path(n).suffix.lower() in _IMAGE_EXTS
        ]
    names.sort(key=_natural_sort_key)
    if skip_front or skip_back:
        end = len(names) - skip_back if skip_back > 0 else len(names)
        if end > skip_front:
            names = names[skip_front:end]
    return names


def load_cbz_page_image(cbz_path: Path, entry_name: str) -> Image.Image:
    """Decode one page from a `.cbz` archive as RGB PIL Image."""
    with zipfile.ZipFile(cbz_path, "r") as zf:
        raw = zf.read(entry_name)
    with Image.open(io.BytesIO(raw)) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def render_pdf_sample_pages(
    pdf_path: Path,
    page_numbers: list[int],
    *,
    dpi: int = 96,
) -> list[tuple[int, Image.Image]]:
    """Rasterize specific 1-based PDF pages using `pdftoppm` into RGB PIL Images."""
    out: list[tuple[int, Image.Image]] = []
    with tempfile.TemporaryDirectory(prefix="panelpress_pdf_") as tmpdir:
        tmp = Path(tmpdir)
        for pno in page_numbers:
            prefix = tmp / f"pg_{pno}"
            proc = subprocess.run(
                [
                    "pdftoppm",
                    "-png",
                    "-r",
                    str(dpi),
                    "-f",
                    str(pno),
                    "-l",
                    str(pno),
                    "-singlefile",
                    str(pdf_path),
                    str(prefix),
                ],
                capture_output=True,
                text=True,
                timeout=45,
                check=False,
            )
            png_path = Path(f"{prefix}.png")
            if proc.returncode == 0 and png_path.is_file():
                with Image.open(png_path) as im:
                    out.append((pno, im.convert("RGB")))
    return out


def get_pdf_page_count(pdf_path: Path) -> int:
    """Return page count of a PDF using `pdfinfo` if available, else 0."""
    try:
        proc = subprocess.run(
            ["pdfinfo", str(pdf_path)],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode == 0:
            m = re.search(r"^Pages:\s*(\d+)", proc.stdout, re.MULTILINE)
            if m:
                return int(m.group(1))
    except Exception:
        return 0
    return 0


def _detect_gutter_color(gray: np.ndarray) -> str:
    """Infer whether page borders/gutters are light (paper) or dark (black bleed/noir)."""
    h, w = gray.shape
    band_y = max(2, int(h * 0.02))
    band_x = max(2, int(w * 0.02))
    border = np.concatenate(
        [
            gray[:band_y, :].ravel(),
            gray[h - band_y :, :].ravel(),
            gray[:, :band_x].ravel(),
            gray[:, w - band_x :].ravel(),
        ]
    )
    med = float(np.median(border))
    return "light" if med >= 180.0 else "dark" if med <= 55.0 else "mixed"


def _estimate_panel_bboxes(gray: np.ndarray) -> tuple[list[list[float]], bool, str]:
    """Detect candidate comic panels using light/dark gutter thresholding & connected components."""
    h, w = gray.shape
    gutter_tone = _detect_gutter_color(gray)
    # Use a gentle blur to suppress halftone noise while preserving clean gutters
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)

    def _run_mask(fg_mask: np.ndarray) -> list[tuple[int, int, int, int, int]]:
        # Close tiny breaks inside artwork, keep gutters open
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        closed = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
        num_labels, _labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=4)
        page_area = float(h * w)
        min_area = page_area * 0.025
        min_dim_w = w * 0.12
        min_dim_h = h * 0.08
        boxes: list[tuple[int, int, int, int, int]] = []
        for idx in range(1, num_labels):
            x, y, bw, bh, area = (
                int(stats[idx, cv2.CC_STAT_LEFT]),
                int(stats[idx, cv2.CC_STAT_TOP]),
                int(stats[idx, cv2.CC_STAT_WIDTH]),
                int(stats[idx, cv2.CC_STAT_HEIGHT]),
                int(stats[idx, cv2.CC_STAT_AREA]),
            )
            if area < min_area or bw < min_dim_w or bh < min_dim_h:
                continue
            # Exclude tiny outer frame artifacts covering 99.5% only if multiple subpanels exist
            boxes.append((x, y, bw, bh, area))
        return boxes

    light_fg = (blurred < 236).astype(np.uint8) * 255
    dark_fg = (blurred > 16).astype(np.uint8) * 255
    light_boxes = _run_mask(light_fg)
    dark_boxes = _run_mask(dark_fg)

    # Prefer gutter polarity that cleanly splits into 2..12 panels
    def _score(boxes: list[tuple[int, int, int, int, int]], matches_border: bool) -> tuple[int, float]:
        cnt = len(boxes)
        if 2 <= cnt <= 12:
            return (3 if matches_border else 2, float(cnt))
        if cnt == 1:
            return (1 if matches_border else 0, 1.0)
        return (0, -abs(cnt - 5))

    sc_light = _score(light_boxes, gutter_tone == "light")
    sc_dark = _score(dark_boxes, gutter_tone == "dark")
    chosen = light_boxes if sc_light >= sc_dark else dark_boxes
    chosen_tone = "light" if sc_light >= sc_dark else "dark"

    # Sort reading order (top-to-bottom bands, left-to-right)
    chosen.sort(key=lambda b: (round(b[1] / max(1, h * 0.14)), b[0]))

    # Detect full-bleed pages: non-uniform edge bands OR single panel hugging all 4 edges
    page_area = float(h * w)
    edge_px = max(3, int(min(h, w) * 0.01))
    edges = [
        gray[:edge_px, :],
        gray[h - edge_px :, :],
        gray[:, :edge_px],
        gray[:, w - edge_px :],
    ]
    border_std = float(np.mean([np.std(e) for e in edges]))
    all_edges_std = float(np.std(np.concatenate([e.ravel() for e in edges])))
    is_full_bleed = (
        len(chosen) == 1
        and (chosen[0][2] * chosen[0][3]) / page_area >= 0.88
        and max(border_std, all_edges_std) > 10.0
    )

    # Cap at 16 panels to suppress noisy scans
    if len(chosen) > 16:
        chosen = sorted(chosen, key=lambda b: b[4], reverse=True)[:12]
        chosen.sort(key=lambda b: (round(b[1] / max(1, h * 0.14)), b[0]))

    # Fallback: if 0 panels detected, treat entire page as 1 full-bleed splash
    if not chosen:
        return ([[0.0, 0.0, 1.0, 1.0]], True, "mixed")

    norm_boxes = [
        [
            round(x / float(w), 4),
            round(y / float(h), 4),
            round((x + bw) / float(w), 4),
            round((y + bh) / float(h), 4),
        ]
        for x, y, bw, bh, _ in chosen
    ]
    return (norm_boxes, is_full_bleed, chosen_tone)


def analyze_page_cv(img: Image.Image) -> dict[str, Any]:
    """Compute quantitative layout, composition, and tonal/color-script metrics for one comic page."""
    rgb = img.convert("RGB")
    orig_w, orig_h = rgb.size
    max_side = 512
    scale = min(1.0, max_side / float(max(orig_w, orig_h, 1)))
    if scale < 1.0:
        work = rgb.resize((max(16, int(orig_w * scale)), max(16, int(orig_h * scale))), Image.Resampling.BILINEAR)
    else:
        work = rgb

    arr = np.asarray(work, dtype=np.uint8)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)

    bboxes, is_full_bleed, gutter_tone = _estimate_panel_bboxes(gray)
    aspect_ratios: list[float] = []
    areas: list[float] = []
    page_ar = orig_w / float(max(orig_h, 1))
    is_double_spread = page_ar >= 1.25

    for x0, y0, x1, y1 in bboxes:
        pw = max(1e-4, (x1 - x0) * page_ar)
        ph = max(1e-4, (y1 - y0))
        aspect_ratios.append(round(pw / ph, 3))
        areas.append(round((x1 - x0) * (y1 - y0), 4))

    dominant_area = max(areas) if areas else 0.0
    panel_count = len(bboxes)
    is_splash = panel_count == 1 or dominant_area >= 0.50
    has_widescreen = any(ar >= 1.85 for ar in aspect_ratios)
    has_tall_vertical = any(ar <= 0.62 for ar in aspect_ratios)

    # Tonal & color-script metrics
    black_ink_ratio = float(np.mean(gray < 28))
    paper_white_ratio = float(np.mean(gray > 235))
    luma_std = float(np.std(gray) / 255.0)

    sat = hsv[:, :, 1].astype(np.float32) / 255.0
    hue = hsv[:, :, 0].astype(np.float32) * 2.0  # 0..360 deg
    val = hsv[:, :, 2].astype(np.float32) / 255.0
    sat_median = float(np.median(sat))
    sat_p90 = float(np.percentile(sat, 90))
    is_monochrome = sat_p90 < 0.14

    if is_monochrome:
        color_scheme = "monochrome"
        dominant_hue_bins = 0
        warm_cool_balance = 0.0
    else:
        chroma_mask = (sat >= 0.18) & (val >= 0.15) & (val <= 0.96)
        if int(np.sum(chroma_mask)) < 25:
            color_scheme = "near_monochrome"
            dominant_hue_bins = 1
            warm_cool_balance = 0.0
        else:
            hues = hue[chroma_mask]
            # 12 hue bins (30 deg each)
            hist, _ = np.histogram(hues, bins=12, range=(0.0, 360.0))
            frac = hist / float(np.sum(hist))
            significant = [i for i, f in enumerate(frac) if f >= 0.12]
            dominant_hue_bins = len(significant)
            if dominant_hue_bins <= 1:
                color_scheme = "single_hue_wash"
            elif dominant_hue_bins == 2:
                d = abs(significant[0] - significant[1])
                circ = min(d, 12 - d)
                color_scheme = "complementary" if circ >= 4 else "duotone_analogous"
            elif dominant_hue_bins == 3:
                color_scheme = "triadic"
            else:
                color_scheme = "polychromatic"
            warm_mask = (hues < 70.0) | (hues >= 305.0)
            cool_mask = (hues >= 150.0) & (hues < 275.0)
            warm_cool_balance = float((np.sum(warm_mask) - np.sum(cool_mask)) / float(len(hues)))

    # Edge density (useful proxy for linework busyness vs airy breathing space)
    edges = cv2.Canny(gray, 80, 180)
    edge_density = float(np.mean(edges > 0))

    return {
        "orig_size": [orig_w, orig_h],
        "page_aspect_ratio": round(page_ar, 3),
        "is_double_spread": is_double_spread,
        "panel_count": panel_count,
        "panel_bboxes": bboxes,
        "panel_aspect_ratios": aspect_ratios,
        "dominant_panel_area_ratio": round(dominant_area, 4),
        "is_splash": is_splash,
        "is_full_bleed": is_full_bleed,
        "gutter_tone": gutter_tone,
        "has_widescreen_panel": has_widescreen,
        "has_tall_vertical_panel": has_tall_vertical,
        "black_ink_ratio": round(black_ink_ratio, 4),
        "paper_white_ratio": round(paper_white_ratio, 4),
        "luma_std": round(luma_std, 4),
        "sat_median": round(sat_median, 4),
        "sat_p90": round(sat_p90, 4),
        "is_monochrome": is_monochrome,
        "color_scheme": color_scheme,
        "dominant_hue_bins": dominant_hue_bins,
        "warm_cool_balance": round(warm_cool_balance, 4),
        "edge_density": round(edge_density, 4),
    }


def compute_volume_rhythm(page_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize page-to-page pacing rhythm across one volume's ordered interior pages."""
    if not page_metrics:
        return {"pages": 0}
    counts = [int(p.get("panel_count", 0)) for p in page_metrics]
    n = len(page_metrics)
    deltas = [abs(counts[i] - counts[i - 1]) for i in range(1, n)]
    big_shifts = sum(1 for d in deltas if d >= 2)
    return {
        "pages": n,
        "avg_panels_per_page": round(sum(counts) / float(n), 2),
        "splash_pct": round(100.0 * sum(1 for p in page_metrics if p.get("is_splash")) / float(n), 1),
        "full_bleed_pct": round(100.0 * sum(1 for p in page_metrics if p.get("is_full_bleed")) / float(n), 1),
        "widescreen_page_pct": round(
            100.0 * sum(1 for p in page_metrics if p.get("has_widescreen_panel")) / float(n), 1
        ),
        "tall_vertical_page_pct": round(
            100.0 * sum(1 for p in page_metrics if p.get("has_tall_vertical_panel")) / float(n), 1
        ),
        "monochrome_pct": round(
            100.0 * sum(1 for p in page_metrics if p.get("is_monochrome")) / float(n), 1
        ),
        "density_shift_ge2_pct": round(
            100.0 * big_shifts / float(len(deltas)), 1
        ) if deltas else 0.0,
        "avg_black_ink_ratio": round(
            sum(float(p.get("black_ink_ratio", 0.0)) for p in page_metrics) / float(n), 4
        ),
        "avg_dominant_panel_ratio": round(
            sum(float(p.get("dominant_panel_area_ratio", 0.0)) for p in page_metrics) / float(n), 4
        ),
        "color_schemes": dict(Counter(str(p.get("color_scheme", "unknown")) for p in page_metrics)),
    }


def select_stratified_sample_indices(
    page_metrics: list[dict[str, Any]],
    *,
    max_samples: int = 10,
) -> list[int]:
    """Select diverse high-signal pages (splash, widescreen, dense, noir, saturated, quiet)."""
    if not page_metrics or max_samples <= 0:
        return []
    n = len(page_metrics)
    if n <= max_samples:
        return list(range(n))

    picked: list[int] = []
    seen: set[int] = set()

    def _pick_best(candidates: list[int], key_fn: Any) -> None:
        avail = [i for i in candidates if i not in seen]
        if not avail or len(picked) >= max_samples:
            return
        best = max(avail, key=key_fn)
        seen.add(best)
        picked.append(best)

    all_idx = list(range(n))
    # 1. Most iconic splash / full-bleed
    _pick_best(all_idx, lambda i: (page_metrics[i]["is_splash"], page_metrics[i]["dominant_panel_area_ratio"]))
    # 2. Strongest widescreen cinema page
    _pick_best(
        all_idx,
        lambda i: (page_metrics[i]["has_widescreen_panel"], max(page_metrics[i]["panel_aspect_ratios"] or [0.0])),
    )
    # 3. Densest dramatic grid (5-9 panels)
    _pick_best(
        all_idx,
        lambda i: (5 <= page_metrics[i]["panel_count"] <= 9, page_metrics[i]["panel_count"]),
    )
    # 4. Highest shadow-spotting / chiaroscuro contrast
    _pick_best(all_idx, lambda i: page_metrics[i]["black_ink_ratio"] * page_metrics[i]["luma_std"])
    # 5. Most saturated / expressive color-script page
    _pick_best(all_idx, lambda i: (not page_metrics[i]["is_monochrome"], page_metrics[i]["sat_p90"]))
    # 6. Quietest / highest negative-space breather page
    _pick_best(all_idx, lambda i: (1.0 - page_metrics[i]["edge_density"]) + page_metrics[i]["paper_white_ratio"] * 0.4)
    # 7. Tall vertical drop / dynamic portrait
    _pick_best(
        all_idx,
        lambda i: (page_metrics[i]["has_tall_vertical_panel"], -min(page_metrics[i]["panel_aspect_ratios"] or [1.0])),
    )
    # 8. Fill remaining evenly across the volume arc
    if len(picked) < max_samples:
        step = n / float(max_samples - len(picked) + 1)
        for k in range(1, max_samples - len(picked) + 1):
            idx = min(n - 1, int(round(k * step)))
            if idx not in seen:
                seen.add(idx)
                picked.append(idx)
    for i in range(n):
        if len(picked) >= max_samples:
            break
        if i not in seen:
            seen.add(i)
            picked.append(i)
    return sorted(picked)


def _extract_craft_json(raw_text: str) -> dict[str, Any]:
    stripped = strip_llm_thinking(raw_text or "")
    cleaned = (stripped[0] if isinstance(stripped, tuple) else str(stripped)).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"No JSON object found in VLM response: {cleaned[:200]!r}")
    parsed = json.loads(cleaned[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("VLM craft JSON must be an object")
    return parsed


def analyze_page_vlm(
    img: Image.Image,
    *,
    endpoint: str,
    model: str,
    api_key: str | None = None,
    timeout: float = 60.0,
    max_retries: int = 2,
    max_edge: int = 960,
    insecure_tls: bool = False,
) -> dict[str, Any]:
    """Call an OpenAI-compatible VLM endpoint to extract abstract comic craft metadata."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    if max(w, h) > max_edge:
        scale = max_edge / float(max(w, h))
        rgb = rgb.resize((max(32, int(w * scale)), max(32, int(h * scale))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=82, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    base = endpoint.rstrip("/")
    if not base.endswith("/chat/completions"):
        if base.endswith("/v1"):
            url = f"{base}/chat/completions"
        else:
            url = f"{base}/v1/chat/completions"
    else:
        url = base

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": CRAFT_VLM_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Analyze the comic craft of this page as abstract JSON only.",
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                    },
                ],
            },
        ],
        "temperature": 0.2,
        "max_tokens": 700,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    ctx = ssl._create_unverified_context() if (insecure_tls and url.startswith("https://")) else None

    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            content = body["choices"][0]["message"]["content"]
            return _extract_craft_json(content)
        except Exception as exc:
            last_err = exc
            if attempt < max_retries:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"VLM craft analysis failed after {max_retries + 1} attempts: {last_err}")


def distill_study_results(
    cv_jsonl: Path,
    vlm_jsonl: Path | None = None,
    *,
    out_summary_json: Path | None = None,
    out_yaml: Path | None = None,
) -> dict[str, Any]:
    """Aggregate Stage 1 CV and Stage 2 VLM JSONL checkpoints into clean-room statistics."""
    cv_rows: list[dict[str, Any]] = []
    if cv_jsonl.is_file():
        for line in cv_jsonl.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                cv_rows.append(json.loads(line))

    vlm_rows: list[dict[str, Any]] = []
    if vlm_jsonl is not None and vlm_jsonl.is_file():
        for line in vlm_jsonl.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                vlm_rows.append(json.loads(line))

    by_tradition: dict[str, list[dict[str, Any]]] = {}
    for row in cv_rows:
        trad = str(row.get("tradition") or "general")
        by_tradition.setdefault(trad, []).append(row)

    n_cv = len(cv_rows)
    panel_counts = Counter(int(r.get("panel_count", 0)) for r in cv_rows)
    color_schemes = Counter(str(r.get("color_scheme", "unknown")) for r in cv_rows)
    summary: dict[str, Any] = {
        "total_pages_cv": n_cv,
        "total_pages_vlm": len(vlm_rows),
        "total_volumes": len({str(r.get("volume_id", "")) for r in cv_rows if r.get("volume_id")}),
        "overall": compute_volume_rhythm(cv_rows) if n_cv else {"pages": 0},
        "panel_count_distribution": {str(k): v for k, v in sorted(panel_counts.items())},
        "color_scheme_distribution": dict(color_schemes.most_common()),
        "by_tradition": {k: compute_volume_rhythm(v) for k, v in sorted(by_tradition.items())},
    }

    if vlm_rows:
        archetypes = Counter(str(r.get("craft", {}).get("page_archetype") or "unknown") for r in vlm_rows)
        dialogue_modes = Counter(str(r.get("craft", {}).get("dialogue_craft") or "unknown") for r in vlm_rows)
        transitions = Counter(str(r.get("craft", {}).get("transition_type") or "unknown") for r in vlm_rows)
        techniques: Counter[str] = Counter()
        words_ests: list[int] = []
        principles: list[str] = []
        for r in vlm_rows:
            craft = r.get("craft") or {}
            for tech in craft.get("camera_techniques") or []:
                if isinstance(tech, str) and tech.strip():
                    techniques[tech.strip().lower()[:64]] += 1
            w_est = craft.get("avg_words_per_balloon_est")
            if isinstance(w_est, (int, float)) and 0 <= w_est <= 80:
                words_ests.append(int(w_est))
            for pr in craft.get("transferable_principles") or []:
                if isinstance(pr, str) and pr.strip():
                    principles.append(pr.strip())
        summary["vlm_summary"] = {
            "page_archetypes": dict(archetypes.most_common(15)),
            "dialogue_craft_modes": dict(dialogue_modes.most_common(10)),
            "transition_types": dict(transitions.most_common(10)),
            "top_camera_techniques": dict(techniques.most_common(25)),
            "avg_words_per_balloon_est": round(sum(words_ests) / float(len(words_ests)), 1) if words_ests else 0.0,
            "median_words_per_balloon_est": float(np.median(words_ests)) if words_ests else 0.0,
            "sample_principles_count": len(principles),
        }

    if out_summary_json is not None:
        out_summary_json.parent.mkdir(parents=True, exist_ok=True)
        out_summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if out_yaml is not None:
        learned = {
            "schema_version": 1,
            "source": "local_library_study",
            "empirical_stats": summary,
        }
        out_yaml.parent.mkdir(parents=True, exist_ok=True)
        out_yaml.write_text(yaml.safe_dump(learned, sort_keys=False), encoding="utf-8")

    return summary


def study_local_volume(
    volume_path: Path,
    *,
    volume_id: str | None = None,
    tradition: str = "general",
    cv_jsonl: Path,
    vlm_jsonl: Path | None = None,
    endpoint: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    max_vlm_samples: int = 10,
    skip_front: int = 4,
    skip_back: int = 4,
    insecure_tls: bool = False,
) -> dict[str, Any]:
    """Run Stage 1 CV (all interior pages) + optional Stage 2 VLM on one `.cbz` or `.pdf` volume."""
    vid = volume_id or volume_path.stem
    cv_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if vlm_jsonl is not None:
        vlm_jsonl.parent.mkdir(parents=True, exist_ok=True)

    existing_cv: set[tuple[str, int]] = set()
    if cv_jsonl.is_file():
        for line in cv_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                existing_cv.add((str(row.get("volume_id", "")), int(row.get("page_idx", -1))))

    existing_vlm: set[tuple[str, int]] = set()
    if vlm_jsonl is not None and vlm_jsonl.is_file():
        for line in vlm_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                existing_vlm.add((str(row.get("volume_id", "")), int(row.get("page_idx", -1))))

    suffix = volume_path.suffix.lower()
    page_metrics: list[dict[str, Any]] = []
    vlm_done = 0
    vlm_errors = 0

    if suffix == ".cbz":
        entries = list_cbz_image_entries(volume_path, skip_front=skip_front, skip_back=skip_back)
        with cv_jsonl.open("a", encoding="utf-8") as cf:
            for idx, entry in enumerate(entries):
                try:
                    img = load_cbz_page_image(volume_path, entry)
                    m = analyze_page_cv(img)
                except Exception:
                    continue
                m["volume_id"] = vid
                m["tradition"] = tradition
                m["page_idx"] = idx
                page_metrics.append(m)
                if (vid, idx) not in existing_cv:
                    cf.write(json.dumps(m) + "\n")
                    cf.flush()
                    existing_cv.add((vid, idx))

        if endpoint and model and vlm_jsonl is not None and page_metrics:
            sample_indices = select_stratified_sample_indices(page_metrics, max_samples=max_vlm_samples)
            with vlm_jsonl.open("a", encoding="utf-8") as vf:
                for pos in sample_indices:
                    p_idx = int(page_metrics[pos]["page_idx"])
                    if (vid, p_idx) in existing_vlm:
                        continue
                    try:
                        img = load_cbz_page_image(volume_path, entries[p_idx])
                        craft = analyze_page_vlm(
                            img,
                            endpoint=endpoint,
                            model=model,
                            api_key=api_key,
                            insecure_tls=insecure_tls,
                        )
                        rec = {
                            "volume_id": vid,
                            "tradition": tradition,
                            "page_idx": p_idx,
                            "cv_hint": {
                                "panel_count": page_metrics[pos]["panel_count"],
                                "is_splash": page_metrics[pos]["is_splash"],
                                "has_widescreen_panel": page_metrics[pos]["has_widescreen_panel"],
                                "color_scheme": page_metrics[pos]["color_scheme"],
                                "black_ink_ratio": page_metrics[pos]["black_ink_ratio"],
                            },
                            "craft": craft,
                        }
                        vf.write(json.dumps(rec) + "\n")
                        vf.flush()
                        existing_vlm.add((vid, p_idx))
                        vlm_done += 1
                    except Exception:
                        vlm_errors += 1
    elif suffix == ".pdf":
        total = get_pdf_page_count(volume_path)
        if total <= 0:
            return {"volume_id": vid, "error": "Unable to read PDF page count (pdfinfo unavailable)."}
        start_p = min(total, 1 + skip_front)
        end_p = max(start_p, total - skip_back)
        span = end_p - start_p + 1
        step = max(1, span // max(1, max_vlm_samples * 2))
        sample_pages = list(range(start_p, end_p + 1, step))[: max_vlm_samples * 2]
        rendered = render_pdf_sample_pages(volume_path, sample_pages, dpi=96)
        with cv_jsonl.open("a", encoding="utf-8") as cf:
            for pno, img in rendered:
                m = analyze_page_cv(img)
                m["volume_id"] = vid
                m["tradition"] = tradition
                m["page_idx"] = pno
                page_metrics.append(m)
                if (vid, pno) not in existing_cv:
                    cf.write(json.dumps(m) + "\n")
                    cf.flush()
                    existing_cv.add((vid, pno))
        if endpoint and model and vlm_jsonl is not None and rendered:
            picks = select_stratified_sample_indices(page_metrics, max_samples=max_vlm_samples)
            img_map = {pno: im for pno, im in rendered}
            with vlm_jsonl.open("a", encoding="utf-8") as vf:
                for pos in picks:
                    pno = int(page_metrics[pos]["page_idx"])
                    if (vid, pno) in existing_vlm or pno not in img_map:
                        continue
                    try:
                        craft = analyze_page_vlm(
                            img_map[pno],
                            endpoint=endpoint,
                            model=model,
                            api_key=api_key,
                            insecure_tls=insecure_tls,
                        )
                        rec = {
                            "volume_id": vid,
                            "tradition": tradition,
                            "page_idx": pno,
                            "cv_hint": {
                                "panel_count": page_metrics[pos]["panel_count"],
                                "is_splash": page_metrics[pos]["is_splash"],
                                "has_widescreen_panel": page_metrics[pos]["has_widescreen_panel"],
                                "color_scheme": page_metrics[pos]["color_scheme"],
                                "black_ink_ratio": page_metrics[pos]["black_ink_ratio"],
                            },
                            "craft": craft,
                        }
                        vf.write(json.dumps(rec) + "\n")
                        vf.flush()
                        existing_vlm.add((vid, pno))
                        vlm_done += 1
                    except Exception:
                        vlm_errors += 1
    else:
        raise ValueError(f"Unsupported comic archive extension: {suffix}")

    rhythm = compute_volume_rhythm(page_metrics)
    return {
        "volume_id": vid,
        "tradition": tradition,
        "cv_pages": len(page_metrics),
        "vlm_pages_new": vlm_done,
        "vlm_errors": vlm_errors,
        "rhythm": rhythm,
    }


def _safe_mean(values: list[float]) -> float:
    return sum(values) / float(len(values)) if values else 0.0


def _ensure_finite(val: float) -> float:
    return val if math.isfinite(val) else 0.0
