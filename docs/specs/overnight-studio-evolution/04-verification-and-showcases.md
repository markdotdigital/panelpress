# Verification Receipts & Early Single-Page Showcases (04)

## 1. `AGENTS.md` §5 Required Verification Gates (Final Code-Freeze Baseline `86d9e96`)

All four mandatory repository merge gates passed cleanly on the final code commit (`86d9e96`, clean working tree, code frozen throughout the subsequent 4-Issue Anthology sprint):

| Gate Command | Final Result (`86d9e96`) | Notes |
| :--- | :--- | :--- |
| `uv run ruff check src tests` | **PASSED** (`All checks passed!`) | 0 lint errors across `src/` and `tests/` |
| `PANELPRESS_E2E_STRICT=1 uv run pytest -v` | **PASSED** (`946 passed, 0 failed, 0 skipped`) | `7m 12s`; grew from `873 → 946` (+73 deep Wave 8–15 regression tests, 0 skips) |
| `uv run python -O -m pytest tests/test_core_store.py tests/test_koma_compositor.py tests/test_drawthings_grpc.py tests/test_tiiny_adapter.py tests/test_protected_node_gate.py tests/test_tier5_adversarial.py` | **PASSED** (`123 passed, 0 failed`) | `1m 25s`; all Directive-5 and security invariants enforced without `assert` |
| `npm --prefix frontend run typecheck && npm --prefix frontend test && npm --prefix frontend run build` | **PASSED** (`0` TS errors, `21/21` Vitest files / `166/166` tests, Vite bundle `index-CsXrQTI-.js`) | Node-free runtime `Dockerfile` verified (`! command -v node` exit `0`) |

## 2. Critical Bugs Caught & Hardened by the Two-Pass Loop (Waves 8–15)

Every implementation wave underwent an independent adversarial hardening pass against live inference, live TTS, live CUDA pods, and headless Chrome CDP. High-impact root causes caught and permanently regression-tested:

1. **Negated-Photoreal Trap (`b1f0250`):** Stylized `visual_dna` ending in `"NOT photorealistic"` matched `"photoreal" in style_haystack`, causing modern DiT models to ban 2D lineart in negative prompts.
2. **`max_refs=0` Cast Bible DNA Loss (`b1f0250`):** Models without reference-image support (`anima_*`, `krea_2*`, `z_image*`) dropped `canonical_hair_lock` DNA and hallucinated reference-portrait instructions.
3. **Tiiny `PP-OCRv6` Silent Comic Skip (`1c3c54b`):** Default `PP-DocLayoutV3` classified full-bleed comic panels as `"type": "image", "ocr_skipped": true`; passing `"use_layout": False` immediately unlocked live baked-subtitle detection (`0.76–0.98` confidence, `0` false positives on clean panels).
4. **Motion Comic Tall-Panel Clipping & Subpixel Jitter (`1c3c54b`):** Replaced padded-stage integer crop with subpixel `Image.Transform.AFFINE` directly on `1280×1816` page stages (~70% less RAM, zero clipping, zero Ken Burns stair-step jitter).
5. **Watch Mode Per-Character Engine Override (`fa95031`):** Sending project default `engine_id` in Watch Mode had masked per-character `voice_engine_id` (`chatterbox`); fixed via shared `resolve_beat_tts_engine_id()`.
6. **NPU Zero-Shot Voice Cloning & Auto-Polish Field Drift (`fbdf80b`):** Wired `Qwen/Qwen3-TTS-12Hz-1.7B-Base` base64 `ref_audio`/`ref_text` forwarding + ffmpeg 24 kHz mono WAV transcoding, fixed `heal_ocr_text → heal_ocr_baked_text` UI payload mismatch, and synced `sfx_lexicon.py` with `sfx_synth.py` v3.
7. **Episode Reel Clobbering Standalone Exports & 5.5× Audio Crossfade Click (`6754fd9`):** Isolated intermediate Episode Reel staging in a temp directory, probed exact segment durations for drift-free `.srt`/`.vtt`, and added outgoing tail fade-outs on music/ambient transitions.
8. **Live CUDA NF4 `vae.decode()`, `noexec` `/dev/shm` & Sharded `hub/blobs/<2hex>` Eviction (`71aa603`):** Caught and fixed all three live on an NVIDIA A40 (`SANA 1.5 NF4` down to `6.4 GiB` / `2.4 GiB` offloaded; `Animagine XL 4.0 NF4` down to `3.2 GiB` with `1.12s` live masked inpainting; full `9.73 GB` sharded cache reclaimed on swap).
9. **Spread Reader Scrubber Overlap, Mobile Flipbook & Hidden Cover Inset Parity (`86d9e96`):** Moved `spread-scrubber` cleanly above `player-watch-hud`, added `< 640px` single-page mobile flipbook, fixed `1.5×` zoom left-clipping, fixed Qwen4 `<think>` empty-JSON critic guard, and aligned hidden cover inset handling across Canvas, Render Page, Chapter Runner, Webtoon, and Diagnostics.

## 3. Early Single- & Two-Page Showcases (#01–#15)

Before pivoting to complete 7-page comic *issues* (documented in `05-multi-genre-comic-anthology.md`), 15 live single- and two-page feature showcases validated each wave end-to-end on real hardware:

| # | Slug | Style & Model | Key Capability Proven | Final Critic / Outcome |
| :-: | :--- | :--- | :--- | :--- |
| 01 | `showcase-ligne-claire-clocktower` | `ligne_claire_euro` · `flux_3_klein_q8p.ckpt` | 2p REST, 300 DPI PDF, 27.2s WAV | P1 `100` PASS, P2 `92` |
| 02 | `showcase-ukiyoe-storm-bridge` | `ukiyoe_woodblock` (RTL) · `anima_turbo_1.0_q8p.ckpt` | Anima `cosmos2.5_2b` (`16–30s`/panel) + VLM cross-page fix | P1 **`100` PASS** (up from `68`), P2 `84` PASS |
| 03 | `showcase-risograph-neon-express` | `risograph_zine` · `qwen_image_2.1_turbo_q8p.ckpt` | Full 60-tool MCP HTTP driver | P1 `52` PASS (drove Wave 8 Style-Lock fix) |
| 04 | `showcase-mucha-astrolabe` | `art_nouveau_mucha` · `nova_anime_xl` + `anima_aesthetic_1.1` | Auto-LoRA + `nouveau_gilded` + Stereo WAV + 16:9 MP4 | P2 **`100` PASS** (up from `68` after `b1f0250`) |
| 05 | `showcase-pixel-dungeon-courier` | `pixel_art_16bit` · `nova_anime_xl` + `pixel_art` LoRA | Auto-LoRA + SDXL `1boy`/`solo` fix + stage-cue bubbles + 16:9 & 9:16 MP4 | `s1`/`s3` `92` QA PASS; dashed whisper & starburst shout |
| 06 | `showcase-papercut-lantern-fox` | `papercut_diorama` · `nova_anime_xl` + `papercut` LoRA | Auto-LoRA + unclipped `AFFINE` 16:9 MP4 + Tiiny OCR hit | **`92` PASS** first try |
| 07 | `showcase-stained-glass-vigil` | `stained_glass_gothic` · `dreamshaper_xl_v2.1_turbo` | Mixed-engine Chatterbox + Kokoro + Async 16:9 Title-Card MP4 | `76` PASS (`16.07s` MP4) |
| 08 | `showcase-cyanotype-aegis` | `blueprint_cyber_manual` · Live 3-candidate A/B Shootout | Async A/B Shootout + 1-click promote + OCR self-heal + 9:16 Title-Card MP4 | `21.35s` 9:16 MP4 |
| 09 | `showcase-woodcut-clockwork-noir` | `woodcut_linocut_noir` · `playground_v2.5_q6p_q8p.ckpt` | Woodcut relief finish + calibrated carved-print OCR | **`100/100 PASS`** (0 issues) |
| 10 | `showcase-claymation-tea-automaton` | `claymation_stopmotion` · `playground_v2.5_q6p_q8p.ckpt` | Live NPU `Qwen3-TTS` zero-shot clone (`bramble`) + SFX v3 `SHIMMER!` | **`100/100 PASS`** (0 issues) |
| 11 | `showcase-art-deco-gilded-noir` | `art_deco_gilded_noir` · `playground_v2.5_q6p_q8p.ckpt` | Storyboard API + `art_deco_jazz` score + gilded skin-clone exemption | **`84/100 PASS`** (0 errors) |
| 12 | `showcase-charcoal-vellum-vigil` | `chiaroscuro_charcoal_sketch` · `playground_v2.5_q6p_q8p.ckpt` | `cinema_anamorphic_4tier` ultra-wide balloon clearance + `quiet_melancholy` | **`100/100 PASS`** (0 issues) |
| 13 | `showcase-vaporwave-chrome-odyssey` | `vaporwave_dreamscape` · `Lumina-Image-2.0` + `Animagine XL 4.0` inpaint | Centered `radial_impact_5panel` + live GPU inpaint heal (`'RE'` patch erased) | **`100/100 PASS`** (0 issues) |
| 14 | `showcase-botanical-gilded-codex` | `botanical_illuminated_codex` · `Lumina-Image-2.0` | `golden_spiral_5panel` + connected balloons + curved SFX | **`100/100 PASS`** (0 issues) |
| 15 | `showcase-neon-duel-voices` | `cyberpunk_2d_comic` · `SANA 1.5 1.6B` + `Animagine XL 4.0` Bibles | Mixed Chatterbox + NPU zero-shot clone + Studio Cockpit Diagnostics | **`100/100 PASS` · `100/100 READY`** |

## 4. Clean-Room Hygiene, Cloud Spend & Workstation Safety

- **Clean-room scan (`git diff main` & `docs/specs/overnight-studio-evolution/`):** Clean — zero committed private mesh IPs (`100.x.y.z`), zero personal machine hostnames, zero credentials/tokens, zero local scratch file links.
- **Cloud GPU teardown (`runpod-e2ee status`):** **`Balance: $7.53 | Burn Rate: $0.000/hr | Active Pods: 0`** (total billed across 15+ hours, 6 cloud labs, and 3 full anthology issues: **`$1.22`**).
- **Workstation disk headroom (`df -h /System/Volumes/Data`):** **`28 GiB` free** (well above the `15 GiB` safety floor).
