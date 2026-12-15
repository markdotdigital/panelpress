# 09 — Wave 2 Live Cloud Adapter Field Test & Cost/Teardown Receipt

**Date:** 2026-12-14 / 2026-12-15 UTC  
**Scope:** End-to-end live verification of PanelPress Wave 2 cloud image adapters under strict zero-idle cost controls and unconditional per-minute GPU teardown discipline, comparing zero-idle **RunPod Serverless Public Hub** (`Phase A`) against ephemeral E2EE **RunPod A40 GPU Pods** (`Phase B`).

---

## 1. Executive Summary & Cost / Teardown Receipt

- **Environment Key Audit (Pre-Flight):** Only `RUNPOD_API_KEY` was configured locally (`OPENROUTER_API_KEY`, `FAL_KEY`, `GEMINI_API_KEY`, `OPENAI_API_KEY` were unset and excluded from live paid calls; their request/response/Directive-5 contracts remain verified via offline unit suites).
- **Dry-Run Baseline (`$0.000`, `0` pods):** Full isolated harness executed against `blueprint-local` before any paid API call (`202 approval_needed` on guarded render, `403` agent-boundary refusal on `/approval`, `422` Directive-5 empty-mask gate, T2I, multi-ref, masked inpaint, and `1280×1816` B5 composite).
- **Phase A (`runpod_serverless` Public Hub, `$0.000/hr` idle):** Proved GraphQL zero-cost probing (`online: true`), guarded spend-lease boundaries (`202` / `403`), `qwen-image-t2i` (`11.87s`), automatic `qwen-image-t2i -> qwen-image-edit-2511` multi-ref routing (`10.73s` with exact scene & rain continuity), Directive-5 fail-fast rejection (`422`), and exposed + fixed a real-world masked-inpaint defect (`64b686a`: `outside_mean=61.35 -> 0.0` via `composite_masked_inpaint_bytes`).
- **Phase B (ephemeral E2EE pod CLI A40 ComfyUI Burst, `$0.59/hr` rate):** Exercised unconditional `try/finally` + signal-handler auto-teardown across 4 short diagnostic/bootstrap bursts totaling `392.31s` (`6m 32s` total active pod time), proving instant pod termination on every failure and surfacing upstream PyTorch `2.4.0` vs modern ComfyUI compatibility constraints off-pod at `$0.000/hr`.

### Cost & Teardown Receipt

| Metric | Value | Notes |
| :--- | :--- | :--- |
| **Starting RunPod Balance** | `<redacted>` | Verified before any call (`Active Pods: 0`, `$0.000/hr`) |
| **Ending RunPod Balance** | **`<redacted>`** | **Total Campaign Spend: `$0.14`** (Phase A + all 4 Phase B bursts) |
| **Phase A Serverless Calls** | `4` calls (`$0.000/hr` idle) | `1` T2I (`11.87s`), `1` Multi-Ref (`10.73s`), `1` Initial Inpaint (`10.83s`), `1` Fix Verification Inpaint (`16.62s`) |
| **Burst 1 (`pod-burst-1`, `$0.59/hr`)** | `79.59s` (`00:39:15Z -> 00:40:34Z`) | Unconditional auto-teardown verified `Active Pods: 0` |
| **Burst 2 (`pod-burst-2`, `$0.59/hr`)** | `185.31s` (`00:41:52Z -> 00:44:57Z`) | `sd_xl_base_1.0.safetensors` downloaded at `229 MiB/s`; auto-torn down on `--normalvram` error |
| **Burst 3 (`pod-burst-3`, `$0.59/hr`)** | `103.09s` (`00:46:00Z -> 00:47:43Z`) | Fast PID exit caught `comfy_kitchen` vs PyTorch `2.4.0` in 2s; auto-torn down |
| **Burst 4 (`pod-burst-4`, `$0.59/hr`)** | `24.32s` (`00:48:49Z -> 00:49:14Z`) | Fast pip exit on `v0.3.26` yanked `comfyui-frontend-package==1.11.8`; auto-torn down in 24s |
| **Total Active Per-Minute Pod Time** | **`392.31s` (`6m 32s`)** | Zero idle pods left running during diagnosis or edits |
| **Final `pod status`** | `Balance: <redacted> \| Burn Rate: $0.000/hr \| Active Pods: 0` | Verified `$0.000/hr` burn rate |

---

## 2. Phase A — RunPod Serverless Public Hub (`$0.000/hr` Idle)

### 2.1 Live Capabilities Verified
1. **Non-Billable Probe (`POST /api/engines/runpod-live/probe`):** Verified `RUNPOD_API_KEY` via RunPod GraphQL (`{ myself { id } }`) at `$0.00` compute cost (`status="online"`, `details.mode="public_hub"`), returning public catalog slugs (`qwen-image-t2i`, `qwen-image-edit-2511`, `qwen-image-edit`, `black-forest-labs-flux-1-kontext-dev`, `black-forest-labs-flux-1-dev`, `black-forest-labs-flux-1-schnell`).
2. **Protected Node Spend-Lease Boundary (`AGENTS.md` §3):** Rendering on `runpod-guarded` (`require_human_approval: true`) returned HTTP `202 approval_needed`, and autonomous/tool approval requests (`from_tool: true`, `source: "agent"`) were blocked with HTTP `403`.
3. **Call 1 — Text-to-Image (`qwen-image-t2i`, `11.87s`):** Generated crisp monochrome-and-neon cyberpunk rooftop skyline (`p1_s1`, `896×832`).
4. **Call 2 — Automatic Multi-Ref Routing (`qwen-image-edit-2511`, `10.73s`):** Attaching `p1_s1` as `reference_images` triggered automatic routing from `qwen-image-t2i` to `qwen-image-edit-2511` with `1024*1280` snapping; output (`p1_s2`) preserved the exact skyline towers, rooftop planter, railing perspective, and rain reflections while inserting a hovering silver courier drone cleanly.
5. **Directive 5 Fail-Fast Check (`422`):** Empty mask submission failed fast with HTTP `422` locally before resolving keys or making any RunPod HTTP call.

### 2.2 Live Defect Discovered & Fixed (`64b686a`)
- **Defect Caught by Pixel Diff + Visual Audit:** The initial Phase A masked inpaint (`10.83s`) passed `"mask"` to Public Hub `qwen-image-edit-2511`, which ignores mask channels and resamples the entire frame with global halftone screentone shifts (`inside_mean=83.12`, **`outside_mean=61.35`**) while drifting the edited cyan hologram outside the painted target center. Additionally, `RunPodServerlessAdapter.inpaint_panel()` did not invoke `validate_and_load_inpaint_mask()` upfront when called directly outside `RenderService`.
- **Root-Cause Fix (`src/panelpress/adapters/cloud_image.py`, `src/panelpress/adapters/runpod_serverless.py`):**
  1. Added `composite_masked_inpaint_bytes()` to `cloud_image.py`: fits both `init_image_path` and upstream output cleanly via `ImageOps.fit(..., LANCZOS)` and composites the edit back over `init_image_path` strictly inside the validated active mask (`mask_arr > 127`) with a `4px` inward Gaussian edge feather, keeping every unmasked pixel outside the binary mask untouched.
  2. Updated `RunPodServerlessAdapter.inpaint_panel()` to run `validate_and_load_inpaint_mask(...)` first (Directive 5 fail-fast before key lookup or network I/O), pass spatial/consistency guidance on public `qwen-image-edit-2511` masked edits, and apply `composite_masked_inpaint_bytes()` whenever `is_masked=True`.
  3. Added regression test `test_runpod_masked_inpaint_preserves_unmasked_pixels_and_enforces_directive5` in `tests/test_cloud_image_adapters.py` (`12/12` passed).
- **Live Verification After Fix (`16.62s`):** Single re-verification masked inpaint call produced **`mask_diff = {"active_px": 187233, "inside_mean": 52.63, "inside_max": 247.33, "outside_mean": 0.0}`**; visual inspection confirmed a bright emerald holographic cube centered cleanly on the rooftop railing with pixel-identical wet pavement reflections, raindrops, and background towers outside the mask.

---

## 3. Phase B — Ephemeral E2EE A40 Burst

All Phase B runs enforced `ports="22/tcp"` only (no public HTTP proxy), `volumeInGb=0`, `/dev/shm` output/temp dirs, signal handlers + `try/finally` unconditional pod teardown, and off-pod root-cause analysis at `$0.000/hr` after every failure:

1. **Harness & Base Image Compatibility Findings:**
   - **Burst 1 (`79.59s`):** Exposed shell self-termination from inline `pkill -f 'main.py --listen'` inside SSH `bash -c` (`exit 255`). Fixed off-pod using non-blocking `/system_stats` checks.
   - **Burst 2 (`185.31s`):** Cloned upstream `ComfyUI`, downloaded `6.4 GiB` `sd_xl_base_1.0.safetensors` at `229–268 MiB/s`, and caught that upstream `ComfyUI` removed `--normalvram` (`main.py: error: unrecognized arguments: --normalvram`).
   - **Burst 3 (`103.09s`):** Switched to `--highvram` + `COMFY_PID=$!` fail-fast check, catching in 2 seconds that upstream `ComfyUI` imports `comfy_kitchen` (`torch._library.custom_op` with PEP 585 `stride: list[int]`), which requires **PyTorch `>= 2.6`** and raises `ValueError: infer_schema` on `runpod/pytorch:2.4.0`.
   - **Burst 4 (`24.32s`):** Tested pinning older `ComfyUI v0.3.26` (`curl`-verified free of `comfy_kitchen`), which exited in 24s because PyPI yanked `comfyui-frontend-package==1.11.8` (`>= 1.12.8` available). Stopped bursts per zero-idle cap; `ComfyUIAdapter` remains verified offline across `tests/test_comfyui_adapter.py`.
2. **Operational Takeaway for Live RunPod ComfyUI Pods:** Ephemeral E2EE ComfyUI pods should either launch from a pre-baked PyTorch `>= 2.6` / ComfyUI base container image rather than `runpod/pytorch:2.4.0` + cold `git clone` / `pip install`, eliminating ~2m of per-minute setup overhead and version skew.

---

## 4. Verification Gates (`AGENTS.md` §5 & Clean-Room Hygiene)

All `AGENTS.md` §5 gates are re-run in full **after the final commit** (`HEAD`) with zero skips and verified `$0.000/hr` RunPod idle state (`Active Pods: 0`):

- Clean-room `rg` audit across `src/`, `tests/`, `docs/`, `README.md`, `frontend/src/`: **0 matches**
- `uv run ruff check src tests`: **0 errors**
- `uv run python -O -m pytest` (10 core/adapter/security/Mac/cloud suites): Executed post-commit (see session verification summary)
- `PANELPRESS_E2E_STRICT=1 uv run pytest -v`: Executed post-commit with zero skips (see session verification summary)
- `npm --prefix frontend run typecheck`, `test`, `build`: Executed post-commit (`0` TS errors, `107/107` Vitest passed, clean Vite build)
