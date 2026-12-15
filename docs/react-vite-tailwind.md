# React `19.1.0` + TypeScript `5.8.3` + Vite `6.3.5` + Tailwind CSS `4.1.6`

> Mobile-first Darkroom Monochrome + Hanko Vermilion (`#E5484D`) SPA compiled directly into the Python package.

## Key APIs and Patterns

### Static Packaging with Zero Runtime Node.js

`frontend/vite.config.ts` builds static production assets directly into `../src/panelpress/static/` (`emptyOutDir: true`), which hatchling bundles in `pyproject.toml` (`artifacts = ["src/panelpress/static/**"]`) and FastAPI serves at `/` and `/assets`.

```ts
export default defineConfig({
  plugins: [react(), tailwindcss()],
  base: "/",
  build: {
    outDir: "../src/panelpress/static",
    emptyOutDir: true,
    sourcemap: false,
  },
});
```

### Design Tokens & Responsive Modes (`frontend/src/index.css`, `App.tsx`)

- **Palette**: `--bg-canvas: #0B0C0F`, `--bg-shell: #12141A`, `--bg-card: #181B22`, `--text-primary: #E6E8EC`, `--text-muted: #8C93A3`, `--accent-hanko: #E5484D`.
- **Two-Mode Navigation**: `Page Canvas | Director Chat` (`StudioView`), paired with a compact persistent `PageStrip` thumbnail bar.
- **Canvas Interaction Modes (`412x760` Mobile + Desktop)**:
  - `view`: Tap any panel polygon to open `SlotSheet` (prompt chunks, `Panel Lock` stamp, `512x512` native audit crop inspection, render trigger).
  - `letter`: Touch-draggable balloons, captions, and SFX converted into normalized `[0..1]` slot coordinates (`frontend/src/utils/geometry.ts`).
  - `mask`: Finger-painted HTML5 `<canvas>` alpha mask exporting RGBA PNG base64 (`exportAlphaMaskPngBase64` / `countActiveMaskPixels` with `alpha > 127` matching backend Directive 5).

### Real-Time SSE Hook (`frontend/src/hooks/useProjectStream.ts`)

`useProjectStream` subscribes to `/api/projects/{slug}/stream` via `EventSource`, tracking per-slot `render.signpost` progress, live `render.preview` JPEG frames, `page.composited` cache-busting, and `engine.approval_required` banners.

## Configuration

**Files**: `frontend/package.json`, `frontend/tsconfig.json`, `frontend/vite.config.ts`

In dev mode (`npm run dev`), Vite proxies `/api` to `http://127.0.0.1:8090`.

## Common Pitfalls

- **Stale Static Assets in Python Wheel/Docker**: Always run `npm run build` in `frontend/` before building the wheel or Docker image after modifying React/TS/CSS files.
- **Coordinate Clamping**: Always pass dragged bubble rectangles through `clampNormRect` (`frontend/src/utils/geometry.ts`) before `PATCH /api/projects/{slug}/pages/{n}` so Pydantic's `0.0 <= x0 < x1 <= 1.0` invariant is never violated.

## Links

- Vite docs: https://vite.dev/
- Tailwind CSS v4: https://tailwindcss.com/docs
