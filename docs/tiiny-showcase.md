# Publishing PanelPress to GitHub & Tiiny App Showcase

Follow these steps once the repository is ready to go public under **`https://github.com/markdotdigital/panelpress`**.

---

## 1. Publish to GitHub (`markdotdigital/panelpress`)

1. Create an empty repository named `panelpress` under the `markdotdigital` organization on GitHub (do not initialize with a README or license, since they are already committed).
2. Add the remote and push `main` + release tag `v0.1.0`:

```bash
git remote add origin https://github.com/markdotdigital/panelpress.git
git push -u origin main
git tag -a v0.1.0 -m "PanelPress v0.1.0 initial public release"
git push origin v0.1.0
```

> **Note on immutable tags:** Once `v0.1.0` is published and submitted to `tiinyapp.farm`, never move the `v0.1.0` tag — issue `v0.1.1` for subsequent fixes so tarball SHA-256 checksums stay valid.

---

## 2. Capture Showcase Screenshots & Demo PDF

Before submitting to Tiiny App Farm / TiinyVerse, capture:
1. **Desktop & mobile screenshots** (`docs/screenshots/`) using a clean public-domain story (for example, an adaptation of *Goldilocks and the Three Bears* rendered on Tiiny):
   - Full **Page Canvas** with Darkroom composited B5 page + Cast Sheet modal
   - **Letter Mode** showing Auto-Avoid Faces + custom comic fonts
   - Exported **300 DPI Tankobon PDF** page spread
2. Optionally add those image URLs to `README.md` and `screenshots` in your submission manifest.

---

## 3. Submit to `tiinyapp.farm` & TiinyVerse

A reference manifest template is ready at [`docs/tiinyapp-farm-manifest.json`](tiinyapp-farm-manifest.json).

1. **Verify Tiiny ownership:** Sign in to [tiinyapp.farm/submit](https://tiinyapp.farm/submit/) via GitHub/email and add the temporary verification token to your TiinyVerse bio (valid 24 hours).
2. **Compute `v0.1.0` tarball SHA-256** after pushing your tag:

```bash
curl -fsSL https://github.com/markdotdigital/panelpress/archive/refs/tags/v0.1.0.tar.gz -o /tmp/panelpress-0.1.0.tar.gz
shasum -a 256 /tmp/panelpress-0.1.0.tar.gz
wc -c /tmp/panelpress-0.1.0.tar.gz
```

3. **Fill in manifest fields before submitting:**
   - Replace `REPLACE_WITH_TIINYVERSE_USER_ID` in `author.tiinyverse` with your verified `https://www.tiinyverse.com/users/<uuid>` URL.
   - Either let `tiinyapp.farm/submit/` auto-populate `release` (`url`, `sha256`, `size`) from the GitHub tag, or include it explicitly.
   - Note on `selfcheck`: keep `"selfcheck": false` unless dependencies are vendored/stdlib-only, because `tiinyapp.farm`'s offline selfcheck runs inside `python:3.11-slim` with no `pip` dependencies installed. Note that PanelPress still provides `python -m panelpress --selfcheck` for local offline verification.
4. **Share on TiinyVerse Showcase:**
   - Post the GitHub repo link, screenshots, and sample Tankobon PDF in Tiiny Discord `#project-showcase` and `r/TiinyAI` for TiinyVerse Picks.
