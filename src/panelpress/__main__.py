"""Allow running PanelPress via `python -m panelpress`."""

from __future__ import annotations

from panelpress.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
