"""Load teleop recordings as training segments; --filter-command-errors excludes command-error windows and
--split-on-skipped-steps separates segments at missed control periods."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))

from dropbear_wbc.teleop.dataset import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
