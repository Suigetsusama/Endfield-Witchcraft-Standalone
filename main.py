from __future__ import annotations

import os
import sys


def main() -> int:
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")
    from ui.game_client import main as run_client

    return int(run_client() or 0)


if __name__ == "__main__":
    raise SystemExit(main())
