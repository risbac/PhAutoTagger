#!/usr/bin/env python3
"""
Point d'entrée unifié pour PhAutoTagger (GUI + CLI).
  - Sans argument (ou --gui) : lance l'interface graphique HAL 9000.
  - Avec sous-commande (add, replace, remove, apply-jpg, --help) : lance la CLI.
"""

from __future__ import annotations

import multiprocessing
import sys

import app_env


def main(argv: list[str] | None = None) -> int:
    multiprocessing.freeze_support()
    args = list(sys.argv[1:] if argv is None else argv)

    if not args or args == ["--gui"]:
        import gui

        return gui.main()

    if args in (["--version"], ["-V"]):
        print(f"{app_env.APP_NAME} {app_env.APP_VERSION}")
        return 0

    import autotag

    return autotag.main(args)


if __name__ == "__main__":
    raise SystemExit(main())
