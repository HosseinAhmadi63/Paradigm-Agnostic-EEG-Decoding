"""Helpers for the PyCharm-friendly scripts in ``scripts/``."""

from __future__ import annotations

import sys

from paeeg.cli import main


def run_script(command: str) -> None:
    """Insert a subcommand while preserving global CLI options.

    This permits both ``--config path`` and ``--verbose`` to be used from
    the convenience scripts even though they are global CLI options.
    """
    incoming = list(sys.argv[1:])
    global_args: list[str] = []
    command_args: list[str] = []
    index = 0
    while index < len(incoming):
        value = incoming[index]
        if value == "--verbose":
            global_args.append(value)
            index += 1
        elif value == "--config":
            if index + 1 >= len(incoming):
                raise SystemExit("--config requires a path")
            global_args.extend(incoming[index : index + 2])
            index += 2
        elif value.startswith("--config="):
            global_args.append(value)
            index += 1
        else:
            command_args.append(value)
            index += 1
    main([*global_args, command, *command_args])
