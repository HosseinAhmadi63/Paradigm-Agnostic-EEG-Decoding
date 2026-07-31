"""Logging setup."""

from __future__ import annotations

import logging


def configure_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    try:
        import mne

        mne.set_log_level("INFO" if verbose else "WARNING")
    except ImportError:
        pass
