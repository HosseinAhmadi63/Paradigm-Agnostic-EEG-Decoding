"""PyCharm-friendly wrapper for ``paeeg run-all``."""

from paeeg.utils.entrypoints import run_script


if __name__ == "__main__":
    run_script("run-all")
