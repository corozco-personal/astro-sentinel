"""Stable command entry point for python -m pipeline.console."""

from pipeline.shared.interfaces.console import main, print_result

__all__ = ["main", "print_result"]

if __name__ == "__main__":
    raise SystemExit(main())
