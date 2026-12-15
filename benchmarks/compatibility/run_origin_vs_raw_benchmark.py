"""Compatibility shim delegating to ``benchmarks.origin_raw.run``."""

from __future__ import annotations

import warnings

from benchmarks.origin_raw.run import main


if __name__ == "__main__":
    warnings.warn(
        "benchmarks/compatibility/run_origin_vs_raw_benchmark.py has moved to benchmarks/origin_raw/run.py.",
        DeprecationWarning,
        stacklevel=1,
    )
    main()
