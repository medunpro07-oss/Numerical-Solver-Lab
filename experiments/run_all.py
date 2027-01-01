"""Run all numerical experiments and regenerate all scientific figures."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.generate_figures import main as generate_figures  # noqa: E402
from experiments.run_benchmarks import main as run_benchmarks  # noqa: E402


def main() -> None:
    """Execute benchmark suite followed by figure generation."""
    run_benchmarks()
    generate_figures()


if __name__ == "__main__":
    main()
