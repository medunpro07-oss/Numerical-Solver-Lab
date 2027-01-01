"""CLI entry point to run all reproducible numerical benchmark experiments."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.convergence import run_convergence_experiments  # noqa: E402
from benchmarks.runner import (  # noqa: E402
    run_benchmark_summary,
    run_harmonic_long_time,
    run_monod_and_tolerance_experiments,
    run_work_precision_experiment,
)
from benchmarks.stiffness import (  # noqa: E402
    run_benchmark_d_stiffness,
    run_robertson_experiments,
)
from numerical_solver_lab import collect_environment_metadata  # noqa: E402

TABLES_DIR = ROOT / "results" / "tables"


def main() -> None:
    """Execute all experiments and save CSV tables + JSON metadata to results/tables/."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    print("Running benchmark summary (Benchmarks A-G)...")
    summary_df = run_benchmark_summary()
    summary_df.to_csv(TABLES_DIR / "benchmark_summary.csv", index=False)

    print("Running step-size refinement & convergence experiments...")
    conv_detail_df, conv_orders_df = run_convergence_experiments()
    conv_detail_df.to_csv(TABLES_DIR / "convergence_detail.csv", index=False)
    conv_orders_df.to_csv(TABLES_DIR / "convergence_orders.csv", index=False)

    print("Running Benchmark D stiffness experiments...")
    stiff_d_df = run_benchmark_d_stiffness()
    stiff_d_df.to_csv(TABLES_DIR / "stiffness_benchmark_d.csv", index=False)

    print("Running Benchmark E (Robertson) experiments...")
    rob_40_df, rob_long_df, rob_eig_df = run_robertson_experiments()
    rob_40_df.to_csv(TABLES_DIR / "robertson_fixed_0_40.csv", index=False)
    rob_long_df.to_csv(TABLES_DIR / "robertson_log_0_1e5.csv", index=False)
    rob_eig_df.to_csv(TABLES_DIR / "robertson_eigenvalues.csv", index=False)

    print("Running Benchmark C long-time harmonic energy/phase experiment...")
    harmonic_df = run_harmonic_long_time()
    harmonic_df.to_csv(TABLES_DIR / "harmonic_long_time.csv", index=False)

    print("Running Benchmark G (Monod) and tolerance sensitivity experiments...")
    monod_df, tol_df = run_monod_and_tolerance_experiments()
    monod_df.to_csv(TABLES_DIR / "monod_analysis.csv", index=False)
    tol_df.to_csv(TABLES_DIR / "tolerance_sensitivity.csv", index=False)

    print("Running work-precision runtime benchmark...")
    wp_df = run_work_precision_experiment()
    wp_df.to_csv(TABLES_DIR / "work_precision.csv", index=False)

    metadata = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "environment": collect_environment_metadata(),
        "notes": (
            "All runs executed on CPU only with float64 arithmetic. "
            "SciPy solve_ivp runs serve solely as independent numerical comparison references, "
            "not exact analytical ground truth."
        ),
        "tables": [
            "benchmark_summary.csv",
            "convergence_detail.csv",
            "convergence_orders.csv",
            "stiffness_benchmark_d.csv",
            "robertson_fixed_0_40.csv",
            "robertson_log_0_1e5.csv",
            "robertson_eigenvalues.csv",
            "harmonic_long_time.csv",
            "monod_analysis.csv",
            "tolerance_sensitivity.csv",
            "work_precision.csv",
        ],
    }
    (TABLES_DIR / "experiment_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved all tables and metadata to {TABLES_DIR}")


if __name__ == "__main__":
    main()
