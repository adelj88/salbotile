"""CSV result parsing, batch evaluation, and portfolio winner selection for TensileLite."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import os
import shutil
from typing import Any, Callable, Sequence

import numpy as np

from salbo import Config, Infeasible, Observation


INVALID_SCORE = -1.0


@dataclass(frozen=True)
class BatchEvaluation:
    """Result of building and benchmarking one batch of candidate configs."""

    scores: np.ndarray  # shape (n_sizes, n_candidates); <= 0 indicates failure or predicate skip
    n_built: int
    n_valid: int
    results_filename: str | None
    returncode: int = 0


def read_scores_csv(results_filename: str, expected_cols: Sequence[str]) -> np.ndarray:
    """Read and validate benchmark GFLOPS scores from a TensileLite results CSV.

    Raises `ValueError` on missing file, empty CSV, missing expected columns, malformed rows,
    or non-float cell values.
    """
    if not results_filename or not os.path.isfile(results_filename):
        raise ValueError(f"Expected results CSV file does not exist: {results_filename}")

    with open(results_filename, "r", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        try:
            headers = [h.strip() for h in next(reader)]
        except StopIteration as exc:
            raise ValueError(f"Empty CSV results file: {results_filename}") from exc

        if not headers:
            raise ValueError(f"Missing CSV header row in results file: {results_filename}")

        col_indices: list[int] = []
        for solution_name in expected_cols:
            if solution_name not in headers:
                raise ValueError(
                    f"Missing expected result column '{solution_name}' in {results_filename}"
                )
            col_indices.append(headers.index(solution_name))

        rows: list[list[float]] = []
        for row_num, row in enumerate(reader, start=2):
            row_scores: list[float] = []
            for solution_name, col_idx in zip(expected_cols, col_indices):
                if col_idx >= len(row):
                    raise ValueError(
                        f"Malformed CSV row {row_num} in {results_filename}: "
                        f"missing column '{solution_name}'"
                    )
                try:
                    row_scores.append(float(row[col_idx]))
                except ValueError as exc:
                    raise ValueError(
                        f"Non-float value in {results_filename} row {row_num}, "
                        f"column '{solution_name}': {row[col_idx]!r}"
                    ) from exc
            rows.append(row_scores)

    if not rows:
        raise ValueError(f"No data rows found in results file: {results_filename}")

    return np.asarray(rows, dtype=np.float64)


def evaluate_solutions(
    candidates: Sequence[Config],
    *,
    solution_builder: Callable[[Sequence[Config]], Sequence[Any | None]],
    solution_namer: Callable[[Any], str],
    benchmark_runner: Callable[..., tuple[str, int]],
    source_path: str | None = None,
) -> BatchEvaluation:
    """Build TensileLite solutions for `candidates`, run `benchmark_runner`, and return scores."""
    converted = list(solution_builder(candidates))
    if len(converted) != len(candidates):
        raise ValueError(
            f"solution_builder returned {len(converted)} entries for {len(candidates)} candidates"
        )

    solutions: list[Any] = []
    solution_indices: list[int] = []
    for idx, sol in enumerate(converted):
        if sol is not None:
            sol.solIdx = idx
            solutions.append(sol)
            solution_indices.append(idx)

    if not solutions:
        empty = np.full((1, len(candidates)), INVALID_SCORE, dtype=np.float64)
        return BatchEvaluation(scores=empty, n_built=0, n_valid=0, results_filename=None)

    if source_path and os.path.isdir(source_path):
        shutil.rmtree(source_path)

    results_filename, returncode = benchmark_runner(solutions, isCached=False, buildOnly=False)
    rc = int(returncode) if returncode is not None else 0
    # TensileLite's benchmarkSolutions may drop invalid kernels from `solutions` in place during
    # KernelWriter; align scores using each surviving solution's original candidate index.
    surviving_indices = [int(getattr(sol, "solIdx", idx)) for idx, sol in enumerate(solutions)]
    if not solutions:
        empty = np.full((1, len(candidates)), INVALID_SCORE, dtype=np.float64)
        return BatchEvaluation(
            scores=empty,
            n_built=0,
            n_valid=0,
            results_filename=results_filename,
            returncode=rc,
        )
    expected_cols = [solution_namer(sol) for sol in solutions]
    if len(set(expected_cols)) != len(expected_cols):
        raise ValueError("Duplicate solution names detected in expected results columns")

    raw_scores = read_scores_csv(results_filename, expected_cols)
    if raw_scores.ndim == 1:
        raw_scores = raw_scores[None, :]

    n_sizes = raw_scores.shape[0]
    aligned = np.full((n_sizes, len(candidates)), INVALID_SCORE, dtype=np.float64)
    aligned[:, surviving_indices] = raw_scores

    valid_cols = int(np.sum(np.all(np.isfinite(aligned) & (aligned > 0.0), axis=0)))
    return BatchEvaluation(
        scores=aligned,
        n_built=len(solutions),
        n_valid=valid_cols,
        results_filename=results_filename,
        returncode=rc,
    )


def scores_to_outcomes(
    scores: np.ndarray,
    *,
    soo: bool,
    weights: Sequence[float] | None = None,
) -> list[Any]:
    """Convert an `(n_sizes, n_candidates)` GFLOPS matrix into SALBO `tell()` outcomes."""
    n_sizes, n_candidates = scores.shape
    weight_arr: np.ndarray | None = None
    if weights is not None:
        weight_arr = np.asarray(weights, dtype=np.float64)
        if weight_arr.size != n_sizes:
            raise ValueError(
                f"weights length ({weight_arr.size}) does not match problem sizes ({n_sizes})"
            )
        w_sum = float(np.sum(weight_arr))
        if w_sum <= 0.0:
            raise ValueError("weights must sum to a positive value")
        weight_arr = weight_arr / w_sum

    outcomes: list[Any] = []
    for col_idx in range(n_candidates):
        col = scores[:, col_idx]
        if not np.all(np.isfinite(col)):
            outcomes.append(Infeasible("non_finite_score"))
            continue
        if np.all(col <= 0.0):
            outcomes.append(Infeasible("build_or_bench_failed"))
            continue
        if np.any(col <= 0.0):
            outcomes.append(Infeasible("partial_size_failure"))
            continue

        if soo:
            scalar = float(np.dot(weight_arr, col)) if weight_arr is not None else float(np.mean(col))
            outcomes.append(scalar)
        else:
            outcomes.append(col.astype(np.float64))

    return outcomes


def portfolio_summary_score(
    feasible_observations: Sequence[Observation],
    *,
    soo: bool,
) -> float:
    """Compute scalar progress metric: mean best-per-size GFLOPS (portfolio) or best scalar (soo)."""
    if not feasible_observations:
        return 0.0
    mat = np.stack([obs.raw_score for obs in feasible_observations], axis=0)  # type: ignore[arg-type]
    if soo or mat.shape[1] == 1:
        return float(np.max(mat[:, 0]))
    return float(np.mean(np.max(mat, axis=0)))


def select_winners(
    feasible_observations: Sequence[Observation],
    *,
    soo: bool,
) -> list[Config]:
    """Select the winning candidate(s) from all feasible observations.

    - `soo=True`: returns `[best_config]` maximizing the scalar (or mean) GFLOPS.
    - `soo=False`: returns the deduplicated set of per-size argmax configs.
    """
    valid = [obs for obs in feasible_observations if obs.feasible and obs.raw_score is not None]
    if not valid:
        return []

    mat = np.stack([obs.raw_score for obs in valid], axis=0)  # type: ignore[arg-type]
    if soo or mat.shape[1] == 1:
        best_idx = int(np.argmax(mat.mean(axis=1)))
        return [dict(valid[best_idx].config)]

    winner_indices = sorted({int(np.argmax(mat[:, size_idx])) for size_idx in range(mat.shape[1])})
    return [dict(valid[idx].config) for idx in winner_indices]
