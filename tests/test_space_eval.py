"""Module contract and failure-mode tests for `salbotile.config`, `space`, and `evaluation`."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from salbo import ChoiceParam, CompoundParam, Infeasible, IntParam, Observation
from salbotile import (
    SalboBackendConfig,
    build_search_space,
    expand_param_groups,
    read_scores_csv,
    select_winners,
)
from salbotile.evaluation import evaluate_solutions, scores_to_outcomes


def test_config_parsing_defaults_and_invalid_values() -> None:
    cfg = SalboBackendConfig.from_dict({"budget": 64, "batch_size": 8, "soo": True})
    assert cfg.budget == 64 and cfg.batch_size == 8
    assert cfg.resolved_mode == "mean"
    assert cfg.resolved_n_init == 8

    cfg_port = SalboBackendConfig.from_dict({"soo": False, "acquisition_mode": "min"})
    assert cfg_port.resolved_mode == "min"

    for bad in (
        {"budget": 0},
        {"batch_size": 0},
        {"batch_strategy": "bogus"},
        {"acquisition_mode": "median"},
        {"compile_cost": 0.0},
    ):
        with pytest.raises(ValueError):
            SalboBackendConfig.from_dict(bad)


def test_expand_param_groups_and_search_space_typing() -> None:
    fork = {
        "DepthU": [16, 32, 64, 128],
        "VectorWidthA": [1, 2, 4],
        "Transpose": [True, False],
    }
    const = {"UseBeta": True}
    groups = [
        [{"SingleKey": 7}],
        [
            {"MacroTile0": 64, "MacroTile1": 64},
            {"MacroTile0": 128, "MacroTile1": 64},
            {"MacroTile0": 128, "MacroTile1": 128},
        ],
    ]
    merged_fork, merged_const = expand_param_groups(fork, const, groups)
    assert merged_const["SingleKey"] == 7
    assert "group_1" in merged_fork and "group_0" not in merged_fork

    space = build_search_space(merged_fork)
    by_name = {p.name: p for p in space.params}
    assert isinstance(by_name["DepthU"], IntParam) and by_name["DepthU"].log is True
    assert isinstance(by_name["VectorWidthA"], IntParam) and by_name["VectorWidthA"].log is False
    assert isinstance(by_name["Transpose"], ChoiceParam)
    assert isinstance(by_name["group_1"], CompoundParam)


def test_read_scores_csv_valid_and_failure_modes(tmp_path: Path) -> None:
    csv_path = tmp_path / "scores.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["ProblemSize", "sol_a", "sol_b"])
        w.writerow(["1024x1024", "12000.5", "15000.0"])
        w.writerow(["2048x2048", "24000.0", "-1.0"])

    arr = read_scores_csv(str(csv_path), ["sol_a", "sol_b"])
    assert arr.shape == (2, 2)
    assert np.isclose(arr[0, 1], 15000.0) and np.isclose(arr[1, 1], -1.0)

    # Missing file, empty file, missing column, and non-numeric cell must all raise ValueError.
    with pytest.raises(ValueError):
        read_scores_csv(str(tmp_path / "does_not_exist.csv"), ["sol_a"])

    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        read_scores_csv(str(empty), ["sol_a"])

    with pytest.raises(ValueError):
        read_scores_csv(str(csv_path), ["missing_col"])

    bad_float = tmp_path / "bad.csv"
    bad_float.write_text("ProblemSize,sol_a\n1024x1024,not_a_number\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_scores_csv(str(bad_float), ["sol_a"])


def test_scores_to_outcomes_and_winner_selection_with_failures() -> None:
    scores = np.array(
        [
            [100.0, 200.0, -1.0],
            [300.0, 150.0, -1.0],
        ],
        dtype=np.float64,
    )
    moo = scores_to_outcomes(scores, soo=False)
    assert isinstance(moo[2], Infeasible)
    assert np.allclose(moo[0], [100.0, 300.0]) and np.allclose(moo[1], [200.0, 150.0])

    soo = scores_to_outcomes(scores, soo=True, weights=[0.25, 0.75])
    assert isinstance(soo[2], Infeasible)
    assert np.isclose(float(soo[0]), 0.25 * 100.0 + 0.75 * 300.0)

    obs = [
        Observation(config={"id": 0}, context=None, feasible=True, raw_score=np.array([100.0, 300.0]), loss=np.array([-100.0, -300.0])),
        Observation(config={"id": 1}, context=None, feasible=True, raw_score=np.array([200.0, 150.0]), loss=np.array([-200.0, -150.0])),
        Observation(config={"id": 2}, context=None, feasible=False, raw_score=None, loss=None, reason="validation_failed"),
    ]
    # Per-size portfolio selects both specialists (id=1 for size 0, id=0 for size 1).
    winners = select_winners(obs, soo=False)
    assert {w["id"] for w in winners} == {0, 1}
    # SOO selects the single best scalar winner.
    assert select_winners(obs, soo=True) == [{"id": 0}]
    # All-infeasible returns empty cleanly.
    assert select_winners([obs[2]], soo=False) == []


def test_evaluate_solutions_handles_inplace_kernel_writer_drops(tmp_path) -> None:
    """When TensileLite's KernelWriter mutates `solutions` in place to drop invalid kernels, alignment holds."""

    class _Sol:
        def __init__(self, name: str) -> None:
            self.name = name
            self.solIdx = -1

    csv_path = tmp_path / "00_Final.csv"

    def _runner(sols, **_kwargs):
        # Simulate KernelWriter dropping candidate 1 in place before benchmarking.
        sols.pop(1)
        csv_path.write_text("SizeI,sol_0,sol_2\n128,100.0,300.0\n256,150.0,350.0\n")
        return str(csv_path), 0

    ev = evaluate_solutions(
        [{"id": 0}, {"id": 1}, {"id": 2}],
        solution_builder=lambda cfgs: [_Sol(f"sol_{c['id']}") for c in cfgs],
        solution_namer=lambda s: s.name,
        benchmark_runner=_runner,
    )
    assert ev.scores.shape == (2, 3)
    assert np.allclose(ev.scores[:, 0], [100.0, 150.0])
    assert np.allclose(ev.scores[:, 1], [-1.0, -1.0])
    assert np.allclose(ev.scores[:, 2], [300.0, 350.0])
    assert ev.n_built == 2 and ev.n_valid == 2
    assert ev.returncode == 0


def test_evaluate_solutions_propagates_nonzero_returncode_for_validation_failures(tmp_path) -> None:
    """BatchEvaluation propagates tensilelite-client returncode so predicate skips (rc=0) stay distinct from validation failures (rc>0)."""

    class _Sol:
        def __init__(self, name: str) -> None:
            self.name = name
            self.solIdx = -1

    csv_path = tmp_path / "00_Final.csv"

    def _runner_rc(rc: int):
        def _run(sols, **_kwargs):
            csv_path.write_text("SizeI,sol_0,sol_1\n128,100.0,-1.0\n256,150.0,350.0\n")
            return str(csv_path), rc

        return _run

    ev_ok = evaluate_solutions(
        [{"id": 0}, {"id": 1}],
        solution_builder=lambda cfgs: [_Sol(f"sol_{c['id']}") for c in cfgs],
        solution_namer=lambda s: s.name,
        benchmark_runner=_runner_rc(0),
    )
    assert ev_ok.returncode == 0
    assert bool(np.any(ev_ok.scores[:, 1] > 0.0))

    ev_fail = evaluate_solutions(
        [{"id": 0}, {"id": 1}],
        solution_builder=lambda cfgs: [_Sol(f"sol_{c['id']}") for c in cfgs],
        solution_namer=lambda s: s.name,
        benchmark_runner=_runner_rc(36),
    )
    assert ev_fail.returncode == 36
