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
from salbotile.evaluation import scores_to_outcomes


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
