"""End-to-end workflow tests for `salbotile` (full-matrix, selective, verify-promotion, CLI)."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import yaml

from salbo import ChoiceParam, Infeasible, SearchSpace, canonical_key
from salbotile import SalboBackend, SalboBackendConfig
from salbotile.selective import ShapeSpec, run_selective_optimization


@dataclass
class _FakeSolution:
    name: str
    config: dict[str, Any]
    solIdx: int = -1


def _make_12_shape_gemm_benchmark():
    """Realistic 12-shape GEMM benchmark with tile specialization + hard register-spill cliffs."""
    space = SearchSpace(
        [
            ChoiceParam("mt0", [32, 64, 128, 256]),
            ChoiceParam("mt1", [32, 64, 128, 256]),
            ChoiceParam("du", [16, 32, 64]),
            ChoiceParam("pgr", [0, 1, 2]),
            ChoiceParam("lds1", [0, 1]),
        ]
    )
    shapes = [
        ShapeSpec(64, 1024, 1, 1024),
        ShapeSpec(64, 4096, 1, 2048),
        ShapeSpec(128, 2048, 1, 1024),
        ShapeSpec(128, 4096, 1, 2048),
        ShapeSpec(1024, 64, 1, 1024),
        ShapeSpec(4096, 64, 1, 2048),
        ShapeSpec(2048, 128, 1, 1024),
        ShapeSpec(4096, 128, 1, 2048),
        ShapeSpec(1024, 1024, 1, 1024),
        ShapeSpec(2048, 2048, 1, 2048),
        ShapeSpec(4096, 2048, 1, 2048),
        ShapeSpec(4096, 4096, 1, 4096),
    ]

    def oracle(cfg: dict[str, Any], shape: ShapeSpec) -> float | Infeasible:
        mt0, mt1, du, pgr, lds1 = cfg["mt0"], cfg["mt1"], cfg["du"], cfg["pgr"], cfg["lds1"]
        # Hard register-spill / LDS overflow cliff.
        if (mt0 * mt1 >= 256 * 128 and du == 64) or (mt0 == 256 and mt1 == 256 and lds1 == 1):
            return Infeasible("vgpr_spill")
        if shape.m <= 128 and shape.n >= 1024:
            ideal = (64, 128)
        elif shape.n <= 128 and shape.m >= 1024:
            ideal = (128, 64)
        else:
            ideal = (256, 64)
        dist = abs(np.log2(mt0) - np.log2(ideal[0])) + abs(np.log2(mt1) - np.log2(ideal[1]))
        score = 2000.0 / (1.0 + 0.55 * dist)
        score += 120.0 if du == 32 else (40.0 if du == 16 else 0.0)
        score += 80.0 if pgr == 2 else (30.0 if pgr == 1 else 0.0)
        score += 30.0 if lds1 == 1 else 0.0
        return float(score)

    return space, shapes, oracle


def test_workflow_selective_12_shapes_with_spills_cross_sweep_and_resume(tmp_path: Path) -> None:
    space, shapes, oracle = _make_12_shape_gemm_benchmark()
    oracle_mean = 2230.0
    spill_attempts: dict[tuple[Any, ...], int] = {}

    def evaluator(pairs):
        out = []
        for cfg, shape in pairs:
            res = oracle(cfg, shape)
            if isinstance(res, Infeasible):
                ck = canonical_key(cfg)
                spill_attempts[ck] = spill_attempts.get(ck, 0) + 1
            out.append(res)
        return out

    store_path = tmp_path / "step-00__salbo_sel.jsonl"
    cfg = SalboBackendConfig.from_dict(
        {
            "budget": 144,
            "batch_size": 16,
            "n_init": 16,
            "selective_shapes": True,
            "compile_cost": 3.0,
            "seed": 42,
            "n_estimators": 32,
            "verbose": False,
        }
    )
    summary = run_selective_optimization(space, shapes, evaluator, cfg, store_path=store_path)

    assert summary.total_pair_evals >= 144
    assert summary.mean_best_gflops >= 0.95 * oracle_mean
    # Cross-shape transfer: total pair evals must be > 2x unique compiled kernels.
    assert summary.total_pair_evals > 2 * summary.unique_compiled_kernels
    # Spilling configs must NEVER be retried across shapes.
    assert spill_attempts and all(cnt == 1 for cnt in spill_attempts.values())

    # Resume with extended budget preserves prior observations and never regresses mean best.
    cfg_resume = SalboBackendConfig.from_dict(
        {
            "budget": 176,
            "batch_size": 16,
            "n_init": 16,
            "selective_shapes": True,
            "compile_cost": 3.0,
            "resume": True,
            "seed": 42,
            "n_estimators": 32,
            "verbose": False,
        }
    )
    summary2 = run_selective_optimization(space, shapes, evaluator, cfg_resume, store_path=store_path)
    assert summary2.total_pair_evals >= 176
    assert summary2.mean_best_gflops >= summary.mean_best_gflops - 1e-6


def test_workflow_selective_backend_with_verification_failure_and_runner_up_promotion(tmp_path: Path) -> None:
    """When the top winner fails final verification on one shape, SalboBackend promotes runner-up."""
    shapes = [ShapeSpec(64, 1024, 1, 1024), ShapeSpec(1024, 64, 1, 1024), ShapeSpec(2048, 2048, 1, 2048)]
    fork_params = {"mt0": [64, 128, 256], "mt1": [64, 128], "du": [16, 32]}

    # (256, 128, 32) looks fastest during search, but fails strict verification!
    flaky_key = canonical_key({"mt0": 256, "mt1": 128, "du": 32})

    def pair_eval(pairs):
        out = []
        for cfg, shape in pairs:
            if canonical_key(cfg) == flaky_key:
                out.append(5000.0)
            elif cfg["mt0"] == 64 and cfg["mt1"] == 64 and cfg["du"] == 16:
                out.append(Infeasible("compile_failed"))
            else:
                out.append(1000.0 + 4.0 * cfg["mt0"] + 2.0 * cfg["mt1"] + 10.0 * cfg["du"] + 0.01 * shape.m)
        return out

    verify_calls: list[list[str]] = []

    def fake_builder(candidates, **_kwargs):
        return [_FakeSolution(name=f"sol_{c['mt0']}_{c['mt1']}_{c['du']}", config=dict(c)) for c in candidates]

    def fake_benchmark_runner(solutions, **_kwargs):
        verify_calls.append([s.name for s in solutions])
        csv_path = tmp_path / f"verify_{len(verify_calls)}.csv"
        has_flaky = any(canonical_key(s.config) == flaky_key for s in solutions)
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["ProblemSize"] + [s.name for s in solutions])
            for sh in shapes:
                row = [f"{sh.m}x{sh.n}x{sh.k}"]
                for s in solutions:
                    # Simulate validation failure (-1.0) on flaky winner during verification.
                    row.append("-1.0" if canonical_key(s.config) == flaky_key else "2100.0")
                w.writerow(row)
        # Non-zero exit code when any solution fails verification, 0 when all pass.
        return str(csv_path), (1 if has_flaky else 0)

    step = SimpleNamespace(
        forkParams=fork_params,
        constantParams={"KernelLanguage": "Assembly"},
        paramGroups=[],
        problemSizes=SimpleNamespace(problems=[SimpleNamespace(sizes=[s.m, s.n, s.batch, s.k]) for s in shapes]),
    )
    bcfg = {
        "benchmarkStep": step,
        "problemType": SimpleNamespace(state={"OperationType": "GEMM"}),
        "assembler": object(),
        "debugConfig": SimpleNamespace(splitGSU=False),
        "isaInfoMap": {(11, 0, 0): object()},
        "sourcePath": str(tmp_path / "src"),
        "rootPath": str(tmp_path),
        "configName": "verify_promo",
        "totalBenchmarkSteps": 1,
        "benchmarkStepIdx": 0,
    }

    backend = SalboBackend(
        solution_validator=lambda *_a, **_kw: True,
        solution_builder=fake_builder,
        solution_namer=lambda sol, debug_cfg=None: sol.name,
        selective_evaluator=pair_eval,
    )
    backend.run(
        backend_config={
            "budget": 36,
            "batch_size": 12,
            "n_init": 12,
            "selective_shapes": True,
            "n_elements_to_validate": 128,
            "seed": 7,
            "n_estimators": 16,
            "verbose": False,
        },
        benchmark_config=bcfg,
        benchmark_runner=fake_benchmark_runner,
    )

    # First pass caught flaky winner; second pass promoted clean runner-up and passed!
    assert len(verify_calls) >= 2
    assert "sol_256_128_32" in verify_calls[0]
    assert "sol_256_128_32" not in verify_calls[-1]
    assert len(verify_calls[-1]) >= 1


def test_workflow_full_matrix_single_shape_and_persistent_runner_default(tmp_path: Path) -> None:
    # Real backend without mock hooks defaults to persistent runner; mock hooks default to injected runner.
    assert SalboBackend()._use_persistent_runner is True
    assert SalboBackend(solution_builder=lambda *a, **kw: [])._use_persistent_runner is False

    shape = ShapeSpec(1024, 1024, 1, 1024)
    fork_params = {"tile": [32, 64, 128], "du": [16, 32], "pgr": [0, 1, 2]}
    calls = 0

    def fake_builder(candidates, **_kwargs):
        out = []
        for c in candidates:
            # Simulate compile failure on tile=128 & pgr=0.
            if c["tile"] == 128 and c["pgr"] == 0:
                out.append(None)
            else:
                out.append(_FakeSolution(name=f"s_{c['tile']}_{c['du']}_{c['pgr']}", config=dict(c)))
        return out

    def fake_runner(solutions, **_kwargs):
        nonlocal calls
        calls += 1
        csv_path = tmp_path / f"full_{calls}.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["ProblemSize"] + [s.name for s in solutions])
            row = ["1024x1024x1024"]
            for s in solutions:
                c = s.config
                row.append(f"{1000.0 + 10.0 * c['tile'] + 5.0 * c['du'] + 80.0 * c['pgr']:.1f}")
            w.writerow(row)
        return str(csv_path), 0

    step = SimpleNamespace(
        forkParams=fork_params,
        constantParams={"KernelLanguage": "Assembly"},
        paramGroups=[],
        problemSizes=SimpleNamespace(problems=[SimpleNamespace(sizes=[shape.m, shape.n, shape.batch, shape.k])]),
    )
    bcfg = {
        "benchmarkStep": step,
        "problemType": SimpleNamespace(state={"OperationType": "GEMM"}),
        "assembler": object(),
        "debugConfig": SimpleNamespace(splitGSU=False),
        "isaInfoMap": {(11, 0, 0): object()},
        "sourcePath": str(tmp_path / "src"),
        "rootPath": str(tmp_path),
        "configName": "full_1shape",
        "totalBenchmarkSteps": 1,
        "benchmarkStepIdx": 0,
    }
    backend = SalboBackend(
        solution_validator=lambda *_a, **_kw: True,
        solution_builder=fake_builder,
        solution_namer=lambda sol, debug_cfg=None: sol.name,
    )
    backend.run(
        backend_config={
            "budget": 16,
            "batch_size": 8,
            "n_init": 8,
            "selective_shapes": True,  # 1 shape automatically runs full-matrix path
            "seed": 3,
            "n_estimators": 16,
            "verbose": False,
        },
        benchmark_config=bcfg,
        benchmark_runner=fake_runner,
    )
    assert calls >= 2  # at least search batches + final verification pass


def test_workflow_cli_dry_run_across_arches_dtypes_and_error_exits(tmp_path: Path) -> None:
    out_dir = tmp_path / "dry_cdna"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "salbotile.cli",
            "--arch",
            "gfx942",
            "--dtype",
            "fp32",
            "--trans",
            "NT",
            "--shapes",
            "1024,1024,1024",
            "2048,2048,2048",
            "--bias",
            "--activation",
            "silu",
            "--dry-run",
            "--out",
            str(out_dir),
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    generated = yaml.safe_load((out_dir / "auto_tune.yaml").read_text(encoding="utf-8"))
    prob = generated["BenchmarkProblems"][0][0]
    assert prob["DataType"] == "s" and prob["TransposeA"] is False and prob["TransposeB"] is True
    assert prob["UseBias"] == 1 and prob["ActivationType"] == "silu"

    # Invalid dtype exits non-zero cleanly.
    bad = subprocess.run(
        [sys.executable, "-m", "salbotile.cli", "--arch", "gfx1100", "--dtype", "fp999", "--shapes", "256", "--dry-run"],
        text=True,
        capture_output=True,
        check=False,
    )
    assert bad.returncode != 0


def test_workflow_yaml_extension_forwards_device_to_env(tmp_path: Path, monkeypatch) -> None:
    """Custom-YAML mode must forward GlobalParameters.Device (or --device) to SALBOTILE_DEVICE."""
    import os
    import types
    import salbotile.cli as cli_mod

    cfg_yaml = tmp_path / "custom.yaml"
    cfg_yaml.write_text(
        yaml.safe_dump({"GlobalParameters": {"Device": 1}, "BenchmarkProblems": []}),
        encoding="utf-8",
    )
    captured: dict[str, Any] = {}

    class _FakeTensileMod:
        @staticmethod
        def main() -> None:
            captured["device_env"] = os.environ.get("SALBOTILE_DEVICE")
            captured["argv"] = list(sys.argv)

    monkeypatch.delenv("SALBOTILE_DEVICE", raising=False)
    monkeypatch.setattr(cli_mod, "_bootstrap_tensile_paths", lambda _p: None)
    monkeypatch.setattr(cli_mod, "register_backend", lambda _n: None)
    fake_pkg = types.ModuleType("Tensile")
    fake_pkg.Tensile = _FakeTensileMod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "Tensile", fake_pkg)

    cli_mod._run_yaml_extension([str(cfg_yaml), str(tmp_path / "out")])
    assert captured["device_env"] == "1"

    # Explicit --device on CLI takes precedence over YAML GlobalParameters.Device.
    monkeypatch.delenv("SALBOTILE_DEVICE", raising=False)
    cli_mod._run_yaml_extension(["--device", "2", str(cfg_yaml), str(tmp_path / "out2")])
    assert captured["device_env"] == "2"
