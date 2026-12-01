"""SalboBackend: drop-in TensileLite OptimizationBackend powered by SALBO."""

from __future__ import annotations

import functools
import os
from pathlib import Path
import time
from typing import Any, Callable, Mapping

import numpy as np

from salbo import (
    AutoSearch,
    BatchSelector,
    JsonlStore,
    LaplaceFeasibility,
    Optimizer,
    PortfolioEI,
    RandomForestSurrogate,
)

from .config import SalboBackendConfig
from .evaluation import (
    evaluate_solutions,
    portfolio_summary_score,
    scores_to_outcomes,
    select_winners,
)
from .runner import SelectiveTensileRunner
from .selective import PairEvaluator, ShapeSpec, run_selective_optimization
from .space import (
    build_search_space,
    expand_param_groups,
    generate_solutions,
    validate_solution_candidate,
)

# Guard Tensile imports so the package can be unit-tested cleanly without a ROCm/Tensile install.
try:
    from Tensile.Common import print1, printExit, printWarning
    from Tensile.Common.GlobalParameters import globalParameters
    from Tensile.SolutionStructs.Naming import getSolutionNameMin
    from Tensile.backends.base import BackendFactory, OptimizationBackend
except ImportError:  # pragma: no cover - standalone usage outside TensileLite
    globalParameters: dict[str, Any] = {}

    def print1(msg: str) -> None:
        print(msg, flush=True)

    def printWarning(msg: str) -> None:
        print(f"Warning: {msg}", flush=True)

    def printExit(msg: str) -> None:
        raise RuntimeError(msg)

    def getSolutionNameMin(solution: Any, split_gsu: bool) -> str:
        return str(getattr(solution, "name", solution))

    BackendFactory = None

    class OptimizationBackend:  # type: ignore[no-redef]
        pass


REQUIRED_BENCHMARK_KEYS = (
    "benchmarkStep",
    "problemType",
    "assembler",
    "debugConfig",
    "isaInfoMap",
)


def _ensure_tensile_bindings() -> None:
    """Bind TensileLite runtime symbols lazily so `--tensile-path` works without PYTHONPATH."""
    global BackendFactory, globalParameters, getSolutionNameMin, print1, printExit, printWarning
    if BackendFactory is not None:
        return
    from Tensile.Common import (
        print1 as _p1,
        printExit as _pe,
        printWarning as _pw,
    )
    from Tensile.Common.GlobalParameters import globalParameters as _gp
    from Tensile.SolutionStructs.Naming import getSolutionNameMin as _gsnm
    from Tensile.backends.base import BackendFactory as _bf

    print1 = _p1
    printExit = _pe
    printWarning = _pw
    globalParameters = _gp
    getSolutionNameMin = _gsnm
    BackendFactory = _bf


def register_backend(name: str = "salbotile") -> None:
    """Register `SalboBackend` with TensileLite's `BackendFactory`."""
    try:
        _ensure_tensile_bindings()
        from Tensile.backends.base import OptimizationBackend as RealOptimizationBackend
    except ImportError as exc:
        raise RuntimeError(
            "TensileLite is not importable; pass --tensile-path or set TENSILELITE_DIR."
        ) from exc
    assert BackendFactory is not None
    backend_cls: type = SalboBackend
    if not issubclass(SalboBackend, RealOptimizationBackend):
        class _RegisteredSalboBackend(SalboBackend, RealOptimizationBackend):
            pass
        backend_cls = _RegisteredSalboBackend
    BackendFactory.register(name.strip().lower(), backend_cls)


class SalboBackend(OptimizationBackend):
    """TensileLite OptimizationBackend using SALBO (Batch SMAC + Laplace-EIC + SAEA).

    Works across any TensileLite YAML problem (any architecture, data type, layout, epilogue,
    or parameter group) without architecture-specific performance models.
    """

    def __init__(
        self,
        *,
        solution_validator: Callable[..., bool] | None = None,
        solution_builder: Callable[..., list[Any | None]] | None = None,
        solution_namer: Callable[[Any, Any], str] | None = None,
        selective_evaluator: PairEvaluator | None = None,
        use_persistent_runner: bool | None = None,
    ) -> None:
        # Dependency injection hooks keep unit testing clean without monkeypatching internals.
        self._solution_validator = solution_validator or validate_solution_candidate
        self._solution_builder = solution_builder or generate_solutions
        self._solution_namer = solution_namer or (
            lambda sol, debug_cfg: getSolutionNameMin(sol, debug_cfg.splitGSU)
        )
        self._selective_evaluator = selective_evaluator
        # Default to the persistent runner in real TensileLite runs, while unit tests that inject
        # custom builder/runner hooks stay on the injected `benchmark_runner` path.
        self._use_persistent_runner = (
            (solution_builder is None and selective_evaluator is None)
            if use_persistent_runner is None
            else bool(use_persistent_runner)
        )

    def supports_solution_pool(self) -> bool:
        """Return False: SALBO generates candidates adaptively rather than from a static pool."""
        return False

    def run(
        self,
        backend_config: dict[str, Any],
        benchmark_config: dict[str, Any],
        benchmark_runner: Callable[..., tuple[str, int]],
        cacheValid: bool = False,
        buildOnly: bool = False,
    ) -> None:
        """Run the SALBO optimization loop and TensileLite's post-optimization verification pass."""
        if cacheValid:
            printWarning("SalboBackend: cacheValid is not supported; running with cacheValid=False")
        if buildOnly:
            printWarning("SalboBackend: buildOnly is not supported; running full benchmark")

        self._validate_benchmark_config(benchmark_config)
        cfg = SalboBackendConfig.from_dict(backend_config)

        benchmark_step = benchmark_config["benchmarkStep"]
        problem_type = benchmark_config["problemType"]
        assembler = benchmark_config["assembler"]
        debug_config = benchmark_config["debugConfig"]
        isa_info_map = benchmark_config["isaInfoMap"]
        source_path = benchmark_config.get("sourcePath")

        fork_params, constant_params = expand_param_groups(
            benchmark_step.forkParams,
            benchmark_step.constantParams,
            benchmark_step.paramGroups,
        )

        validator = functools.partial(
            self._solution_validator,
            problem_type=problem_type,
            constant_params=constant_params,
            assembler=assembler,
            debug_config=debug_config,
            isa_info_map=isa_info_map,
        )
        builder = functools.partial(
            self._solution_builder,
            problem_type=problem_type,
            constant_params=constant_params,
            assembler=assembler,
            debug_config=debug_config,
            isa_info_map=isa_info_map,
        )
        namer = functools.partial(self._solution_namer, debug_cfg=debug_config)

        root = Path(benchmark_config.get("rootPath", "."))
        step_idx = int(benchmark_config.get("benchmarkStepIdx", 0))
        store_path = root / f"step-{step_idx:02d}__salbo.jsonl"
        log_path = self._resolve_log_path(root, benchmark_config)

        def log_line(msg: str) -> None:
            if cfg.verbose:
                print1(msg)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(log_path, "a", encoding="utf-8") as handle:
                handle.write(msg + "\n")

        space = build_search_space(
            fork_params,
            validator=validator,
            defaults=cfg.param_defaults,
        )

        if cfg.selective_shapes:
            shapes = self._extract_shapes(benchmark_step)
            if len(shapes) >= 2:
                owned_runner = None
                if self._selective_evaluator is not None:
                    pair_eval = self._selective_evaluator
                else:
                    owned_runner = self._build_selective_runner(
                        root=root,
                        step_idx=step_idx,
                        benchmark_step=benchmark_step,
                        problem_type=problem_type,
                        constant_params=constant_params,
                        assembler=assembler,
                        debug_config=debug_config,
                        isa_info_map=isa_info_map,
                        runner_bin=cfg.runner_bin,
                        search_validate_elements=(
                            128 if cfg.n_elements_to_validate < 0 else min(128, cfg.n_elements_to_validate)
                        ),
                    )
                    pair_eval = owned_runner
                try:
                    summary = run_selective_optimization(
                        space,
                        shapes,
                        pair_eval,
                        cfg,
                        store_path=store_path,
                        log_fn=log_line,
                    )
                finally:
                    if owned_runner is not None:
                        owned_runner.close()
                if not summary.winners:
                    printExit("SalboBackend: No feasible solutions found during selective optimization")
                    return
                log_line(
                    f"# SalboBackend: Verification pass on {len(summary.winners)} winning solution(s) "
                    f"(NumElementsToValidate={cfg.n_elements_to_validate})"
                )
                self._verify_winners(
                    summary.winners,
                    n_elements_to_validate=cfg.n_elements_to_validate,
                    builder=builder,
                    namer=namer,
                    benchmark_runner=benchmark_runner,
                    source_path=source_path,
                    ranked_per_shape=summary.ranked_per_shape,
                )
                return

        if not cfg.resume and store_path.exists():
            store_path.unlink()
        store = JsonlStore(store_path)

        opt = Optimizer(
            space,
            minimize=False,
            surrogate=RandomForestSurrogate(
                n_estimators=cfg.n_estimators,
                min_samples_leaf=cfg.min_samples_leaf,
                log_transform=True,
                n_jobs=cfg.n_jobs,
            ),
            feasibility=LaplaceFeasibility(
                n_estimators=cfg.n_estimators,
                min_samples_leaf=cfg.min_samples_leaf,
                prior=cfg.laplace_prior,
                n_jobs=cfg.n_jobs,
            ),
            acquisition=PortfolioEI(xi=cfg.xi, mode=cfg.resolved_mode),
            search=AutoSearch(
                exact_threshold=cfg.exact_threshold,
                pop_size=cfg.saea_pop_size,
                n_gens=cfg.saea_n_gens,
                mut_rate=cfg.saea_mut_rate,
            ),
            batch=BatchSelector(strategy=cfg.batch_strategy),
            store=store,
            n_init=cfg.resolved_n_init,
            seed=cfg.seed,
        )

        start_wall = time.perf_counter()
        if opt.observations:
            log_line(
                f"# SalboBackend: Resumed {len(opt.observations)} prior observations from {store_path}"
            )
        log_line(
            f"# SalboBackend: Starting optimization (budget={cfg.budget}, batch_size={cfg.batch_size}, "
            f"soo={cfg.soo}, mode={cfg.resolved_mode}, seed={cfg.seed})"
        )

        best_metric = portfolio_summary_score(opt.feasible_observations, soo=cfg.soo)
        stagnant_batches = 0
        batch_num = 0

        # Use the persistent salbotile_runner for full-matrix search (unless disabled for unit
        # tests that inject mock hooks).
        full_shapes = self._extract_shapes(benchmark_step)
        persistent_full_runner: SelectiveTensileRunner | None = None
        if full_shapes and self._use_persistent_runner and self._selective_evaluator is None:
            persistent_full_runner = self._build_selective_runner(
                root=root,
                step_idx=step_idx,
                benchmark_step=benchmark_step,
                problem_type=problem_type,
                constant_params=constant_params,
                assembler=assembler,
                debug_config=debug_config,
                isa_info_map=isa_info_map,
                runner_bin=cfg.runner_bin,
                search_validate_elements=(
                    128 if cfg.n_elements_to_validate < 0 else min(128, cfg.n_elements_to_validate)
                ),
            )
            log_line(
                f"# SalboBackend: Using persistent runner '{persistent_full_runner._server.runner_bin}' "
                f"for full-matrix search"
            )

        try:
            while len(opt.observations) < cfg.budget:
                remaining = cfg.budget - len(opt.observations)
                step = min(cfg.batch_size, remaining)
                batch = opt.ask(step)
                if not batch:
                    log_line("# SalboBackend: Search space exhausted before budget reached.")
                    break

                batch_num += 1
                t_batch = time.perf_counter()
                try:
                    if persistent_full_runner is not None:
                        ev = persistent_full_runner.evaluate_full_batch(batch, full_shapes)
                    else:
                        ev = evaluate_solutions(
                            batch,
                            solution_builder=builder,
                            solution_namer=namer,
                            benchmark_runner=benchmark_runner,
                            source_path=source_path,
                        )
                except ValueError as exc:
                    printExit(f"SalboBackend: {exc}")
                    return

                outcomes = scores_to_outcomes(ev.scores, soo=cfg.soo, weights=cfg.weights)
                opt.tell(batch, outcomes)

                metric = portfolio_summary_score(opt.feasible_observations, soo=cfg.soo)
                elapsed_batch = time.perf_counter() - t_batch
                elapsed_total = time.perf_counter() - start_wall
                log_line(
                    f"# SalboBackend: batch {batch_num} | evals {len(opt.observations)}/{cfg.budget} "
                    f"| built {ev.n_built}/{len(batch)} | valid {ev.n_valid}/{len(batch)} "
                    f"| score {metric:.2f} GFLOPS | {elapsed_batch:.1f}s (total {elapsed_total:.1f}s)"
                )

                rel_gain = (metric - best_metric) / max(best_metric, 1e-12)
                if metric > best_metric and rel_gain > cfg.tol:
                    best_metric = metric
                    stagnant_batches = 0
                else:
                    stagnant_batches += 1
                    if cfg.patience > 0 and stagnant_batches >= cfg.patience:
                        log_line(
                            f"# SalboBackend: Early stopping after {stagnant_batches} batches "
                            f"without >{cfg.tol:.4f} relative improvement."
                        )
                        break
        finally:
            if persistent_full_runner is not None:
                persistent_full_runner.close()

        if len(opt.feasible_observations) >= opt.min_feasible_for_model:
            imps = opt.feature_importances()[:8]
            if imps:
                formatted = ", ".join(f"{name}={val:.3f}" for name, val in imps)
                log_line(f"# SalboBackend: top influential features: {formatted}")

        winners = select_winners(opt.feasible_observations, soo=cfg.soo)
        if not winners:
            printExit("SalboBackend: No feasible solutions found during optimization")
            return

        log_line(
            f"# SalboBackend: Verification pass on {len(winners)} winning solution(s) "
            f"(NumElementsToValidate={cfg.n_elements_to_validate})"
        )
        self._verify_winners(
            winners,
            n_elements_to_validate=cfg.n_elements_to_validate,
            builder=builder,
            namer=namer,
            benchmark_runner=benchmark_runner,
            source_path=source_path,
        )

    @staticmethod
    def _extract_shapes(benchmark_step: Any) -> list[ShapeSpec]:
        problem_sizes = getattr(benchmark_step, "problemSizes", None)
        problems = getattr(problem_sizes, "problems", None) or []
        shapes: list[ShapeSpec] = []
        for prob in problems:
            sizes = getattr(prob, "sizes", prob)
            shapes.append(ShapeSpec.from_tensile_size(sizes))
        return shapes

    @staticmethod
    def _build_selective_runner(
        *,
        root: Path,
        step_idx: int,
        benchmark_step: Any,
        problem_type: Any,
        constant_params: Mapping[str, Any],
        assembler: Any,
        debug_config: Any,
        isa_info_map: Mapping[Any, Any],
        runner_bin: str | None = None,
        search_validate_elements: int = 32,
    ) -> SelectiveTensileRunner:
        from Tensile.Common.Architectures import isaToGfx

        isa = next(iter(isa_info_map.keys()))
        gfx_name = isaToGfx(isa)
        env_dev = os.environ.get("SALBOTILE_DEVICE")
        if env_dev is not None and env_dev.strip():
            device_id = int(env_dev)
        else:
            device_id = int(globalParameters.get("Device", 0))
        jobs = int(globalParameters.get("CpuThreads", 4))
        if jobs <= 0:
            jobs = 4
        warmup = int(globalParameters.get("NumWarmups", 5) or 5)
        iters = int(globalParameters.get("EnqueuesPerSync", 10) or 10)
        return SelectiveTensileRunner(
            work_dir=root / f"step-{step_idx:02d}__salbo_selective",
            benchmark_step=benchmark_step,
            problem_type=problem_type,
            constant_params=constant_params,
            assembler=assembler,
            debug_config=debug_config,
            isa_info_map=isa_info_map,
            gfx_name=gfx_name,
            device_id=device_id,
            jobs=jobs,
            runner_bin=runner_bin,
            warmup=warmup,
            iters=iters,
            search_validate_elements=search_validate_elements,
        )

    @staticmethod
    def _validate_benchmark_config(benchmark_config: Mapping[str, Any]) -> None:
        missing = [k for k in REQUIRED_BENCHMARK_KEYS if benchmark_config.get(k) is None]
        if missing:
            raise ValueError(
                f"SalboBackend: Missing required benchmark_config keys: {', '.join(missing)}"
            )

    @staticmethod
    def _resolve_log_path(root: Path, benchmark_config: Mapping[str, Any]) -> Path:
        cfg_name = str(benchmark_config.get("configName", "salbo"))
        total_steps = int(benchmark_config.get("totalBenchmarkSteps", 1))
        step_idx = int(benchmark_config.get("benchmarkStepIdx", 0))
        if total_steps == 1:
            return root / f"{cfg_name}-optimization.log"
        return root / f"cfg-{cfg_name}__step-{step_idx:02d}__optimization.log"

    @staticmethod
    def _verify_winners(
        winners: list[dict[str, Any]],
        *,
        n_elements_to_validate: int,
        builder: Callable[[list[dict[str, Any]]], list[Any | None]],
        namer: Callable[[Any], str],
        benchmark_runner: Callable[..., tuple[str, int]],
        source_path: str | None,
        ranked_per_shape: Mapping[Any, Sequence[dict[str, Any]]] | None = None,
    ) -> None:
        """Re-run winners with Tensile's validation count, dropping failures and promoting runner-ups."""
        from salbo import canonical_key

        had_netv = "NumElementsToValidate" in globalParameters
        original_netv = globalParameters.get("NumElementsToValidate")
        try:
            globalParameters["NumElementsToValidate"] = n_elements_to_validate
            ev = evaluate_solutions(
                winners,
                solution_builder=builder,
                solution_namer=namer,
                benchmark_runner=benchmark_runner,
                source_path=source_path,
            )
            # When tensilelite-client exits with returncode == 0 (zero validation failures), `-1.0`
            # entries are clean runtime predicate skips on incompatible shapes (e.g. a split-K or
            # large-tile specialist); preserve every specialist that ran validly on >= 1 shape.
            if ev.returncode == 0:
                passed_mask = np.any(np.isfinite(ev.scores) & (ev.scores > 0.0), axis=0)
            else:
                passed_mask = np.all(np.isfinite(ev.scores) & (ev.scores > 0.0), axis=0)
            n_passed = int(np.sum(passed_mask))
            failed_keys = {
                canonical_key(winners[i]) for i in range(len(winners)) if not passed_mask[i]
            }
            surviving = [winners[i] for i in np.where(passed_mask)[0]]
            surviving_keys = {canonical_key(c) for c in surviving}

            # If any shape's primary winner failed verification, promote its highest-ranked
            # runner-up from search history so that shape keeps a strong tailored kernel.
            promoted: list[dict[str, Any]] = []
            if failed_keys and ranked_per_shape:
                for ranked in ranked_per_shape.values():
                    if not ranked:
                        continue
                    if canonical_key(ranked[0]) not in failed_keys:
                        continue
                    for alt in ranked[1:]:
                        ak = canonical_key(alt)
                        if ak in failed_keys or ak in surviving_keys:
                            continue
                        surviving.append(dict(alt))
                        surviving_keys.add(ak)
                        promoted.append(dict(alt))
                        break

            if not surviving:
                printExit("SalboBackend: No solutions passed the verification stage")
                return
            if n_passed < len(winners):
                extra = f" (+{len(promoted)} runner-up(s) promoted)" if promoted else ""
                printWarning(
                    f"SalboBackend: {n_passed}/{len(winners)} winners passed verification{extra}; "
                    f"re-running surviving set."
                )
                ev2 = evaluate_solutions(
                    surviving,
                    solution_builder=builder,
                    solution_namer=namer,
                    benchmark_runner=benchmark_runner,
                    source_path=source_path,
                )
                if ev2.returncode == 0:
                    passed2 = np.any(np.isfinite(ev2.scores) & (ev2.scores > 0.0), axis=0)
                else:
                    passed2 = np.all(np.isfinite(ev2.scores) & (ev2.scores > 0.0), axis=0)
                if int(np.sum(passed2)) == 0:
                    printExit("SalboBackend: No solutions passed the verification stage")
                elif int(np.sum(passed2)) < len(surviving):
                    final_ok = [surviving[i] for i in np.where(passed2)[0]]
                    evaluate_solutions(
                        final_ok,
                        solution_builder=builder,
                        solution_namer=namer,
                        benchmark_runner=benchmark_runner,
                        source_path=source_path,
                    )
        finally:
            if had_netv:
                globalParameters["NumElementsToValidate"] = original_netv
            else:
                globalParameters.pop("NumElementsToValidate", None)
