"""Context-aware selective (kernel, shape) optimization using SALBO's ask_multi_context + EI/cost."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import time
from typing import Any, Callable, Sequence

import numpy as np

from salbo import (
    BatchSelector,
    Config,
    Infeasible,
    JsonlStore,
    LaplaceFeasibility,
    MixedEncoder,
    Optimizer,
    PortfolioEI,
    RandomForestSurrogate,
    SearchSpace,
    canonical_key,
)
from salbo.surrogate import is_infeasible

from .config import SalboBackendConfig


CONTEXT_KEYS = ("M", "N", "K", "batch", "aspect_mn")
LOG_CONTEXT_KEYS = ("M", "N", "K", "aspect_mn")


@dataclass(frozen=True)
class ShapeSpec:
    """One GEMM problem size `(M, N, batch, K)` from a TensileLite BenchmarkStep."""

    m: int
    n: int
    batch: int
    k: int

    def to_context(self) -> dict[str, float | int]:
        return {
            "M": self.m,
            "N": self.n,
            "K": self.k,
            "batch": self.batch,
            "aspect_mn": float(self.m) / float(max(1, self.n)),
        }

    @property
    def flops(self) -> float:
        return 2.0 * float(self.m) * float(self.n) * float(self.k) * float(max(1, self.batch))

    @classmethod
    def from_tensile_size(cls, size: Sequence[int]) -> ShapeSpec:
        """Convert a TensileLite Exact problem size `[M, N, batch, K, ...]` to `ShapeSpec`."""
        if len(size) < 4:
            raise ValueError(f"Expected Tensile problem size of length >= 4, got {size!r}")
        return cls(m=int(size[0]), n=int(size[1]), batch=int(size[2]), k=int(size[3]))


@dataclass(frozen=True)
class SelectiveRunSummary:
    """Summary of a selective-shape optimization run."""

    winners: list[Config]
    best_per_shape: dict[ShapeSpec, tuple[Config, float]]
    total_pair_evals: int
    unique_compiled_kernels: int
    failed_compile_kernels: int
    mean_best_gflops: float
    elapsed_s: float
    ranked_per_shape: dict[ShapeSpec, list[Config]] = field(default_factory=dict)


PairEvaluator = Callable[[Sequence[tuple[Config, ShapeSpec]]], Sequence[Any]]


def build_cost_function(
    shapes: Sequence[ShapeSpec],
    compiled_keys: set[tuple[Any, ...]],
    compile_cost: float,
) -> Callable[[Sequence[Config], Sequence[dict[str, Any] | None] | None], np.ndarray]:
    """Build an `EI / cost` callback weighting uncompiled kernels by amortized compile + shape cost.

    Because compiling a kernel unlocks it across all `len(shapes)` problem sizes, the per-pair
    compile penalty is amortized by `sqrt(len(shapes))`. Shape cost scales gently with log-FLOPs
    (~1.0 to ~2.5) so cheap shapes are mildly preferred without starving large shapes.
    """
    min_flops = min((s.flops for s in shapes), default=1.0)
    min_flops = max(min_flops, 1.0)
    amortized_compile = float(compile_cost) / float(np.sqrt(max(1, len(shapes))))

    def cost_fn(
        configs: Sequence[Config],
        contexts: Sequence[dict[str, Any] | None] | None,
    ) -> np.ndarray:
        out = np.empty(len(configs), dtype=np.float64)
        for idx, cfg in enumerate(configs):
            ctx = None if contexts is None else contexts[idx]
            if ctx is not None:
                flops = 2.0 * float(ctx.get("M", 1)) * float(ctx.get("N", 1)) * float(
                    ctx.get("K", 1)
                ) * float(max(1, ctx.get("batch", 1)))
                ratio = max(1.0, flops / min_flops)
                shape_cost = 1.0 + 0.15 * float(np.log2(ratio))
            else:
                shape_cost = 1.0
            build_penalty = 0.0 if canonical_key(cfg) in compiled_keys else amortized_compile
            out[idx] = shape_cost + build_penalty
        return out

    return cost_fn


def run_selective_optimization(
    space: SearchSpace,
    shapes: Sequence[ShapeSpec],
    pair_evaluator: PairEvaluator,
    cfg: SalboBackendConfig,
    *,
    store_path: Path | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> SelectiveRunSummary:
    """Optimize a multi-shape kernel portfolio via selective `(kernel, shape)` evaluations.

    Unlike full-matrix GA (which benchmarks every candidate on every shape), this loop uses
    SALBO's `ask_multi_context` with `EI / cost` so:
      - Uncompiled kernels pay `compile_cost + shape_cost` and are tested on cheap/high-EI shapes.
      - Compiled kernels pay only `shape_cost` and transfer across remaining shapes cleanly.
      - Kernels that fail compilation / spill registers are marked infeasible across shapes so
        they are never retried.
    """
    if not shapes:
        raise ValueError("run_selective_optimization requires at least one ShapeSpec")

    t_start = time.perf_counter()
    contexts = [s.to_context() for s in shapes]
    ctx_to_shape = {canonical_key({}, s.to_context()): s for s in shapes}

    store: JsonlStore | None = None
    if store_path is not None:
        if not cfg.resume and store_path.exists():
            store_path.unlink()
        store = JsonlStore(store_path)

    compiled_keys: set[tuple[Any, ...]] = set()
    failed_compile_keys: set[tuple[Any, ...]] = set()

    cost_fn = build_cost_function(shapes, compiled_keys, cfg.compile_cost)
    encoder = MixedEncoder(
        space,
        context_keys=CONTEXT_KEYS,
        log_context_keys=LOG_CONTEXT_KEYS,
    )
    import inspect

    rf_jobs = cfg.n_jobs
    if rf_jobs == 1 and len(space.params) > 15:
        rf_jobs = min(4, max(1, os.cpu_count() or 1))
    rf_kwargs: dict[str, Any] = {
        "n_estimators": cfg.n_estimators,
        "min_samples_leaf": cfg.min_samples_leaf,
        "log_transform": True,
        "n_jobs": rf_jobs,
    }
    rf_sig = inspect.signature(RandomForestSurrogate.__init__).parameters
    if cfg.max_features is not None and "max_features" in rf_sig:
        rf_kwargs["max_features"] = cfg.max_features
    if cfg.extra_trees and "extra_trees" in rf_sig:
        rf_kwargs["extra_trees"] = True

    feas_kwargs: dict[str, Any] = {
        "n_estimators": cfg.n_estimators,
        "min_samples_leaf": cfg.min_samples_leaf,
        "prior": cfg.laplace_prior,
        "n_jobs": rf_jobs,
    }
    if cfg.max_features is not None and "max_features" in inspect.signature(LaplaceFeasibility.__init__).parameters:
        feas_kwargs["max_features"] = cfg.max_features

    opt = Optimizer(
        space,
        minimize=False,
        encoder=encoder,
        surrogate=RandomForestSurrogate(**rf_kwargs),
        feasibility=LaplaceFeasibility(**feas_kwargs),
        acquisition=PortfolioEI(xi=cfg.xi, mode=cfg.resolved_mode, cost_fn=cost_fn),
        batch=BatchSelector(strategy=cfg.batch_strategy),
        store=store,
        n_init=cfg.resolved_n_init,
        seed=cfg.seed,
    )

    # Restore compiled/failed sets from resumed JSONL history.
    for obs in opt.observations:
        ck = canonical_key(obs.config)
        if obs.feasible:
            compiled_keys.add(ck)
        elif obs.reason in ("compile_failed", "vgpr_spill", "solution_rejected"):
            failed_compile_keys.add(ck)

    def emit(msg: str) -> None:
        if log_fn is not None:
            log_fn(msg)

    emit(
        f"# SalboBackend (selective): {len(shapes)} shapes | pair_budget={cfg.budget} "
        f"| batch={cfg.batch_size} | compile_cost={cfg.compile_cost}"
    )

    best_mean = _mean_best_gflops(opt, contexts)
    stagnant_rounds = 0
    round_idx = 0

    default_max_per_ctx = max(2, int(np.ceil(cfg.batch_size / max(1, len(shapes)))) + 1)
    effective_max_per_ctx = (
        cfg.max_per_context if cfg.max_per_context is not None else default_max_per_ctx
    )

    while len(opt.observations) < cfg.budget:
        # Cost cooling (Lee et al., ICML 2020): start with full compile-cost weighting (alpha=1.0)
        # to exploit cheap cached cross-shape transfers, then cool gently toward alpha=0.50 so
        # promising uncompiled basins stay reachable without late-round compile sprawl.
        progress = len(opt.observations) / float(max(1, cfg.budget))
        opt.acquisition.cost_exponent = max(0.50, 1.0 - 0.50 * progress)

        remaining = cfg.budget - len(opt.observations)
        step = min(cfg.batch_size, remaining)
        effective_cands_per_ctx = (
            min(cfg.candidates_per_context, 32)
            if len(space.params) > 15
            else cfg.candidates_per_context
        )
        proposed = opt.ask_multi_context(
            contexts,
            n=step,
            candidates_per_context=effective_cands_per_ctx,
            max_per_context=effective_max_per_ctx,
        )
        if not proposed:
            emit("# SalboBackend (selective): Search space exhausted before budget reached.")
            break

        # Filter out any config already known to fail compilation across all shapes.
        eval_pairs: list[tuple[Config, ShapeSpec]] = []
        eval_ctxs: list[dict[str, Any]] = []
        skipped_cfgs: list[Config] = []
        skipped_ctxs: list[dict[str, Any]] = []
        for cand_cfg, ctx in proposed:
            if canonical_key(cand_cfg) in failed_compile_keys:
                skipped_cfgs.append(cand_cfg)
                skipped_ctxs.append(ctx)
            else:
                eval_pairs.append((cand_cfg, ctx_to_shape[canonical_key({}, ctx)]))
                eval_ctxs.append(ctx)

        if skipped_cfgs:
            opt.tell(
                skipped_cfgs,
                [Infeasible("compile_failed")] * len(skipped_cfgs),
                contexts=skipped_ctxs,
            )

        if not eval_pairs:
            continue

        round_idx += 1
        t_round = time.perf_counter()
        new_in_round = len(
            {canonical_key(c) for c, _ in eval_pairs if canonical_key(c) not in compiled_keys}
        )
        outcomes = list(pair_evaluator(eval_pairs))
        if len(outcomes) != len(eval_pairs):
            raise ValueError(
                f"pair_evaluator returned {len(outcomes)} outcomes for {len(eval_pairs)} pairs"
            )

        tell_cfgs = [c for c, _ in eval_pairs]
        for (cand_cfg, _), outcome in zip(eval_pairs, outcomes):
            ck = canonical_key(cand_cfg)
            if not is_infeasible(outcome):
                compiled_keys.add(ck)
            elif isinstance(outcome, Infeasible) and outcome.reason in (
                "compile_failed",
                "vgpr_spill",
                "solution_rejected",
            ):
                failed_compile_keys.add(ck)

        opt.tell(tell_cfgs, outcomes, contexts=eval_ctxs)

        cur_mean = _mean_best_gflops(opt, contexts)
        n_valid = sum(1 for o in outcomes if not is_infeasible(o))
        elapsed_round = time.perf_counter() - t_round
        elapsed_total = time.perf_counter() - t_start
        emit(
            f"# SalboBackend (selective): round {round_idx} | pairs {len(opt.observations)}/{cfg.budget} "
            f"| new_builds {new_in_round} (total {len(compiled_keys)}) | valid {n_valid}/{len(eval_pairs)} "
            f"| mean_best {cur_mean:.2f} GFLOPS | {elapsed_round:.1f}s (total {elapsed_total:.1f}s)"
        )

        rel_gain = (cur_mean - best_mean) / max(best_mean, 1e-12)
        if cur_mean > best_mean and rel_gain > cfg.tol:
            best_mean = cur_mean
            stagnant_rounds = 0
        else:
            stagnant_rounds += 1
            if cfg.patience > 0 and stagnant_rounds >= cfg.patience:
                emit(
                    f"# SalboBackend (selective): Early stopping after {stagnant_rounds} rounds "
                    f"without >{cfg.tol:.4f} relative improvement."
                )
                break

    if hasattr(opt, "parameter_importances"):
        top_imps = opt.parameter_importances()[:8]
        if top_imps:
            summary_str = ", ".join(f"{name}={val:.2f}" for name, val in top_imps if val >= 0.01)
            if summary_str:
                emit(f"# SalboBackend (selective): top discovered knobs: {summary_str}")

    if cfg.cross_sweep_top_k > 0 and len(contexts) >= 2:
        _run_zero_compile_cross_sweep(
            opt=opt,
            contexts=contexts,
            ctx_to_shape=ctx_to_shape,
            pair_evaluator=pair_evaluator,
            top_k=cfg.cross_sweep_top_k,
            emit=emit,
        )
        validated_pairs = {
            (canonical_key(o.config), canonical_key({}, o.context or {}))
            for o in opt.observations
        }
        _prescreen_winners_across_all_shapes(
            opt=opt,
            contexts=contexts,
            ctx_to_shape=ctx_to_shape,
            pair_evaluator=pair_evaluator,
            validated_pairs=validated_pairs,
            emit=emit,
        )

    # Exclude any config that failed on any evaluated context (matching Tensile verification's
    # all-shapes pass gate) so Tensile's final verification succeeds on the first pass.
    any_failed_keys = {canonical_key(o.config) for o in opt.observations if not o.feasible}
    obs_by_shape: dict[ShapeSpec, list[tuple[float, Config]]] = {}
    for obs in opt.feasible_observations:
        if obs.context is None or obs.raw_score is None:
            continue
        if canonical_key(obs.config) in any_failed_keys:
            continue
        sh = ctx_to_shape.get(canonical_key({}, obs.context))
        if sh is not None:
            obs_by_shape.setdefault(sh, []).append((float(obs.raw_score[0]), dict(obs.config)))

    ranked_per_shape: dict[ShapeSpec, list[Config]] = {}
    best_per_shape: dict[ShapeSpec, tuple[Config, float]] = {}
    unique_winners: list[Config] = []
    seen_winner_keys: set[tuple[Any, ...]] = set()
    for ctx in contexts:
        shape = ctx_to_shape[canonical_key({}, ctx)]
        entries = obs_by_shape.get(shape, [])
        entries.sort(key=lambda item: item[0], reverse=True)
        top_cfgs: list[Config] = []
        seen_sh: set[tuple[Any, ...]] = set()
        for score, cfg_item in entries:
            ck = canonical_key(cfg_item)
            if ck not in seen_sh:
                seen_sh.add(ck)
                top_cfgs.append(cfg_item)
                if len(top_cfgs) == 1:
                    best_per_shape[shape] = (cfg_item, score)
                    if ck not in seen_winner_keys:
                        seen_winner_keys.add(ck)
                        unique_winners.append(cfg_item)
                if len(top_cfgs) >= 5:
                    break
        if top_cfgs:
            ranked_per_shape[shape] = top_cfgs

    # Fallback if every config failed on at least one shape: return best_per_context as-is.
    if not unique_winners:
        for ctx, obs in opt.best_per_context(contexts):
            if obs is None or obs.raw_score is None:
                continue
            shape = ctx_to_shape[canonical_key({}, ctx)]
            score = float(obs.raw_score[0])
            best_per_shape[shape] = (dict(obs.config), score)
            ck = canonical_key(obs.config)
            if ck not in seen_winner_keys:
                seen_winner_keys.add(ck)
                unique_winners.append(dict(obs.config))

    if len(opt.feasible_observations) >= opt.min_feasible_for_model:
        knob_imps = [
            (name, val) for name, val in opt.feature_importances() if not name.startswith("ctx.")
        ][:8]
        if knob_imps:
            formatted = ", ".join(f"{name}={val:.3f}" for name, val in knob_imps)
            emit(f"# SalboBackend (selective): top influential kernel knobs: {formatted}")

    return SelectiveRunSummary(
        winners=unique_winners,
        best_per_shape=best_per_shape,
        total_pair_evals=len(opt.observations),
        unique_compiled_kernels=len(compiled_keys),
        failed_compile_kernels=len(failed_compile_keys),
        mean_best_gflops=_mean_best_gflops(opt, contexts),
        elapsed_s=time.perf_counter() - t_start,
        ranked_per_shape=ranked_per_shape,
    )


def _run_zero_compile_cross_sweep(
    *,
    opt: Optimizer,
    contexts: Sequence[dict[str, Any]],
    ctx_to_shape: Mapping[tuple[Any, ...], ShapeSpec],
    pair_evaluator: PairEvaluator,
    top_k: int,
    emit: Callable[[str], None],
) -> int:
    """Cross-time top already-compiled feasible kernels across all shapes with zero new builds."""
    feasible_by_key: dict[tuple[Any, ...], Config] = {}
    for obs in opt.feasible_observations:
        ck = canonical_key(obs.config)
        if ck not in feasible_by_key:
            feasible_by_key[ck] = dict(obs.config)
    if len(feasible_by_key) <= 1:
        return 0

    observed_pairs: set[tuple[tuple[Any, ...], tuple[Any, ...]]] = {
        (canonical_key(obs.config), canonical_key({}, obs.context or {}))
        for obs in opt.observations
    }
    leader_keys: list[tuple[Any, ...]] = []
    seen_leaders: set[tuple[Any, ...]] = set()
    for _, obs in opt.best_per_context(contexts):
        if obs is None:
            continue
        ck = canonical_key(obs.config)
        if ck not in seen_leaders:
            seen_leaders.add(ck)
            leader_keys.append(ck)

    pool_keys = list(feasible_by_key.keys())
    pool_cfgs = [feasible_by_key[k] for k in pool_keys]
    can_predict = len(opt.feasible_observations) >= opt.min_feasible_for_model

    sweep_pairs: list[tuple[Config, ShapeSpec]] = []
    sweep_cfgs: list[Config] = []
    sweep_ctxs: list[dict[str, Any]] = []
    queued: set[tuple[tuple[Any, ...], tuple[Any, ...]]] = set()

    for ctx in contexts:
        ctx_key = canonical_key({}, ctx)
        shape = ctx_to_shape[ctx_key]
        selected_keys: list[tuple[Any, ...]] = list(leader_keys)

        if can_predict and top_k > 0:
            pred_mean, _, p_feas = opt.predict(pool_cfgs, contexts=[ctx] * len(pool_cfgs))
            rank_score = (
                np.asarray(pred_mean, dtype=np.float64).reshape(-1)
                * np.asarray(p_feas, dtype=np.float64).reshape(-1)
            )
            order = np.argsort(-rank_score)
            for idx in order[: min(top_k, len(pool_keys))]:
                selected_keys.append(pool_keys[int(idx)])

        for ck in selected_keys:
            pair_id = (ck, ctx_key)
            if pair_id in observed_pairs or pair_id in queued:
                continue
            queued.add(pair_id)
            cfg = feasible_by_key[ck]
            sweep_pairs.append((cfg, shape))
            sweep_cfgs.append(cfg)
            sweep_ctxs.append(dict(ctx))

    if not sweep_pairs:
        return 0

    t0 = time.perf_counter()
    before_mean = _mean_best_gflops(opt, contexts)
    outcomes = pair_evaluator(sweep_pairs)
    if len(outcomes) != len(sweep_pairs):
        raise RuntimeError(
            f"PairEvaluator returned {len(outcomes)} outcomes for {len(sweep_pairs)} cross-sweep pairs"
        )
    opt.tell(sweep_cfgs, outcomes, contexts=sweep_ctxs)
    after_mean = _mean_best_gflops(opt, contexts)
    dt = time.perf_counter() - t0
    emit(
        f"# SalboBackend (selective): zero-compile cross-sweep | {len(sweep_pairs)} pairs "
        f"| mean_best {before_mean:.2f} -> {after_mean:.2f} GFLOPS | {dt:.1f}s"
    )
    return len(sweep_pairs)


def _prescreen_winners_across_all_shapes(
    *,
    opt: Optimizer,
    contexts: Sequence[dict[str, Any]],
    ctx_to_shape: Mapping[tuple[Any, ...], ShapeSpec],
    pair_evaluator: PairEvaluator,
    validated_pairs: set[tuple[tuple[Any, ...], tuple[Any, ...]]],
    emit: Callable[[str], None],
    max_passes: int = 3,
) -> int:
    """Validate every current per-shape winner across all shapes not yet checked with validate=True.

    Catches shape-specific validation or predicate failures on the already-warm persistent runner
    so TensileLite's final verification succeeds in a single pass instead of re-compiling 2-3 times.
    """
    t0 = time.perf_counter()
    total_checked = 0

    for _ in range(max_passes):
        failed_keys = {canonical_key(o.config) for o in opt.observations if not o.feasible}

        # Pick each shape's highest-scoring candidate that has not failed on any shape yet.
        best_by_ctx: dict[tuple[Any, ...], tuple[float, Config]] = {}
        for o in opt.feasible_observations:
            if o.context is None or o.raw_score is None:
                continue
            ck = canonical_key(o.config)
            if ck in failed_keys:
                continue
            ctx_k = canonical_key({}, o.context)
            score = float(o.raw_score[0])
            prev = best_by_ctx.get(ctx_k)
            if prev is None or score > prev[0]:
                best_by_ctx[ctx_k] = (score, dict(o.config))

        winners_by_key: dict[tuple[Any, ...], Config] = {}
        for _, cfg in best_by_ctx.values():
            ck = canonical_key(cfg)
            if ck not in winners_by_key:
                winners_by_key[ck] = cfg

        missing_pairs: list[tuple[Config, ShapeSpec]] = []
        missing_cfgs: list[Config] = []
        missing_ctxs: list[dict[str, Any]] = []
        for ck, cfg in winners_by_key.items():
            for ctx in contexts:
                ctx_k = canonical_key({}, ctx)
                if (ck, ctx_k) in validated_pairs:
                    continue
                missing_pairs.append((cfg, ctx_to_shape[ctx_k]))
                missing_cfgs.append(cfg)
                missing_ctxs.append(dict(ctx))

        if not missing_pairs:
            break

        outcomes = pair_evaluator(missing_pairs)
        if len(outcomes) != len(missing_pairs):
            raise RuntimeError(
                f"PairEvaluator returned {len(outcomes)} outcomes for {len(missing_pairs)} prescreen pairs"
            )
        for cfg, ctx in zip(missing_cfgs, missing_ctxs):
            validated_pairs.add((canonical_key(cfg), canonical_key({}, ctx)))
        opt.tell(missing_cfgs, outcomes, contexts=missing_ctxs)
        total_checked += len(missing_pairs)
        if not any(is_infeasible(out) for out in outcomes):
            break

    if total_checked > 0:
        dt = time.perf_counter() - t0
        emit(
            f"# SalboBackend (selective): winner all-shape pre-screen | {total_checked} cached pairs | {dt:.1f}s"
        )
    return total_checked


def _mean_best_gflops(opt: Optimizer, contexts: Sequence[dict[str, Any]]) -> float:
    scores: list[float] = []
    for _, obs in opt.best_per_context(contexts):
        if obs is not None and obs.raw_score is not None:
            scores.append(float(obs.raw_score[0]))
    if not scores:
        return 0.0
    return float(np.sum(scores) / len(contexts))
