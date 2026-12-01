"""Typed configuration parsing and validation for SalboBackend."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


VALID_BATCH_STRATEGIES = ("auto", "thompson")
VALID_ACQUISITION_MODES = ("max", "mean", "min")

DEFAULT_BUDGET = 256
DEFAULT_BATCH_SIZE = 32
DEFAULT_N_ESTIMATORS = 80
DEFAULT_MIN_SAMPLES_LEAF = 2
DEFAULT_XI = 0.01
DEFAULT_LAPLACE_PRIOR = 1.0
DEFAULT_SAEA_POP_SIZE = 256
DEFAULT_SAEA_N_GENS = 2
DEFAULT_SAEA_MUT_RATE = 0.15
DEFAULT_EXACT_THRESHOLD = 4000
DEFAULT_N_JOBS = 1
DEFAULT_SEED = 0
DEFAULT_ELEMENTS_TO_VALIDATE = 0
DEFAULT_COMPILE_COST = 3.0
DEFAULT_CANDIDATES_PER_CONTEXT = 64
DEFAULT_CROSS_SWEEP_TOP_K = 16


@dataclass(frozen=True)
class SalboBackendConfig:
    """Validated configuration for a single TensileLite SALBO optimization step.

    All keys can be specified under `Backend.Config` in a TensileLite tuning YAML.
    """

    # Optimization budget & batching.
    budget: int = DEFAULT_BUDGET
    batch_size: int = DEFAULT_BATCH_SIZE
    n_init: int | None = None
    seed: int = DEFAULT_SEED
    patience: int = 0
    tol: float = 0.0

    # Selective (kernel, shape) evaluation mode (SALBO structural edge over full-matrix GA).
    selective_shapes: bool = False
    compile_cost: float = DEFAULT_COMPILE_COST
    max_per_context: int | None = None
    candidates_per_context: int = DEFAULT_CANDIDATES_PER_CONTEXT
    cross_sweep_top_k: int = DEFAULT_CROSS_SWEEP_TOP_K
    runner_bin: str | None = None

    # Objective aggregation across benchmark problem sizes.
    # soo=False -> multi-kernel portfolio ("max" improves best kernel per size)
    # soo=True  -> single generalist kernel ("mean" improves average across sizes)
    soo: bool = False
    acquisition_mode: str | None = None
    weights: tuple[float, ...] | None = None

    # Surrogate & search parameters.
    n_estimators: int = DEFAULT_N_ESTIMATORS
    min_samples_leaf: int = DEFAULT_MIN_SAMPLES_LEAF
    max_features: str | float | int | None = None
    extra_trees: bool = False
    xi: float = DEFAULT_XI
    laplace_prior: float = DEFAULT_LAPLACE_PRIOR
    batch_strategy: str = "auto"
    exact_threshold: int = DEFAULT_EXACT_THRESHOLD
    saea_pop_size: int = DEFAULT_SAEA_POP_SIZE
    saea_n_gens: int = DEFAULT_SAEA_N_GENS
    saea_mut_rate: float = DEFAULT_SAEA_MUT_RATE
    n_jobs: int = DEFAULT_N_JOBS

    # TensileLite integration knobs.
    n_elements_to_validate: int = DEFAULT_ELEMENTS_TO_VALIDATE
    resume: bool = True
    verbose: bool = True
    param_defaults: dict[str, Any] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def resolved_mode(self) -> str:
        """Return PortfolioEI aggregation mode ('max', 'mean', or 'min')."""
        if self.acquisition_mode is not None:
            return self.acquisition_mode
        return "mean" if self.soo else "max"

    @property
    def resolved_n_init(self) -> int:
        """Return initial random exploration count before fitting surrogates."""
        if self.n_init is not None:
            return self.n_init
        return min(self.batch_size, 32)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> SalboBackendConfig:
        """Parse and validate a `Backend.Config` mapping from TensileLite YAML."""
        cfg = dict(raw or {})

        budget = int(cfg.pop("budget", DEFAULT_BUDGET))
        batch_size = int(cfg.pop("batch_size", DEFAULT_BATCH_SIZE))
        raw_n_init = cfg.pop("n_init", None)
        n_init = None if raw_n_init is None else int(raw_n_init)
        seed = int(cfg.pop("seed", DEFAULT_SEED))
        patience = int(cfg.pop("patience", 0))
        tol = float(cfg.pop("tol", 0.0))

        selective_shapes = bool(cfg.pop("selective_shapes", False))
        compile_cost = float(cfg.pop("compile_cost", DEFAULT_COMPILE_COST))
        raw_max_per_ctx = cfg.pop("max_per_context", None)
        max_per_context = None if raw_max_per_ctx is None else int(raw_max_per_ctx)
        candidates_per_context = int(
            cfg.pop("candidates_per_context", DEFAULT_CANDIDATES_PER_CONTEXT)
        )
        cross_sweep_top_k = int(cfg.pop("cross_sweep_top_k", DEFAULT_CROSS_SWEEP_TOP_K))
        raw_runner_bin = cfg.pop("runner_bin", None)
        runner_bin = None if raw_runner_bin is None else str(raw_runner_bin)

        soo = bool(cfg.pop("soo", False))
        raw_mode = cfg.pop("acquisition_mode", None)
        acquisition_mode = None if raw_mode is None else str(raw_mode).strip().lower()
        raw_weights = cfg.pop("weights", None)
        weights = None if raw_weights is None else tuple(float(w) for w in raw_weights)

        n_estimators = int(cfg.pop("n_estimators", DEFAULT_N_ESTIMATORS))
        min_samples_leaf = int(cfg.pop("min_samples_leaf", DEFAULT_MIN_SAMPLES_LEAF))
        max_features = cfg.pop("max_features", None)
        extra_trees = bool(cfg.pop("extra_trees", False))
        xi = float(cfg.pop("xi", DEFAULT_XI))
        laplace_prior = float(cfg.pop("laplace_prior", DEFAULT_LAPLACE_PRIOR))
        batch_strategy = str(cfg.pop("batch_strategy", "auto")).strip().lower()
        exact_threshold = int(cfg.pop("exact_threshold", DEFAULT_EXACT_THRESHOLD))
        saea_pop_size = int(cfg.pop("saea_pop_size", DEFAULT_SAEA_POP_SIZE))
        saea_n_gens = int(cfg.pop("saea_n_gens", DEFAULT_SAEA_N_GENS))
        saea_mut_rate = float(cfg.pop("saea_mut_rate", DEFAULT_SAEA_MUT_RATE))
        n_jobs = int(cfg.pop("n_jobs", DEFAULT_N_JOBS))

        n_elements_to_validate = int(
            cfg.pop("n_elements_to_validate", DEFAULT_ELEMENTS_TO_VALIDATE)
        )
        resume = bool(cfg.pop("resume", True))
        verbose = bool(cfg.pop("verbose", True))
        raw_defaults = cfg.pop("param_defaults", None)
        param_defaults = dict(raw_defaults) if isinstance(raw_defaults, Mapping) else None

        if budget <= 0:
            raise ValueError(f"SalboBackendConfig: budget must be positive, got {budget}")
        if batch_size <= 0:
            raise ValueError(f"SalboBackendConfig: batch_size must be positive, got {batch_size}")
        if n_init is not None and n_init < 0:
            raise ValueError(f"SalboBackendConfig: n_init must be >= 0, got {n_init}")
        if compile_cost <= 0.0:
            raise ValueError(
                f"SalboBackendConfig: compile_cost must be positive, got {compile_cost}"
            )
        if patience < 0:
            raise ValueError(f"SalboBackendConfig: patience must be >= 0, got {patience}")
        if tol < 0.0:
            raise ValueError(f"SalboBackendConfig: tol must be >= 0, got {tol}")
        if compile_cost < 0.0:
            raise ValueError(
                f"SalboBackendConfig: compile_cost must be >= 0, got {compile_cost}"
            )
        if max_per_context is not None and max_per_context <= 0:
            raise ValueError(
                f"SalboBackendConfig: max_per_context must be positive, got {max_per_context}"
            )
        if candidates_per_context <= 0:
            raise ValueError(
                f"SalboBackendConfig: candidates_per_context must be positive, got {candidates_per_context}"
            )
        if cross_sweep_top_k < 0:
            raise ValueError(
                f"SalboBackendConfig: cross_sweep_top_k must be >= 0, got {cross_sweep_top_k}"
            )
        if n_estimators <= 0:
            raise ValueError(
                f"SalboBackendConfig: n_estimators must be positive, got {n_estimators}"
            )
        if min_samples_leaf <= 0:
            raise ValueError(
                f"SalboBackendConfig: min_samples_leaf must be positive, got {min_samples_leaf}"
            )
        if laplace_prior <= 0.0:
            raise ValueError(
                f"SalboBackendConfig: laplace_prior must be positive, got {laplace_prior}"
            )
        if batch_strategy not in VALID_BATCH_STRATEGIES:
            raise ValueError(
                f"SalboBackendConfig: batch_strategy must be one of {VALID_BATCH_STRATEGIES}, "
                f"got {batch_strategy!r}"
            )
        if acquisition_mode is not None and acquisition_mode not in VALID_ACQUISITION_MODES:
            raise ValueError(
                f"SalboBackendConfig: acquisition_mode must be one of "
                f"{VALID_ACQUISITION_MODES}, got {acquisition_mode!r}"
            )
        if weights is not None and (not weights or any(w < 0.0 for w in weights)):
            raise ValueError("SalboBackendConfig: weights must be a non-empty list of values >= 0")

        return cls(
            budget=budget,
            batch_size=batch_size,
            n_init=n_init,
            seed=seed,
            patience=patience,
            tol=tol,
            selective_shapes=selective_shapes,
            compile_cost=compile_cost,
            max_per_context=max_per_context,
            candidates_per_context=candidates_per_context,
            cross_sweep_top_k=cross_sweep_top_k,
            runner_bin=runner_bin,
            soo=soo,
            acquisition_mode=acquisition_mode,
            weights=weights,
            n_estimators=n_estimators,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            extra_trees=extra_trees,
            xi=xi,
            laplace_prior=laplace_prior,
            batch_strategy=batch_strategy,
            exact_threshold=exact_threshold,
            saea_pop_size=saea_pop_size,
            saea_n_gens=saea_n_gens,
            saea_mut_rate=saea_mut_rate,
            n_jobs=n_jobs,
            n_elements_to_validate=n_elements_to_validate,
            resume=resume,
            verbose=verbose,
            param_defaults=param_defaults,
            extra=cfg,
        )
