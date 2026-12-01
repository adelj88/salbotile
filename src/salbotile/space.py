"""Translate TensileLite ForkParameters + ParamGroups into a SALBO SearchSpace and Solutions."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from salbo import ChoiceParam, CompoundParam, Config, IntParam, Parameter, SearchSpace


GROUP_PARAM_PREFIX = "group_"
LOG_SCALE_RATIO_THRESHOLD = 8


def expand_param_groups(
    fork_params: Mapping[str, Sequence[Any]],
    constant_params: Mapping[str, Any],
    param_groups: Sequence[Sequence[Mapping[str, Any]]],
) -> tuple[dict[str, list[Any]], dict[str, Any]]:
    """Return copied `(fork_params, constant_params)` with Tensile ParamGroups folded in.

    Singleton groups are promoted into `constant_params`; multi-entry groups become
    `group_<i>` entries in `fork_params` so they remain coupled during search.
    """
    merged_fork: dict[str, list[Any]] = {k: list(v) for k, v in fork_params.items()}
    merged_const: dict[str, Any] = deepcopy(dict(constant_params))

    for index, group in enumerate(param_groups):
        if len(group) == 1:
            for item in group:
                merged_const.update(deepcopy(dict(item)))
        elif len(group) > 1:
            merged_fork[f"{GROUP_PARAM_PREFIX}{index}"] = [deepcopy(dict(item)) for item in group]

    return merged_fork, merged_const


def build_search_space(
    fork_params: Mapping[str, Sequence[Any]],
    *,
    validator: Callable[[Config], bool] | None = None,
    defaults: Mapping[str, Any] | None = None,
) -> SearchSpace:
    """Convert a TensileLite forkParams mapping into a typed `salbo.SearchSpace`.

    - Dict-valued lists (`group_*` bundles) become `CompoundParam`, keeping coupled
      parameters atomic during mutation/crossover while unpacking sub-fields for RF splits.
    - Pure integer lists become `IntParam` (log-scaled when values span >= 8x).
    - All other lists (booleans, strings, lists/tuples like MatrixInstruction) become `ChoiceParam`.
    """
    params: list[Parameter] = []
    for name in sorted(fork_params.keys()):
        values = list(fork_params[name])
        if not values:
            continue
        if all(isinstance(v, Mapping) for v in values):
            params.append(CompoundParam(name, [dict(v) for v in values]))
        elif all(
            isinstance(v, (int, np.integer)) and not isinstance(v, bool)
            for v in values
        ):
            unique_ints = sorted({int(v) for v in values})
            is_log_scale = (
                len(unique_ints) >= 3
                and all(v > 0 for v in unique_ints)
                and (unique_ints[-1] / unique_ints[0] >= LOG_SCALE_RATIO_THRESHOLD)
            )
            params.append(IntParam(name, unique_ints, log=is_log_scale))
        else:
            params.append(ChoiceParam(name, values))

    import inspect

    if defaults is not None and "defaults" in inspect.signature(SearchSpace.__init__).parameters:
        return SearchSpace(params, validator=validator, defaults=defaults)
    return SearchSpace(params, validator=validator)


def materialise_solution_dict(
    candidate: Mapping[str, Any],
    problem_type: Any,
    constant_params: Mapping[str, Any],
    isa_info_map: Mapping[Any, Any],
) -> dict[str, Any]:
    """Expand a SALBO candidate config dict into a raw TensileLite solution dictionary."""
    solution: dict[str, Any] = {
        "ProblemType": deepcopy(problem_type.state),
        "ISA": next(iter(isa_info_map.keys())),
    }
    solution.update(deepcopy(dict(constant_params)))
    solution.update(deepcopy(dict(candidate)))

    for key in list(candidate.keys()):
        if key.startswith(GROUP_PARAM_PREFIX):
            group_values = solution.pop(key)
            if isinstance(group_values, Mapping):
                solution.update(group_values)

    return solution


def build_single_solution(
    candidate: Mapping[str, Any],
    problem_type: Any,
    constant_params: Mapping[str, Any],
    assembler: Any,
    debug_config: Any,
    isa_info_map: Mapping[Any, Any],
    *,
    silent: bool = False,
) -> Any | None:
    """Build and statically validate one TensileLite Solution object from a SALBO candidate."""
    from Tensile.BenchmarkProblems import _build_and_validate_solution

    solution_dict = materialise_solution_dict(
        candidate, problem_type, constant_params, isa_info_map
    )
    return _build_and_validate_solution(
        solution_dict, assembler, debug_config, isa_info_map, silent=silent
    )


def validate_solution_candidate(
    candidate: Mapping[str, Any],
    problem_type: Any,
    constant_params: Mapping[str, Any],
    assembler: Any,
    debug_config: Any,
    isa_info_map: Mapping[Any, Any],
    *,
    check_kernel_source: bool = False,
) -> bool:
    """Return True if `candidate` passes TensileLite's solution and kernel-init validation."""
    from Tensile.KernelWriterAssembly import KernelWriterAssembly

    solution_object = build_single_solution(
        candidate,
        problem_type,
        constant_params,
        assembler,
        debug_config,
        isa_info_map,
        silent=True,
    )
    if solution_object is None:
        return False

    writer = KernelWriterAssembly(assembler, debug_config)
    try:
        writer._initKernel(solution_object, {}, {})
        if check_kernel_source:
            writer._getKernelSource(solution_object)
    except Exception:
        return False

    return True


def generate_solutions(
    candidates: Sequence[Mapping[str, Any]],
    problem_type: Any,
    constant_params: Mapping[str, Any],
    assembler: Any,
    debug_config: Any,
    isa_info_map: Mapping[Any, Any],
) -> list[Any | None]:
    """Build aligned TensileLite Solution objects for a batch of SALBO candidates.

    Returns a list of the same length as `candidates`, inserting `None` for invalid or
    duplicate kernel-file candidates so caller index mapping stays exact.
    """
    from Tensile.SolutionStructs.Naming import getSolutionNameMin

    solutions: list[Any | None] = []
    seen_solutions: set[Any] = set()
    seen_names: set[str] = set()

    for candidate in candidates:
        solution_object = build_single_solution(
            candidate,
            problem_type,
            constant_params,
            assembler,
            debug_config,
            isa_info_map,
            silent=False,
        )
        if solution_object is None:
            solutions.append(None)
            continue

        sol_name = getSolutionNameMin(solution_object, debug_config.splitGSU)
        if solution_object in seen_solutions or sol_name in seen_names:
            solutions.append(None)
            continue

        seen_solutions.add(solution_object)
        seen_names.add(sol_name)
        solutions.append(solution_object)

    return solutions
