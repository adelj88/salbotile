"""SalboTile: surrogate-guided TensileLite kernel tuner powered by SALBO."""

from .backend import SalboBackend, register_backend
from .cache import CompiledArtifact, IncrementalObjectCache
from .config import SalboBackendConfig
from .evaluation import BatchEvaluation, evaluate_solutions, read_scores_csv, select_winners
from .export import (
    ExportResult,
    detect_rocm_root,
    detect_stock_tensile_lib_dir,
    export_tensile_library,
)
from .runner import PersistentServerProcess, SelectiveTensileRunner
from .selective import SelectiveRunSummary, ShapeSpec, run_selective_optimization
from .space import (
    build_search_space,
    expand_param_groups,
    generate_solutions,
    validate_solution_candidate,
)

__all__ = [
    "BatchEvaluation",
    "CompiledArtifact",
    "ExportResult",
    "IncrementalObjectCache",
    "PersistentServerProcess",
    "SalboBackend",
    "SalboBackendConfig",
    "SelectiveRunSummary",
    "SelectiveTensileRunner",
    "ShapeSpec",
    "build_search_space",
    "detect_rocm_root",
    "detect_stock_tensile_lib_dir",
    "evaluate_solutions",
    "expand_param_groups",
    "export_tensile_library",
    "generate_solutions",
    "read_scores_csv",
    "register_backend",
    "run_selective_optimization",
    "select_winners",
    "validate_solution_candidate",
]
