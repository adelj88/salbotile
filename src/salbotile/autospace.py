"""Automatic hardware-capability-driven search space and TensileLite config generation.

Queries TensileLite's own `isaInfoMap` for the target GPU architecture and builds a wide,
hardware-valid parameter space so SALBO's positive/negative surrogate models (Random Forest +
Laplace feasibility) can discover high-throughput kernels without manual hand-pruning.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any, Mapping, Sequence

import yaml

from .export import detect_rocm_root
from .selective import ShapeSpec


@dataclass(frozen=True)
class DtypeSpec:
    """TensileLite ProblemType data-type mapping for a user-friendly dtype name."""

    data_type: str
    dest_type: str
    compute_type: str
    hpa: bool
    elem_bits: int


DTYPE_PRESETS: dict[str, DtypeSpec] = {
    "fp16": DtypeSpec("h", "h", "s", True, 16),
    "f16": DtypeSpec("h", "h", "s", True, 16),
    "bf16": DtypeSpec("b", "b", "s", True, 16),
    "fp32": DtypeSpec("s", "s", "s", False, 32),
    "f32": DtypeSpec("s", "s", "s", False, 32),
    "fp64": DtypeSpec("d", "d", "d", False, 64),
    "f64": DtypeSpec("d", "d", "d", False, 64),
    "f32_f16": DtypeSpec("h", "s", "s", True, 16),
    "f32_bf16": DtypeSpec("b", "s", "s", True, 16),
    "i8": DtypeSpec("i8", "i", "i", True, 8),
    "int8": DtypeSpec("i8", "i", "i", True, 8),
    "fp8": DtypeSpec("f8", "h", "s", True, 8),
    "bf8": DtypeSpec("b8", "h", "s", True, 8),
}

TRANSPOSE_PRESETS: dict[str, tuple[bool, bool]] = {
    "NN": (False, False),
    "NT": (False, True),
    "TN": (True, False),
    "TT": (True, True),
}

ARCH_SCHEDULE_MAP: dict[str, str] = {
    "gfx90a": "aldebaran",
    "gfx942": "aquavanjaram",
    "gfx950": "gfx950",
    "gfx1100": "navi31",
    "gfx1101": "navi32",
    "gfx1102": "navi33",
    "gfx1103": "gfx1103",
    "gfx1150": "gfx1150",
    "gfx1151": "gfx1151",
    "gfx1152": "gfx1152",
    "gfx1153": "gfx1153",
    "gfx1200": "gfx1200",
    "gfx1201": "gfx1201",
    "gfx1250": "gfx1250",
}


def detect_local_gpu_arch(device: int = 0) -> str | None:
    """Detect the gfx architecture for `device` (0-indexed non-CPU agent) via rocm_agent_enumerator."""
    rocm_root = detect_rocm_root()
    candidates = [
        str(rocm_root / "bin" / "rocm_agent_enumerator") if rocm_root is not None else "",
        shutil.which("rocm_agent_enumerator") or "",
    ]
    for tool in candidates:
        if not tool or not os.path.isfile(tool):
            continue
        try:
            out = subprocess.check_output([tool], text=True, stderr=subprocess.DEVNULL, timeout=10)
        except Exception:
            continue
        gpus = [
            line.strip()
            for line in out.splitlines()
            if line.strip().startswith("gfx") and line.strip() != "gfx000"
        ]
        if gpus:
            idx = max(0, min(int(device), len(gpus) - 1))
            return gpus[idx]
    return None


def _resolve_cxx_compiler(cxx_compiler: str | None = None) -> str:
    """Resolve `amdclang++` from an explicit path, the active ROCm root, or PATH."""
    if cxx_compiler is not None:
        return cxx_compiler
    rocm_root = detect_rocm_root()
    if rocm_root is not None and (rocm_root / "bin" / "amdclang++").is_file():
        return str(rocm_root / "bin" / "amdclang++")
    return shutil.which("amdclang++") or "/opt/rocm/bin/amdclang++"


def probe_arch_capabilities(arch: str, cxx_compiler: str | None = None) -> dict[str, bool]:
    """Query TensileLite's own `makeIsaInfoMap` for hardware capabilities, with clean arch fallback."""
    compiler = _resolve_cxx_compiler(cxx_compiler)
    try:
        from Tensile.Common.Architectures import gfxToIsa
        from Tensile.Common.Capabilities import makeIsaInfoMap

        isa = gfxToIsa(arch)
        if isa is not None:
            info_map = makeIsaInfoMap([isa], compiler)
            info = info_map.get(isa)
            if info is not None and hasattr(info, "asmCaps"):
                caps = {k: bool(v) for k, v in info.asmCaps.items()}
                if hasattr(info, "archCaps"):
                    caps.update({k: bool(v) for k, v in info.archCaps.items()})
                return caps
    except Exception:
        pass

    # Clean architectural fallback when TensileLite or compiler is unavailable (e.g. dry-run/tests).
    is_rdna = arch.startswith(("gfx11", "gfx12"))
    is_cdna = arch.startswith("gfx9")
    return {
        "HasWMMA": is_rdna,
        "HasWMMA_V1": arch.startswith("gfx11"),
        "HasWMMA_V2": arch.startswith("gfx120"),
        "HasWMMA_V3": arch.startswith("gfx125"),
        "HasWMMA_V3_f64": arch.startswith("gfx125"),
        "HasMFMA": is_cdna,
        "HasMFMA_f64": is_cdna,
        "HasMFMA_f8": arch.startswith(("gfx94", "gfx95")),
        "HasMFMA_b8": arch.startswith(("gfx94", "gfx95")),
        "HasWave32": is_rdna,
        "HasDirectToLds": is_cdna,
        "HasClusterBarrier": arch.startswith("gfx125"),
        "HasLDSTr": arch.startswith(("gfx95", "gfx12")),
    }


def probe_supported_matrix_instructions(
    arch: str,
    dtype: str,
    cxx_compiler: str | None = None,
) -> list[list[int]] | None:
    """Ask TensileLite and `amdclang++` which base `[m, n, k, b]` matrix instructions assemble.

    Returns a list of verified 4-element `[m, n, k, b]` instructions (empty if the target ISA has
    no matrix instruction for `dtype`), or `None` if TensileLite or `amdclang++` is unavailable.
    """
    dtype_key = dtype.strip().lower()
    if dtype_key not in DTYPE_PRESETS:
        raise ValueError(f"Unsupported dtype {dtype!r}; choose from {sorted(DTYPE_PRESETS.keys())}")
    compiler = _resolve_cxx_compiler(cxx_compiler)
    if not os.path.isfile(compiler):
        return None
    try:
        import rocisa
        from Tensile.Common.Architectures import gfxToIsa
        from Tensile.Common.Capabilities import makeIsaInfoMap
        from Tensile.Common.DataType import DataType
        from Tensile.Common.GlobalParameters import assignGlobalParameters, defaultSolution
        from Tensile.Common.Types import DebugConfig
        from Tensile.Common.ValidParameters import makeValidMFMA, makeValidWMMA
        from Tensile.KernelWriterAssembly import KernelWriterAssembly
        from Tensile.SolutionStructs import ProblemType
        from Tensile.Toolchain.Assembly import makeAssemblyToolchain
        from .space import build_single_solution
    except Exception:
        return None

    isa = gfxToIsa(arch)
    if isa is None:
        return None
    try:
        info_map = makeIsaInfoMap([isa], compiler)
        info = info_map.get(isa)
        if info is None:
            return None
        rocisa.rocIsa.getInstance().init(isa, compiler, False)
        assignGlobalParameters(
            {"PrintSolutionRejectionReason": False, "CxxCompiler": compiler},
            info_map,
        )
        asm = makeAssemblyToolchain(compiler, compiler, "default")[0]
        dbg = DebugConfig()
    except Exception:
        return None

    spec = DTYPE_PRESETS[dtype_key]
    pt = ProblemType(
        {
            "OperationType": "GEMM",
            "DataType": spec.data_type,
            "DestDataType": spec.dest_type,
            "ComputeDataType": spec.compute_type,
            "HighPrecisionAccumulate": spec.hpa,
            "TransposeA": True,
            "TransposeB": False,
            "UseBeta": True,
            "Batched": True,
        },
        printIndexAssignmentInfo=False,
    )

    asm_caps = info.asmCaps
    has_mfma = bool(asm_caps.get("HasMFMA"))
    has_wmma = bool(asm_caps.get("HasWMMA"))
    if has_mfma:
        valid_mfma = makeValidMFMA()
        ch = DataType(spec.data_type).toChar()
        candidates = list(valid_mfma.get(ch + ch, valid_mfma.get(ch, [])))
        if spec.data_type == "b":
            candidates.extend(x for x in valid_mfma.get("B1k", []) if x not in candidates)
    elif has_wmma:
        candidates = list(makeValidWMMA())
    else:
        return []

    valid_cands = [mi4 for mi4 in candidates if len(mi4) == 4 and mi4[0] >= 16 and mi4[3] == 1]
    asm_jobs: list[tuple[list[int], str]] = []
    for mi4 in valid_cands:
        mi9 = [mi4[0], mi4[1], mi4[2], mi4[3], 1, 2, 2, 2, 2]
        du = max(int(mi4[2]), 16 if spec.elem_bits <= 16 else 8)
        base = dict(defaultSolution)
        base["KernelLanguage"] = "Assembly"
        base["ISA"] = isa
        cand = {
            "MatrixInstruction": mi9,
            "DepthU": du,
            "PrefetchGlobalRead": 1,
            "PrefetchLocalRead": 0,
            "1LDSBuffer": 0,
            "GlobalSplitU": 1,
            "GlobalSplitUAlgorithm": "MultipleBuffer",
            "WorkGroupMapping": 1,
            "StaggerU": 0,
            "SourceSwap": False,
            "TransposeLDS": 0,
            "ClusterLocalRead": 0,
            "GlobalReadVectorWidthA": -1,
            "GlobalReadVectorWidthB": -1,
            "LocalReadVectorWidth": -1,
            "VectorWidthA": 1,
            "VectorWidthB": 1,
            "StoreVectorWidth": 1,
        }
        try:
            sol = build_single_solution(cand, pt, base, asm, dbg, info_map, silent=True)
            if sol is None:
                continue
            kw = KernelWriterAssembly(asm, dbg)
            kw._initKernel(sol, {}, {})
            src = str(kw._getKernelSource(sol))
            asm_jobs.append((list(mi4), src))
        except Exception:
            continue

    def _try_assemble(job: tuple[list[int], str]) -> list[int] | None:
        mi4, src = job
        try:
            proc = subprocess.run(
                [
                    compiler,
                    "-x",
                    "assembler",
                    "-target",
                    "amdgcn-amd-amdhsa",
                    f"-mcpu={arch}",
                    "-c",
                    "-",
                    "-o",
                    "/dev/null",
                ],
                input=src,
                text=True,
                capture_output=True,
                timeout=10,
            )
            return mi4 if proc.returncode == 0 else None
        except Exception:
            return None

    if not asm_jobs:
        return []
    with ThreadPoolExecutor(max_workers=min(8, len(asm_jobs))) as pool:
        results = list(pool.map(_try_assemble, asm_jobs))
    return [mi for mi in results if mi is not None]


def _infer_fallback_base_mi4(dtype_spec: DtypeSpec, caps: Mapping[str, bool]) -> list[list[int]]:
    """Capability-flag fallback when TensileLite or `amdclang++` is unavailable offline."""
    has_mfma = bool(caps.get("HasMFMA", False))
    has_wmma = bool(caps.get("HasWMMA", False))
    dt = dtype_spec.data_type
    if has_mfma:
        if dt == "d":
            return [[16, 16, 4, 1]] if caps.get("HasMFMA_f64", False) else []
        if dt == "s":
            return [[16, 16, 4, 1], [32, 32, 2, 1]]
        if dt in ("f8", "b8"):
            if not (caps.get("HasMFMA_f8", False) or caps.get("HasMFMA_b8", False)):
                return []
            return [[16, 16, 32, 1], [32, 32, 16, 1]]
        if dt == "i8":
            return [[16, 16, 32, 1], [32, 32, 16, 1]]
        return [[16, 16, 16, 1], [32, 32, 8, 1]]
    if has_wmma:
        if dt == "d":
            return [[16, 16, 4, 1]] if caps.get("HasWMMA_V3_f64", False) else []
        if dt == "s":
            return [[16, 16, 4, 1]] if caps.get("HasWMMA_V3", False) else []
        if dt in ("f8", "b8"):
            has_fp8_wmma = bool(caps.get("HasWMMA_V2", False) or caps.get("HasWMMA_V3", False))
            return [[16, 16, 16, 1]] if has_fp8_wmma else []
        return [[16, 16, 16, 1]]
    return []


def parse_shape_token(token: str) -> ShapeSpec:
    """Parse a shape token (`M`, `M,N,K`, `M,N,B,K`, or `MxNxK`) into a `ShapeSpec`."""
    cleaned = token.strip().lower().replace("x", ",")
    parts = [p.strip() for p in cleaned.split(",") if p.strip()]
    try:
        nums = [int(p) for p in parts]
    except ValueError as exc:
        raise ValueError(f"Invalid shape specification: {token!r}") from exc

    if len(nums) == 1:
        m = n = k = nums[0]
        batch = 1
    elif len(nums) == 3:
        m, n, k = nums
        batch = 1
    elif len(nums) == 4:
        m, n, batch, k = nums
    else:
        raise ValueError(f"Shape must be M, M,N,K, or M,N,B,K (got {token!r})")
    if any(v <= 0 for v in (m, n, batch, k)):
        raise ValueError(f"Shape dimensions must be positive (got {token!r})")
    return ShapeSpec(m=m, n=n, batch=batch, k=k)


def parse_shapes_file(path: Path) -> list[ShapeSpec]:
    """Read shape specs from a text file (one per line, `#` comments and blank lines ignored)."""
    shapes: list[ShapeSpec] = []
    for raw_line in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        shapes.append(parse_shape_token(line))
    if not shapes:
        raise ValueError(f"No valid shapes found in {path}")
    return shapes


def _load_tensile_valid_parameters() -> tuple[dict[str, Any], int]:
    """Load TensileLite's own `validParameters` table and `validTT` limit when importable."""
    try:
        from Tensile.Common.ValidParameters import validParameters, validTT

        return dict(validParameters), int(validTT)
    except Exception:
        return {}, 8


def _vp_values(vp: Mapping[str, Any], key: str, allowed: Sequence[Any]) -> list[Any]:
    """Intersect a practical upper-bounded domain with TensileLite's own `validParameters[key]`."""
    raw = vp.get(key)
    if not isinstance(raw, (list, tuple, set)):
        return list(allowed)
    raw_set = set(raw)
    filtered = [v for v in allowed if v in raw_set]
    return filtered or list(allowed)


def build_auto_fork_params(
    arch: str,
    dtype: str,
    caps: Mapping[str, bool],
    *,
    base_matrix_instructions: Sequence[Sequence[int]] | None = None,
) -> list[dict[str, Any]]:
    """Build a broad, capability-filtered TensileLite `ForkParameters` list for `arch` and `dtype`.

    Derives tile dimensions (`1..validTT`), wave grids, and parameter domains directly from
    TensileLite's own `ValidParameters` and ISA capabilities rather than hand-picked tile pairs,
    letting TensileLite's `Solution` validator plus SALBO's surrogate + `LaplaceFeasibility`
    discover valid high-throughput regions online.
    """
    dtype_key = dtype.strip().lower()
    if dtype_key not in DTYPE_PRESETS:
        raise ValueError(f"Unsupported dtype {dtype!r}; choose from {sorted(DTYPE_PRESETS.keys())}")
    spec = DTYPE_PRESETS[dtype_key]

    vp, valid_tt = _load_tensile_valid_parameters()
    max_tt = max(1, min(valid_tt, 8))

    has_mfma = bool(caps.get("HasMFMA", arch.startswith("gfx9")))
    has_wave32 = bool(caps.get("HasWave32", caps.get("HasWMMA", arch.startswith(("gfx11", "gfx12")))))
    has_direct_lds = bool(caps.get("HasDirectToLds", False))

    if base_matrix_instructions is None:
        base_mi4 = _infer_fallback_base_mi4(spec, caps)
    else:
        base_mi4 = [list(mi) for mi in base_matrix_instructions]

    # Full integer (wm, wn, tm, tn) grid up to 256 threads/WG and 256x256 macro tiles,
    # matching TensileLite's ValidParameters._format9 without hand-picking tile pairs.
    max_waves = 8 if has_wave32 else 4
    wave_layouts = [
        (wm, wn)
        for wm in (1, 2, 4, 8)
        for wn in (1, 2, 4, 8)
        if 2 <= wm * wn <= max_waves
    ]

    matrix_instructions: list[list[int]] = []
    for mi4 in base_mi4:
        mi_m, mi_n, mi_k, mi_b = int(mi4[0]), int(mi4[1]), int(mi4[2]), int(mi4[3])
        for wm, wn in wave_layouts:
            for tm in range(1, max_tt + 1):
                mt0 = mi_m * wm * tm
                if mt0 > 256:
                    continue
                for tn in range(1, max_tt + 1):
                    mt1 = mi_n * wn * tn
                    if mt1 > 256 or mt0 * mt1 > 256 * 128:
                        continue
                    matrix_instructions.append([mi_m, mi_n, mi_k, mi_b, 1, tm, tn, wm, wn])

    seen_mi: set[tuple[int, ...]] = set()
    unique_mi: list[list[int]] = []
    for mi in matrix_instructions:
        key = tuple(mi)
        if key not in seen_mi:
            seen_mi.add(key)
            unique_mi.append(mi)

    pgr_vals = _vp_values(vp, "PrefetchGlobalRead", [0, 1, 2])
    plr_vals = _vp_values(vp, "PrefetchLocalRead", [0, 1, 2])
    lds1_vals = _vp_values(vp, "1LDSBuffer", [0, 1])
    gsu_vals = _vp_values(vp, "GlobalSplitU", [1, 2, 4])
    wgm_vals = _vp_values(vp, "WorkGroupMapping", [1, 4, 8, 16])
    stagger_vals = _vp_values(vp, "StaggerU", [0, 16, 32])

    fork: list[dict[str, Any]] = []
    if unique_mi:
        k_vals = sorted({int(mi[2]) for mi in base_mi4})
        depth_u = sorted(
            {
                v
                for k in k_vals
                for mult in (1, 2, 4)
                for v in (k * mult,)
                if 8 <= v <= 128
            }
        ) or [16, 32, 64]
        fork.append({"MatrixInstruction": unique_mi})
        fork.extend(
            [
                {"DepthU": depth_u},
                {"PrefetchGlobalRead": pgr_vals},
                {"PrefetchLocalRead": plr_vals},
                {"1LDSBuffer": lds1_vals},
                {"GlobalSplitU": gsu_vals},
                {"GlobalSplitUAlgorithm": ["MultipleBuffer"]},
                {"WorkGroupMapping": wgm_vals},
                {"StaggerU": stagger_vals},
                {"SourceSwap": _vp_values(vp, "SourceSwap", [False, True])},
                {"TransposeLDS": _vp_values(vp, "TransposeLDS", [0, 1])},
                {"ClusterLocalRead": _vp_values(vp, "ClusterLocalRead", [0, 1])},
                {"GlobalReadVectorWidthA": [-1]},
                {"GlobalReadVectorWidthB": [-1]},
                {"LocalReadVectorWidth": [-1]},
                # Couple auto (-1) vs scalar (1) vector widths as a single 2-choice TensileLite
                # Group so layouts where auto-width fails validation (e.g. NT) work automatically
                # without expanding the search space by 8x on layouts where auto-width succeeds.
                {
                    "Groups": [
                        [
                            {"VectorWidthA": -1, "VectorWidthB": -1, "StoreVectorWidth": -1},
                            {"VectorWidthA": 1, "VectorWidthB": 1, "StoreVectorWidth": 1},
                        ]
                    ]
                },
            ]
        )
        if has_direct_lds:
            fork.append({"DirectToLds": _vp_values(vp, "DirectToLds", [0, 1])})
        if has_mfma:
            fork.append({"WorkGroupMappingXCC": _vp_values(vp, "WorkGroupMappingXCC", [1, 8])})
    else:
        # Target ISA has no matrix instruction for this dtype: build a general SIMT space.
        # TensileLite's default ScheduleIterAlg=3 rejects non-MatrixInstruction solutions, and
        # GRVW=-1 is not auto-resolved without MatrixInstruction.
        max_vw = max(1, 128 // spec.elem_bits)
        vw_choices = [v for v in (1, 2, 4) if v <= max_vw]
        thread_tiles = [
            [tm, tn]
            for tm in range(1, max_tt + 1)
            for tn in range(1, max_tt + 1)
            if 2 <= tm * tn <= 64
        ]
        work_groups = [
            [wx, wy, 1]
            for wx in (4, 8, 16, 32)
            for wy in (4, 8, 16, 32)
            if 64 <= wx * wy <= 256
        ]
        fork.extend(
            [
                {"ScheduleIterAlg": [1]},
                {"ThreadTile": thread_tiles},
                {"WorkGroup": work_groups},
                {"DepthU": [8, 16, 32]},
                {"PrefetchGlobalRead": pgr_vals},
                {"PrefetchLocalRead": plr_vals},
                {"1LDSBuffer": lds1_vals},
                {"GlobalSplitU": gsu_vals},
                {"GlobalSplitUAlgorithm": ["MultipleBuffer"]},
                {"WorkGroupMapping": wgm_vals},
                {"StaggerU": stagger_vals},
                {"SourceSwap": [False]},
                {"TransposeLDS": [0]},
                {"ClusterLocalRead": [0]},
                {"GlobalReadVectorWidthA": vw_choices},
                {"GlobalReadVectorWidthB": vw_choices},
                {"LocalReadVectorWidth": vw_choices},
                {"VectorWidthA": vw_choices},
                {"VectorWidthB": vw_choices},
                {"StoreVectorWidth": vw_choices},
            ]
        )

    return fork


def generate_tuning_config(
    *,
    arch: str,
    dtype: str,
    trans: str,
    shapes: Sequence[ShapeSpec],
    budget: int,
    batch_size: int,
    selective_shapes: bool,
    device: int = 0,
    seed: int = 42,
    cpu_threads: int = 8,
    rotating_mb: int = 0,
    validate_elements: int = 128,
    use_bias: bool = False,
    activation: str = "none",
    caps: Mapping[str, bool] | None = None,
    base_matrix_instructions: Sequence[Sequence[int]] | None = None,
) -> dict[str, Any]:
    """Assemble a complete, valid TensileLite v5 tuning config dictionary for SalboTile."""
    dtype_key = dtype.strip().lower()
    if dtype_key not in DTYPE_PRESETS:
        raise ValueError(f"Unsupported dtype {dtype!r}; choose from {sorted(DTYPE_PRESETS.keys())}")
    trans_key = trans.strip().upper()
    if trans_key not in TRANSPOSE_PRESETS:
        raise ValueError(f"Unsupported transpose {trans!r}; choose from NN, NT, TN, TT")
    if not shapes:
        raise ValueError("At least one shape is required")
    if int(device) < 0:
        raise ValueError(f"device must be >= 0, got {device}")

    spec = DTYPE_PRESETS[dtype_key]
    trans_a, trans_b = TRANSPOSE_PRESETS[trans_key]
    resolved_caps = dict(caps) if caps is not None else probe_arch_capabilities(arch)
    probed_mi4 = (
        base_matrix_instructions
        if base_matrix_instructions is not None
        else (None if caps is not None else probe_supported_matrix_instructions(arch, dtype_key))
    )
    fork_params = build_auto_fork_params(
        arch,
        dtype_key,
        resolved_caps,
        base_matrix_instructions=probed_mi4,
    )

    problem_type: dict[str, Any] = {
        "OperationType": "GEMM",
        "DataType": spec.data_type,
        "DestDataType": spec.dest_type,
        "ComputeDataType": spec.compute_type,
        "HighPrecisionAccumulate": spec.hpa,
        "TransposeA": trans_a,
        "TransposeB": trans_b,
        "UseBeta": True,
        "Batched": True,
    }

    final_params: list[dict[str, Any]] = [
        {"ProblemSizes": [{"Exact": [s.m, s.n, s.batch, s.k]} for s in shapes]}
    ]
    if use_bias:
        problem_type["UseBias"] = 1
        problem_type["BiasDataTypeList"] = [spec.dest_type]
        final_params.append({"BiasTypeArgs": [spec.dest_type]})

    act_clean = activation.strip().lower()
    if act_clean not in ("none", "", "false"):
        problem_type["Activation"] = True
        problem_type["ActivationType"] = act_clean
        problem_type["ActivationNoGuard"] = False
        final_params.append({"ActivationArgs": [{"Enum": act_clean}]})

    step_dict: dict[str, Any] = {
        "InitialSolutionParameters": None,
        "BenchmarkCommonParameters": [{"KernelLanguage": ["Assembly"]}],
        "ForkParameters": fork_params,
        "BenchmarkForkParameters": None,
        "JoinParameters": None,
        "BenchmarkJoinParameters": None,
        "BenchmarkFinalParameters": final_params,
    }

    schedule = ARCH_SCHEDULE_MAP.get(arch, arch)
    return {
        "GlobalParameters": {
            "MinimumRequiredVersion": "5.0.0",
            "SleepPercent": 0,
            "NumElementsToValidate": 0,
            "DataInitTypeAB": 3,
            "DataInitTypeAlpha": 1,
            "DataInitTypeBeta": 0,
            "EnqueuesPerSync": 10,
            "MaxEnqueuesPerSync": 256,
            "MinFlopsPerSync": 50000000000,
            "NumWarmups": 5,
            "RotatingBufferSize": int(rotating_mb),
            "KernelTime": True,
            "CSVExportWinner": True,
            "CSVMergeSameProblemID": True,
            "Device": int(device),
            "CpuThreads": int(cpu_threads),
            "HardwareMonitor": False,
            "LibraryFormat": "yaml",
            "PrintSolutionRejectionReason": False,
            "PrintWinnersOnly": True,
        },
        "BenchmarkProblems": [
            [
                problem_type,
                step_dict,
            ]
        ],
        "Backend": {
            "Name": "salbotile",
            "Config": {
                "budget": int(budget),
                "batch_size": int(batch_size),
                "n_init": int(min(batch_size, 32)),
                "selective_shapes": bool(selective_shapes),
                "compile_cost": 3.0,
                "soo": False,
                "seed": int(seed),
                "n_estimators": 64,
                "min_samples_leaf": 2,
                "n_elements_to_validate": int(validate_elements),
            },
        },
        "LibraryLogic": {
            "ScheduleName": schedule,
            "DeviceNames": [arch],
            "ArchitectureName": arch,
        },
    }


def write_tuning_yaml(config_dict: Mapping[str, Any], output_path: Path) -> Path:
    """Serialize a generated tuning config dict to a human-readable YAML file."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(dict(config_dict), sort_keys=False), encoding="utf-8")
    return out
