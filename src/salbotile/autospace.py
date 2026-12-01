"""Automatic hardware-capability-driven search space and TensileLite config generation.

Queries TensileLite's own `isaInfoMap` for the target GPU architecture and builds a wide,
hardware-valid parameter space so SALBO's positive/negative surrogate models (Random Forest +
Laplace feasibility) can discover high-throughput kernels without manual hand-pruning.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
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
        asm = makeAssemblyToolchain(compiler, compiler, "4")[0]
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


# Non-tuning schema / ABI / problem-contract keys excluded from automatic parameter discovery.
# No performance-tuning parameter names are excluded or hardcoded here: any new tuning knob added
# to TensileLite's `validParameters` (such as WaveSplitK or future ISA features) is discovered
# automatically at runtime.
NON_TUNING_SCHEMA_KEYS: frozenset[str] = frozenset(
    {
        "ProblemType",
        "ISA",
        "KernelLanguage",
        "CustomKernelName",
        "CodeObjectVersion",
        "MatrixInstruction",
        "ThreadTile",
        "WorkGroup",
        "EnableMatrixInstruction",
        "Sparse",
        "NoReject",
        "EdgeType",
        "GuaranteeNoPartialA",
        "GuaranteeNoPartialB",
        "GuaranteeNoPartialMetadata",
        "CUCount",
        "MaxLDS",
        "MaxOccupancy",
        "DisableKernelPieces",
        "UseInitialStridesAB",
        "UseInitialStridesCD",
        "PackBatchDims",
        "PackGranularity",
        "PackSummationDims",
        "InternalSupportParams",
        "LdsInitCVgprs",
        "ForceDisableShadowInit",
        "SuppressNoLoadLoop",
        "NoTailLoop",
        "NoLdsWriteCode",
        "VectorStore",
        "WavefrontSize",
    }
)

_ASM_INST_RE = re.compile(
    r"^(?:v_|s_|ds_|buffer_|global_|flat_|tbuffer_|scratch_|tensor_|image_)"
)
_ASM_LABEL_RE = re.compile(r"\blabel_[A-Za-z0-9_]+\b")
_FORK_PROBE_CTX: dict[str, Any] = {}


def _sample_valid_param_domain(raw: Any) -> list[Any]:
    """Build a compact probe set for one `validParameters[key]` domain, preserving element types."""
    if not isinstance(raw, (list, tuple)):
        return []
    if len(raw) <= 10:
        return list(raw)
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in raw):
        # Map numeric value -> original typed element so float domains (e.g. GlobalReadPerMfma)
        # stay float rather than being coerced to int by TensileLite's strict YAML type checker.
        by_val: dict[int | float, Any] = {}
        for v in raw:
            if v not in by_val:
                by_val[v] = v
        probes = [-1, 0, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64]
        out = [by_val[p] for p in probes if p in by_val]
        return out if out else list(raw[:8])
    return list(raw[:10])


def _normalize_asm_inst_hash(src: str) -> str | None:
    """Hash only the normalized GPU instruction stream, ignoring random branch-label suffixes."""
    insts: list[str] = []
    for raw_line in src.splitlines():
        cleaned = raw_line.split("//", 1)[0].strip()
        if cleaned and _ASM_INST_RE.match(cleaned):
            insts.append(_ASM_LABEL_RE.sub("label", cleaned))
    if not insts:
        return None
    return hashlib.sha1("\n".join(insts).encode("utf-8")).hexdigest()


def _probe_single_param_worker(item: tuple[str, Any]) -> tuple[str, list[Any]] | None:
    """Test one `validParameters` key against the active seed(s) and keep distinct codegen values."""
    key, raw_vals = item
    if key in NON_TUNING_SCHEMA_KEYS or key.startswith(("Assert", "Debug")):
        return None
    cands = _sample_valid_param_domain(raw_vals)
    if len(cands) < 2:
        return None

    from Tensile.KernelWriterAssembly import KernelWriterAssembly
    from .space import build_single_solution

    pt = _FORK_PROBE_CTX["pt"]
    seeds = _FORK_PROBE_CTX["seeds"]
    asm = _FORK_PROBE_CTX["asm"]
    dbg = _FORK_PROBE_CTX["dbg"]
    info_map = _FORK_PROBE_CTX["info_map"]

    discovered_vals: list[Any] = []
    seen_val_keys: set[str] = set()
    any_distinct = False

    for seed_base in seeds:
        sigs: dict[str, Any] = {}
        for v in cands:
            try:
                sol = build_single_solution({key: v}, pt, seed_base, asm, dbg, info_map, silent=True)
                if sol is None:
                    continue
                kernels = sol.getKernels()
                if not kernels:
                    continue
                k = kernels[0]
                k.duplicate = False
                kw = KernelWriterAssembly(asm, dbg)
                err, src = kw.getSourceFileString(k)
                if err != 0 or not src:
                    continue
                h = _normalize_asm_inst_hash(src)
                if h is not None and h not in sigs:
                    sigs[h] = v
            except Exception:
                continue
        if len(sigs) >= 2:
            any_distinct = True
            for v in sigs.values():
                vk = repr(v)
                if vk not in seen_val_keys:
                    seen_val_keys.add(vk)
                    discovered_vals.append(v)

    if any_distinct and len(discovered_vals) >= 2:
        return (key, discovered_vals)
    return None


def _discovery_cache_key(
    arch: str,
    problem_type_dict: Mapping[str, Any],
    *,
    gpu_validated: bool = True,
) -> str:
    """Compute a cache digest invalidated automatically when TensileLite's ValidParameters changes."""
    fingerprints: list[str] = []
    try:
        import Tensile.Common.ValidParameters as vp_mod
        import Tensile.SolutionStructs.Solution as sol_mod

        for mod in (vp_mod, sol_mod):
            p = Path(mod.__file__ or "")
            if p.is_file():
                st = p.stat()
                fingerprints.append(f"{p.name}:{st.st_size}:{int(st.st_mtime)}")
    except Exception:
        pass
    payload = json.dumps(
        {
            "v": "v3_gpu_smoke" if gpu_validated else "v3_asm_only",
            "arch": arch,
            "pt": dict(problem_type_dict),
            "src": fingerprints,
        },
        sort_keys=True,
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:20]


def prune_discovered_domains_from_evals(
    discovered_map: Mapping[str, Sequence[Any]],
    defaults: Mapping[str, Any],
    base_scores: Sequence[float],
    eval_scores: Mapping[tuple[str, int], Sequence[float]],
    *,
    min_ratio: float = 0.75,
    min_gain: float = 0.02,
    keep_keys: Sequence[str] = (),
) -> dict[str, list[Any]]:
    """Filter single-knob discovery domains using empirical GPU validation & positive-gain checks.

    - Always preserves each knob's default value.
    - Drops any non-default value that failed compile/launch/ReferenceValidator (score <= 0) on
      any smoke shape (power-of-2 square, tall-K split-K, and non-power-of-2 rectangular).
    - Drops any non-default value that regressed below `min_ratio * baseline` on ALL smoke shapes
      (e.g. severe bank-conflict cliffs), while retaining values that are competitive or help on
      even one shape.
    - Drops inert/purely-regressing knobs whose surviving non-default values never achieve at
      least `min_gain` positive speedup on any smoke shape (unless listed in `keep_keys`, derived
      dynamically from TensileLite's `InternalSupportParams` runtime dispatch flags).
    """
    if not base_scores or any(float(b) <= 0.0 for b in base_scores):
        return {k: list(v) for k, v in discovered_map.items()}
    base_arr = [float(b) for b in base_scores]
    keep_set = set(keep_keys)
    pruned: dict[str, list[Any]] = {}
    for key, vals in discovered_map.items():
        def_val = defaults.get(key)
        kept: list[Any] = []
        max_gain = -1.0
        for idx, val in enumerate(vals):
            if val == def_val:
                kept.append(val)
                continue
            sc = eval_scores.get((key, idx))
            if sc is None:
                kept.append(val)
                max_gain = max(max_gain, min_gain)
                continue
            sc_arr = [float(x) for x in sc]
            if len(sc_arr) != len(base_arr) or any(x <= 0.0 for x in sc_arr):
                continue
            # Drop only severe regressions across ALL smoke shapes (preserves shape-specific wins).
            if all(x < min_ratio * b for x, b in zip(sc_arr, base_arr)):
                continue
            signed = [x / b - 1.0 for x, b in zip(sc_arr, base_arr)]
            max_gain = max(max_gain, max(signed))
            kept.append(val)
        if len(kept) >= 2 and (max_gain >= min_gain or key in keep_set):
            pruned[key] = kept
    return pruned


def _gpu_smoke_validate_discovered_knobs(
    discovered_map: Mapping[str, Sequence[Any]],
    seed_a: Mapping[str, Any],
    defaults: Mapping[str, Any],
    *,
    arch: str,
    pt: Any,
    asm: Any,
    dbg: Any,
    info_map: Mapping[Any, Any],
    seed_b: Mapping[str, Any] | None = None,
    device: int = 0,
    jobs: int = 8,
    runner_bin: str | None = None,
    min_ratio: float = 0.75,
    keep_keys: Sequence[str] = (),
) -> dict[str, list[Any]]:
    """Run one parallel GPU validation pass over single-knob perturbations via `salbotile_runner`."""
    from types import SimpleNamespace

    from .runner import SelectiveTensileRunner

    resolved_bin = SelectiveTensileRunner._resolve_runner_bin(runner_bin)
    if resolved_bin is None or not discovered_map:
        return {k: list(v) for k, v in discovered_map.items()}

    try:
        from Tensile.SolutionStructs.Problem import ProblemSizes
    except Exception:
        return {k: list(v) for k, v in discovered_map.items()}

    # Three complementary smoke shapes:
    #   0) compute-bound 2048^3 (low timing jitter for sensitivity),
    #   1) tall-K 256x256x4096 (surfaces split-K gains like GlobalSplitU / WaveSplitK),
    #   2) non-power-of-2 rectangular 768x1536x1024 (catches shape-dependent validation bugs).
    smoke_shapes = [
        ShapeSpec(m=2048, n=2048, batch=1, k=2048),
        ShapeSpec(m=256, n=256, batch=1, k=4096),
        ShapeSpec(m=768, n=1536, batch=1, k=1024),
    ]
    ps = ProblemSizes(pt, [{"Exact": [s.m, s.n, s.batch, s.k]} for s in smoke_shapes])
    fake_step = SimpleNamespace(
        problemSizes=ps,
        biasTypeArgs=None,
        factorDimArgs=SimpleNamespace(factorDims=[]),
        activationArgs=None,
        icacheFlushArgs=None,
    )

    # Build baseline {} + all single-knob non-default perturbations.
    base_cfg: dict[str, Any] = {}
    probe_cfgs: list[tuple[str, int, dict[str, Any]]] = []
    for key in sorted(discovered_map.keys()):
        def_val = defaults.get(key)
        for idx, val in enumerate(discovered_map[key]):
            if val == def_val:
                continue
            probe_cfgs.append((key, idx, {key: val}))

    if not probe_cfgs:
        return {k: list(v) for k, v in discovered_map.items()}

    all_cfgs = [base_cfg] + [c for _, _, c in probe_cfgs]
    pairs = [(cfg, sh) for cfg in all_cfgs for sh in smoke_shapes]

    runner: SelectiveTensileRunner | None = None
    try:
        with tempfile.TemporaryDirectory(prefix="salbotile_gpu_discover_") as tmp_dir:
            runner = SelectiveTensileRunner(
                work_dir=tmp_dir,
                benchmark_step=fake_step,
                problem_type=pt,
                constant_params=dict(seed_a),
                assembler=asm,
                debug_config=dbg,
                isa_info_map=info_map,
                gfx_name=arch,
                device_id=device,
                jobs=jobs,
                runner_bin=str(resolved_bin),
                warmup=3,
                iters=20,
                search_validate_elements=128,
            )
            # Evaluate baseline inside EVERY chunk so probe ratios are drift-free (<0.5% jitter).
            # If seed_a fails GPU validation on this dtype/layout (e.g. bf16 NT under PGR=2),
            # fall back to seed_b so GPU smoke pruning still runs cleanly.
            active_base_cfg: dict[str, Any] = dict(base_cfg)
            runner([(active_base_cfg, smoke_shapes[0])])
            base_r = runner([(active_base_cfg, sh) for sh in smoke_shapes])
            base_scores = [
                float(r) if isinstance(r, (int, float)) and float(r) > 0.0 else -1.0
                for r in base_r
            ]
            if any(b <= 0.0 for b in base_scores) and seed_b is not None:
                sb_extra = {k: v for k, v in seed_b.items() if seed_a.get(k) != v}
                if sb_extra:
                    runner([(sb_extra, smoke_shapes[0])])
                    alt_r = runner([(sb_extra, sh) for sh in smoke_shapes])
                    alt_scores = [
                        float(r) if isinstance(r, (int, float)) and float(r) > 0.0 else -1.0
                        for r in alt_r
                    ]
                    if all(b > 0.0 for b in alt_scores):
                        active_base_cfg = dict(sb_extra)
                        base_r = alt_r
                        base_scores = alt_scores
            if any(b <= 0.0 for b in base_scores):
                print(
                    f"# salbotile: GPU smoke-validation skipped (baseline failed: {base_r})",
                    flush=True,
                )
                return {k: list(v) for k, v in discovered_map.items()}

            eval_scores: dict[tuple[str, int], list[float]] = {}
            failed_compile_probes: list[tuple[str, int, dict[str, Any]]] = []
            chunk_size = 20
            n_sh = len(smoke_shapes)
            for start in range(0, len(probe_cfgs), chunk_size):
                sub = probe_cfgs[start : start + chunk_size]
                sub_pairs = (
                    [(active_base_cfg, sh) for sh in smoke_shapes]
                    + [({**active_base_cfg, **cfg}, sh) for _, _, cfg in sub for sh in smoke_shapes]
                    + [(active_base_cfg, sh) for sh in smoke_shapes]
                )
                sub_res = runner(sub_pairs)
                # Use max(base_start, base_end) per shape so post-compile clock ramp cannot fake gains.
                chunk_base = []
                for i in range(n_sh):
                    r_st = sub_res[i]
                    r_en = sub_res[-n_sh + i]
                    cands = [
                        float(r)
                        for r in (r_st, r_en)
                        if isinstance(r, (int, float)) and float(r) > 0.0
                    ]
                    chunk_base.append(max(cands) if cands else base_scores[i])
                for local_i, (key, idx, cfg) in enumerate(sub):
                    raw_chunk = sub_res[(local_i + 1) * n_sh : (local_i + 2) * n_sh]
                    norm_sc: list[float] = []
                    compile_fail = True
                    for s_i, r in enumerate(raw_chunk):
                        if isinstance(r, (int, float)) and float(r) > 0.0:
                            compile_fail = False
                            norm_sc.append(float(r) * (base_scores[s_i] / max(chunk_base[s_i], 1e-6)))
                        else:
                            reason = getattr(r, "reason", "")
                            if reason not in ("solution_rejected", "vgpr_spill", "compile_failed"):
                                compile_fail = False
                            norm_sc.append(-1.0)
                    eval_scores[(key, idx)] = norm_sc
                    if compile_fail and seed_b is not None:
                        failed_compile_probes.append((key, idx, cfg))

            # Retry compile/LDS-rejected probes (e.g. DepthU=64 under 1LDSBuffer=0) on seed_b
            # (1LDSBuffer=1) so valid coupled settings are preserved automatically.
            if failed_compile_probes and seed_b is not None:
                sb_extra = {k: v for k, v in seed_b.items() if seed_a.get(k) != v}
                if sb_extra:
                    sb_base_cfg = dict(sb_extra)
                    sb_pairs = [(sb_base_cfg, sh) for sh in smoke_shapes] + [
                        ({**sb_extra, **cfg}, sh) for _, _, cfg in failed_compile_probes for sh in smoke_shapes
                    ]
                    sb_res = runner(sb_pairs)
                    sb_base = [
                        float(r) if isinstance(r, (int, float)) and float(r) > 0.0 else -1.0
                        for r in sb_res[:n_sh]
                    ]
                    if all(b > 0.0 for b in sb_base):
                        for local_i, (key, idx, _) in enumerate(failed_compile_probes):
                            raw_chunk = sb_res[(local_i + 1) * n_sh : (local_i + 2) * n_sh]
                            if all(isinstance(r, (int, float)) and float(r) > 0.0 for r in raw_chunk):
                                eval_scores[(key, idx)] = [
                                    float(r) * (base_scores[s_i] / sb_base[s_i])
                                    for s_i, r in enumerate(raw_chunk)
                                ]

            pruned = prune_discovered_domains_from_evals(
                discovered_map,
                defaults,
                base_scores,
                eval_scores,
                min_ratio=min_ratio,
                min_gain=0.02,
                keep_keys=keep_keys,
            )
            n_before = len(discovered_map)
            n_after = len(pruned)
            n_vals_before = sum(len(v) for v in discovered_map.values())
            n_vals_after = sum(len(v) for v in pruned.values())
            print(
                f"# salbotile: GPU smoke-validation pruned {n_before - n_after} broken/cliff knob(s) "
                f"and {n_vals_before - n_vals_after} value(s) -> {n_after} active knobs "
                f"(baseline {base_scores[0]:.0f} / {base_scores[1]:.0f} GFLOPS)",
                flush=True,
            )
            return pruned
    except Exception as exc:
        print(f"# salbotile: GPU smoke-validation skipped ({exc})", flush=True)
        return {k: list(v) for k, v in discovered_map.items()}
    finally:
        if runner is not None:
            try:
                runner.close()
            except Exception:
                pass


def discover_tensile_space(
    arch: str,
    dtype: str,
    problem_type_dict: Mapping[str, Any],
    caps: Mapping[str, bool],
    *,
    cxx_compiler: str | None = None,
    cache_dir: Path | None = None,
    jobs: int = 8,
    device: int = 0,
    gpu_validate: bool = True,
    runner_bin: str | None = None,
    base_matrix_instructions: Sequence[Sequence[int]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]] | None:
    """Dynamically discover all active TensileLite tuning knobs from `ValidParameters` at runtime.

    Zero performance-tuning parameter names are hardcoded: every key in TensileLite's
    `validParameters` is perturbed against live baseline seed(s), keeping only keys whose valid
    values genuinely emit distinct GPU instruction streams or alter runtime `UserArgs` dispatch.
    When `gpu_validate=True` and `salbotile_runner` is available, single-knob values are smoke-
    validated on GPU (square + split-K shapes) to prune numerically broken or cliff values while
    preserving all valid & coupled knobs. Results are cached on disk per `(arch, ProblemType)`.
    """
    dtype_key = dtype.strip().lower()
    if dtype_key not in DTYPE_PRESETS:
        raise ValueError(f"Unsupported dtype {dtype!r}; choose from {sorted(DTYPE_PRESETS.keys())}")
    compiler = _resolve_cxx_compiler(cxx_compiler)
    if not os.path.isfile(compiler):
        return None

    resolved_cache_dir = (
        Path(cache_dir)
        if cache_dir is not None
        else Path(os.environ.get("SALBOTILE_CACHE_DIR", Path.home() / ".cache" / "salbotile" / "discovery"))
    )
    cache_file = (
        resolved_cache_dir
        / f"space_{arch}_{_discovery_cache_key(arch, problem_type_dict, gpu_validated=gpu_validate)}.json"
    )
    if cache_file.is_file():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(cached.get("fork_params"), list) and isinstance(cached.get("defaults"), dict):
                return cached["fork_params"], cached["defaults"]
        except Exception:
            pass

    try:
        import rocisa
        from Tensile.Common.Architectures import gfxToIsa
        from Tensile.Common.Capabilities import makeIsaInfoMap
        from Tensile.Common.GlobalParameters import assignGlobalParameters, defaultSolution
        from Tensile.Common.Types import DebugConfig
        from Tensile.Common.ValidParameters import validParameters, validTT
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
        asm = makeAssemblyToolchain(compiler, compiler, "4")[0]
        dbg = DebugConfig()
        pt = ProblemType(dict(problem_type_dict), printIndexAssignmentInfo=False)
    except Exception:
        return None

    probed_mi4 = (
        [list(mi) for mi in base_matrix_instructions]
        if base_matrix_instructions is not None
        else probe_supported_matrix_instructions(arch, dtype_key, cxx_compiler=compiler)
    )
    if probed_mi4 is None:
        return None

    spec = DTYPE_PRESETS[dtype_key]
    max_tt = max(1, min(int(validTT), 8))
    has_wave32 = bool(caps.get("HasWave32", caps.get("HasWMMA", arch.startswith(("gfx11", "gfx12")))))
    max_waves = 8 if has_wave32 else 4

    fork_params: list[dict[str, Any]] = []
    seed_overrides: dict[str, Any] = {}
    if probed_mi4:
        wave_layouts = [
            (wm, wn)
            for wm in (1, 2, 4, 8)
            for wn in (1, 2, 4, 8)
            if 2 <= wm * wn <= max_waves
        ]
        seen_mi: set[tuple[int, ...]] = set()
        unique_mi: list[list[int]] = []
        for mi4 in probed_mi4:
            mi_m, mi_n, mi_k, mi_b = int(mi4[0]), int(mi4[1]), int(mi4[2]), int(mi4[3])
            for wm, wn in wave_layouts:
                for tm in range(1, max_tt + 1):
                    mt0 = mi_m * wm * tm
                    if mt0 > 256:
                        continue
                    for tn in range(1, max_tt + 1):
                        mt1 = mi_n * wn * tn
                        if mt1 > 256 or mt0 * mt1 > 256 * 128 or mt0 * mt1 < 32 * 32:
                            continue
                        if max(mt0, mt1) > 4 * min(mt0, mt1):
                            continue
                        cand_mi = [mi_m, mi_n, mi_k, mi_b, 1, tm, tn, wm, wn]
                        k_mi = tuple(cand_mi)
                        if k_mi not in seen_mi:
                            seen_mi.add(k_mi)
                            unique_mi.append(cand_mi)
        fork_params.append({"MatrixInstruction": unique_mi})
        first_mi = probed_mi4[0]
        # Anchor on TensileLite's own vectorized defaultSolution (-1 auto widths, default SIA)
        # so sparse warmup starts at full vectorized throughput instead of scalar widths.
        # Pick a balanced multi-wave ~128x128 tile from the probed set so GPU smoke validation
        # runs at realistic compute utilization without low-wave VGPR spills.
        def _seed_tile_dist(mi: list[int]) -> tuple[int, int, int, int]:
            mt0 = int(mi[0]) * int(mi[5]) * int(mi[7])
            mt1 = int(mi[1]) * int(mi[6]) * int(mi[8])
            wm, wn = int(mi[7]), int(mi[8])
            return (abs(mt0 - 128) + abs(mt1 - 128), abs(mt0 - mt1), -(wm * wn), abs(wm - wn))

        seed_mi = min(unique_mi, key=_seed_tile_dist) if unique_mi else [first_mi[0], first_mi[1], first_mi[2], first_mi[3], 1, 2, 2, 2, 2]
        seed_overrides = {
            "MatrixInstruction": seed_mi,
            "DepthU": max(32, int(first_mi[2])) if spec.elem_bits <= 16 else max(8, int(first_mi[2])),
            "PrefetchGlobalRead": 2,
            "PrefetchLocalRead": 0,
            "1LDSBuffer": 0,
            "GlobalSplitU": 1,
            "GlobalSplitUAlgorithm": "MultipleBuffer",
            "WorkGroupMapping": 1,
            "StaggerU": 0,
            "SourceSwap": False,
            "TransposeLDS": -1,
            "ClusterLocalRead": 0,
            "GlobalReadVectorWidthA": -1,
            "GlobalReadVectorWidthB": -1,
            "LocalReadVectorWidth": -1,
            "VectorWidthA": -1,
            "VectorWidthB": -1,
            "StoreVectorWidth": -1,
        }
    else:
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
        fork_params.append({"ThreadTile": thread_tiles})
        fork_params.append({"WorkGroup": work_groups})
        seed_overrides = {
            "ScheduleIterAlg": 1,
            "ThreadTile": [4, 4],
            "WorkGroup": [16, 16, 1],
            "DepthU": 16,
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
            "GlobalReadVectorWidthA": 1,
            "GlobalReadVectorWidthB": 1,
            "LocalReadVectorWidth": 1,
            "VectorWidthA": 1,
            "VectorWidthB": 1,
            "StoreVectorWidth": 1,
        }

    seed_a = dict(defaultSolution)
    seed_a["KernelLanguage"] = "Assembly"
    seed_a["ISA"] = isa
    seed_a.update(seed_overrides)

    base_sol = build_single_solution({}, pt, seed_a, asm, dbg, info_map, silent=True)
    if base_sol is None and probed_mi4:
        # Fallback if PGR=2 or TransposeLDS=-1 is rejected on this ProblemType/ISA.
        seed_a["PrefetchGlobalRead"] = 1
        seed_a["TransposeLDS"] = 0
        seed_a["VectorWidthA"] = 1
        seed_a["VectorWidthB"] = 1
        seed_a["StoreVectorWidth"] = 1
        base_sol = build_single_solution({}, pt, seed_a, asm, dbg, info_map, silent=True)
    if base_sol is None:
        return None

    # Second seed with 1LDSBuffer=1 / alternate PGR ensures LDS-tight values (e.g. DepthU=64)
    # and multi-stage prefetch knobs (e.g. PrefetchLocalRead) are both discovered automatically.
    seeds = [seed_a]
    seed_b = dict(seed_a)
    seed_b["1LDSBuffer"] = 1
    seed_b["PrefetchGlobalRead"] = 1 if seed_a["PrefetchGlobalRead"] == 2 else 2
    if build_single_solution({}, pt, seed_b, asm, dbg, info_map, silent=True) is not None:
        seeds.append(seed_b)

    _FORK_PROBE_CTX.clear()
    _FORK_PROBE_CTX.update(pt=pt, seeds=seeds, asm=asm, dbg=dbg, info_map=info_map)
    items = sorted(validParameters.items())
    workers = max(1, min(int(jobs), 8))
    discovered_map: dict[str, list[Any]] = {}

    def _run_fork_batches(batch_list: list[list[tuple[str, Any]]]) -> list[tuple[str, list[Any]]]:
        """Run parameter batches in parallel forked processes from the main thread (fork-safe)."""
        mp_ctx = multiprocessing.get_context("fork")
        launched: list[tuple[Any, list[tuple[str, Any]], Path]] = []

        for chunk in batch_list:
            if not chunk:
                continue
            fd, tmp_name = tempfile.mkstemp(prefix="salbotile_probe_", suffix=".json")
            os.close(fd)
            tmp_path = Path(tmp_name)

            def _child(items_chunk: list[tuple[str, Any]] = chunk, out_file: Path = tmp_path) -> None:
                out: list[list[Any]] = []
                for it in items_chunk:
                    r = _probe_single_param_worker(it)
                    if r is not None:
                        out.append([r[0], r[1]])
                out_file.write_text(json.dumps(out), encoding="utf-8")

            proc = mp_ctx.Process(target=_child)
            proc.start()
            launched.append((proc, chunk, tmp_path))

        collected: list[tuple[str, list[Any]]] = []
        failed_chunks: list[list[tuple[str, Any]]] = []
        for proc, chunk, tmp_path in launched:
            try:
                proc.join(timeout=60)
                if proc.is_alive():
                    proc.kill()
                    proc.join(timeout=2)
                if proc.exitcode == 0 and tmp_path.is_file() and tmp_path.stat().st_size > 0:
                    parsed = json.loads(tmp_path.read_text(encoding="utf-8"))
                    collected.extend((str(k), list(v)) for k, v in parsed)
                elif len(chunk) > 1:
                    failed_chunks.append(chunk)
            finally:
                tmp_path.unlink(missing_ok=True)

        # Binary-split any batch that crashed (e.g. C++ SIGSEGV inside rocisa on one knob) so
        # only the single crashing parameter is skipped and every sibling knob is preserved.
        if failed_chunks:
            split_batches: list[list[tuple[str, Any]]] = []
            for chunk in failed_chunks:
                mid = len(chunk) // 2
                split_batches.append(chunk[:mid])
                split_batches.append(chunk[mid:])
            collected.extend(_run_fork_batches(split_batches))
        return collected

    try:
        chunks = [items[i::workers] for i in range(workers)]
        for k_name, v_list in _run_fork_batches([c for c in chunks if c]):
            discovered_map[k_name] = v_list
    finally:
        _FORK_PROBE_CTX.clear()

    # Add runtime UserArgs dispatch knobs declared by TensileLite's InternalSupportParams.
    isp = base_sol.get("InternalSupportParams") or {}
    isp_keys: list[str] = []
    if isp.get("SupportUserGSU"):
        isp_keys.append("GlobalSplitU")
        if "GlobalSplitU" not in discovered_map:
            gsu_dom = [v for v in (1, 2, 4) if v in set(validParameters.get("GlobalSplitU", []))]
            if len(gsu_dom) >= 2:
                discovered_map["GlobalSplitU"] = gsu_dom
    if isp.get("SupportCustomWGM"):
        isp_keys.append("WorkGroupMapping")
        if "WorkGroupMapping" not in discovered_map:
            wgm_dom = [v for v in (1, 4, 8, 16) if v in set(validParameters.get("WorkGroupMapping", []))]
            if len(wgm_dom) >= 2:
                discovered_map["WorkGroupMapping"] = wgm_dom
    if isp.get("SupportCustomStaggerU"):
        isp_keys.append("StaggerU")
        if "StaggerU" not in discovered_map:
            stag_dom = [v for v in (0, 16, 32) if v in set(validParameters.get("StaggerU", []))]
            if len(stag_dom) >= 2:
                discovered_map["StaggerU"] = stag_dom
    if info.archCaps.get("NumXCD", 1) > 1 or info.asmCaps.get("HasMFMA"):
        isp_keys.append("WorkGroupMappingXCC")
        if "WorkGroupMappingXCC" not in discovered_map:
            xcc_dom = [v for v in (1, 8) if v in set(validParameters.get("WorkGroupMappingXCC", []))]
            if len(xcc_dom) >= 2:
                discovered_map["WorkGroupMappingXCC"] = xcc_dom

    # Resolve initial defaults from TensileLite's baseline seed before optional GPU smoke pruning.
    pre_defaults: dict[str, Any] = {}
    for key, vals in discovered_map.items():
        if key in seed_a and seed_a[key] in vals:
            pre_defaults[key] = seed_a[key]
        elif key in base_sol and base_sol[key] in vals:
            pre_defaults[key] = base_sol[key]
        else:
            pre_defaults[key] = vals[0]

    if gpu_validate and discovered_map:
        discovered_map = _gpu_smoke_validate_discovered_knobs(
            discovered_map,
            seed_a,
            pre_defaults,
            arch=arch,
            pt=pt,
            asm=asm,
            dbg=dbg,
            info_map=info_map,
            seed_b=seeds[1] if len(seeds) > 1 else None,
            device=device,
            jobs=jobs,
            runner_bin=runner_bin,
            keep_keys=isp_keys,
        )

    # Build sparse-warmup defaults straight from TensileLite's baseline solution so initial
    # sampling perturbs a few knobs at a time away from known-valid defaults while tile geometry
    # (MatrixInstruction / ThreadTile / WorkGroup) stays fully stratified on every sample.
    defaults: dict[str, Any] = {}
    for key in sorted(discovered_map.keys()):
        vals = discovered_map[key]
        fork_params.append({key: vals})
        if key in pre_defaults and pre_defaults[key] in vals:
            defaults[key] = pre_defaults[key]
        else:
            defaults[key] = vals[0]

    # Preserve any non-forked baseline seed keys (e.g. SIMT vector widths or ScheduleIterAlg=1)
    # as singleton fork entries so TensileLite's YAML step matches the validated seed cleanly.
    forked_keys = {next(iter(item.keys())) for item in fork_params}
    for key, val in seed_overrides.items():
        if key not in forked_keys and key not in ("MatrixInstruction", "ThreadTile", "WorkGroup"):
            fork_params.append({key: [val]})

    try:
        resolved_cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(
            json.dumps({"fork_params": fork_params, "defaults": defaults}, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass

    return fork_params, defaults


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
    discovered_space: tuple[list[dict[str, Any]], dict[str, Any]] | None = None,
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

    resolved_caps = dict(caps) if caps is not None else probe_arch_capabilities(arch)
    param_defaults: dict[str, Any] | None = None
    if discovered_space is not None:
        fork_params, param_defaults = discovered_space
    elif caps is None and base_matrix_instructions is None:
        live = discover_tensile_space(
            arch,
            dtype_key,
            problem_type,
            resolved_caps,
            jobs=cpu_threads,
            device=device,
        )
        if live is not None:
            fork_params, param_defaults = live
        else:
            probed_mi4 = probe_supported_matrix_instructions(arch, dtype_key)
            fork_params = build_auto_fork_params(
                arch,
                dtype_key,
                resolved_caps,
                base_matrix_instructions=probed_mi4,
            )
    else:
        fork_params = build_auto_fork_params(
            arch,
            dtype_key,
            resolved_caps,
            base_matrix_instructions=base_matrix_instructions,
        )

    step_dict: dict[str, Any] = {
        "InitialSolutionParameters": None,
        "BenchmarkCommonParameters": [{"KernelLanguage": ["Assembly"]}],
        "ForkParameters": fork_params,
        "BenchmarkForkParameters": None,
        "JoinParameters": None,
        "BenchmarkJoinParameters": None,
        "BenchmarkFinalParameters": final_params,
    }

    backend_cfg: dict[str, Any] = {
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
    }
    if param_defaults:
        backend_cfg["param_defaults"] = param_defaults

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
            "Config": backend_cfg,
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
