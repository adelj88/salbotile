"""ROCm installation auto-detection (system + pip/rocm-sdk) and TensileLite library export.

Turns tuned `3_LibraryLogic/*.yaml` outputs into a standalone device library usable directly by
an installed ROCm stack (via `HIPBLASLT_TENSILE_LIBPATH` or `HIPSPARSELT_TENSILE_LIBPATH`)
without rebuilding ROCm or `rocm-libraries`.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Sequence

import yaml


LIBRARY_ENV_VARS: dict[str, str] = {
    "hipblaslt": "HIPBLASLT_TENSILE_LIBPATH",
    "hipsparselt": "HIPSPARSELT_TENSILE_LIBPATH",
}


@dataclass(frozen=True)
class ExportResult:
    """Summary of an exported standalone TensileLite device library directory."""

    export_dir: Path
    libpath_dir: Path
    arch: str
    library: str
    env_var: str
    library_format: str
    generated_files: list[Path]
    linked_stock_files: list[Path]
    stock_lib_dir: Path | None


def detect_rocm_root() -> Path | None:
    """Detect the active ROCm root across `$ROCM_PATH`, pip `rocm-sdk`, `PATH`, and `/opt/rocm`."""
    env_rocm = os.environ.get("ROCM_PATH")
    if env_rocm:
        cand = Path(env_rocm).expanduser().resolve()
        if cand.is_dir():
            return cand

    # 1. pip-installed ROCm SDK (`rocm-sdk` CLI from TheRock / AMD Python wheels).
    rocm_sdk_cli = shutil.which("rocm-sdk")
    if rocm_sdk_cli:
        try:
            out = subprocess.check_output(
                [rocm_sdk_cli, "path", "--root"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=10,
            ).strip()
            if out and Path(out).is_dir():
                return Path(out).resolve()
        except Exception:
            pass

    # 2. pip-installed `_rocm_sdk_core` package in the active Python environment.
    for pkg_name in ("_rocm_sdk_core", "rocm_sdk"):
        try:
            spec = importlib.util.find_spec(pkg_name)
        except Exception:
            spec = None
        if spec is not None and spec.origin:
            pkg_dir = Path(spec.origin).resolve().parent
            if (pkg_dir / "bin").is_dir() or (pkg_dir / "lib").is_dir():
                return pkg_dir

    # 3. Infer from ROCm binaries already on PATH.
    for binary in ("rocm_agent_enumerator", "amdclang++", "hipcc"):
        found = shutil.which(binary)
        if found:
            root = Path(found).resolve().parents[1]
            if (root / "lib").is_dir():
                return root

    # 4. System default.
    opt_rocm = Path("/opt/rocm")
    if opt_rocm.is_dir():
        return opt_rocm
    return None


def detect_stock_tensile_lib_dir(
    arch: str,
    *,
    library: str = "hipblaslt",
    rocm_root: Path | None = None,
) -> Path | None:
    """Locate the installed ROCm TensileLite library directory for `library` and `arch`.

    Handles both standard ROCm installs (`<rocm_root>/lib/<library>/library[/<arch>]`) and
    pip `rocm-sdk` wheel layouts (`_rocm_sdk_libraries_<arch>` / `_rocm_sdk_libraries_custom`).
    """
    lib_key = library.strip().lower()
    search_roots: list[Path] = []

    resolved_root = rocm_root if rocm_root is not None else detect_rocm_root()
    if resolved_root is not None:
        search_roots.append(resolved_root)

    for pkg_name in (f"_rocm_sdk_libraries_{arch}", "_rocm_sdk_libraries_custom"):
        try:
            spec = importlib.util.find_spec(pkg_name)
        except Exception:
            spec = None
        if spec is not None and spec.origin:
            search_roots.append(Path(spec.origin).resolve().parent)

    for root in search_roots:
        for rel in (
            Path("lib") / lib_key / "library" / arch,
            Path("lib64") / lib_key / "library" / arch,
            Path("lib") / lib_key / "library",
            Path("lib64") / lib_key / "library",
        ):
            cand = root / rel
            if cand.is_dir():
                return cand
    return None


def resolve_library_format(requested: str = "msgpack") -> str:
    """Validate requested format (`msgpack` default for stock `libhipblaslt.so`, or `yaml`)."""
    req = requested.strip().lower()
    if req == "msgpack":
        if importlib.util.find_spec("msgpack") is None:
            raise RuntimeError(
                "Exporting msgpack (.dat) libraries for stock ROCm requires the `msgpack` package.\n"
                "Install it with `pip install msgpack` (or pass `--library-format yaml` only if "
                "your host library was built with HIPBLASLT_ENABLE_YAML=ON)."
            )
        return "msgpack"
    if req == "yaml":
        return "yaml"
    raise ValueError(f"Unsupported library_format {requested!r}; use msgpack or yaml")


def _stage_normalized_logic_dir(logic_path: Path, staged_dir: Path) -> int:
    """Copy `3_LibraryLogic/**/*.yaml` into `staged_dir` with TensileCreateLibrary-safe normalization.

    TensileLite's `LibraryLogic` serializes derived `LocalReadVectorWidthA/B` (e.g. `8` on FP16
    WMMA) while omitting `LocalReadVectorWidth: -1`, which causes `TensileCreateLibrary` to take
    the explicit-value validation branch and spuriously reject `LocalReadVectorWidthA < 16`.
    Resetting `LocalReadVectorWidthA/B` to `-1` when `LocalReadVectorWidth` is unset/-1 restores
    the exact auto-derivation path used during benchmarking without mutating `3_LibraryLogic`.
    """
    staged_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for src in sorted(logic_path.rglob("*.yaml")):
        rel = src.relative_to(logic_path)
        dst = staged_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        doc = yaml.safe_load(src.read_text(encoding="utf-8"))
        if isinstance(doc, dict) and isinstance(doc.get("Solutions"), list):
            for sol in doc["Solutions"]:
                if not isinstance(sol, dict):
                    continue
                if sol.get("LocalReadVectorWidth") in (None, -1):
                    if "LocalReadVectorWidthA" in sol:
                        sol["LocalReadVectorWidthA"] = -1
                    if "LocalReadVectorWidthB" in sol:
                        sol["LocalReadVectorWidthB"] = -1
            dst.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
        else:
            shutil.copy2(src, dst)
        count += 1
    return count


def _symlink_stock_fallbacks(
    *,
    target_dir: Path,
    stock_lib_dir: Path | None,
    arch: str,
    include_all_fallbacks: bool = True,
) -> list[Path]:
    """Symlink stock fallback kernels/metadata that do not collide with newly tuned artifacts."""
    linked: list[Path] = []
    if stock_lib_dir is None or not stock_lib_dir.is_dir():
        return linked

    existing_names = {p.name for p in target_dir.iterdir()}
    existing_stems = {
        p.name.removesuffix(".zlib").removesuffix(".dat").removesuffix(".yaml")
        for p in target_dir.iterdir()
    }

    for item in sorted(stock_lib_dir.iterdir()):
        if not item.is_file():
            continue
        is_ext_kernel = item.name.startswith("Kernels.so-") and arch in item.name
        if not include_all_fallbacks and not is_ext_kernel:
            continue
        if item.name in existing_names:
            continue
        stem = item.name.removesuffix(".zlib").removesuffix(".dat").removesuffix(".yaml")
        if stem in existing_stems and not is_ext_kernel:
            continue
        dst = target_dir / item.name
        if not dst.exists() and not dst.is_symlink():
            dst.symlink_to(item)
            linked.append(dst)
    return linked


def export_tensile_library(
    logic_dir: Path,
    export_dir: Path,
    *,
    arch: str,
    library: str = "hipblaslt",
    jobs: int = 4,
    library_format: str = "msgpack",
    rocm_root: Path | None = None,
    extra_pythonpaths: Sequence[str | Path] = (),
    include_stock_fallbacks: bool = False,
) -> ExportResult:
    """Build a standalone TensileLite device library from `logic_dir` ready for stock ROCm."""
    lib_key = library.strip().lower()
    if lib_key not in LIBRARY_ENV_VARS:
        raise ValueError(
            f"Unsupported library {library!r}; choose from {sorted(LIBRARY_ENV_VARS.keys())}"
        )

    logic_path = Path(logic_dir).expanduser().resolve()
    if not logic_path.is_dir() or not list(logic_path.rglob("*.yaml")):
        raise FileNotFoundError(f"No LibraryLogic *.yaml files found in {logic_path}")

    fmt = resolve_library_format(library_format)

    out_root = Path(export_dir).expanduser().resolve()
    build_stage = out_root / "_tcl_build"
    if build_stage.exists():
        shutil.rmtree(build_stage)
    staged_logic = build_stage / "logic_staged"
    tcl_out = build_stage / "out"
    tcl_out.mkdir(parents=True, exist_ok=True)
    _stage_normalized_logic_dir(logic_path, staged_logic)

    resolved_root = rocm_root if rocm_root is not None else detect_rocm_root()

    cmd = [
        sys.executable,
        "-m",
        "Tensile.TensileCreateLibrary",
        f"--architecture={arch}",
        f"--library-format={fmt}",
        f"--jobs={max(1, int(jobs))}",
        "--no-enumerate",
        str(staged_logic),
        str(tcl_out),
        "HIP",
    ]
    if resolved_root is not None:
        amdclang = resolved_root / "bin" / "amdclang++"
        amdclang_c = resolved_root / "bin" / "amdclang"
        bundler = resolved_root / "lib" / "llvm" / "bin" / "clang-offload-bundler"
        if amdclang.is_file():
            cmd.insert(3, f"--cxx-compiler={amdclang}")
            cmd.insert(3, f"--assembler={amdclang}")
        if amdclang_c.is_file():
            cmd.insert(3, f"--c-compiler={amdclang_c}")
        if bundler.is_file():
            cmd.insert(3, f"--offload-bundler={bundler}")

    env = dict(os.environ)
    py_parts = [str(Path(p).resolve()) for p in extra_pythonpaths if p]
    for p in sys.path:
        if p and p not in py_parts:
            py_parts.append(p)
    env["PYTHONPATH"] = os.pathsep.join(py_parts)
    if resolved_root is not None:
        rocm_bin = str(resolved_root / "bin")
        llvm_bin = str(resolved_root / "lib" / "llvm" / "bin")
        env["PATH"] = os.pathsep.join([rocm_bin, llvm_bin, env.get("PATH", "")])

    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"TensileCreateLibrary failed (rc={proc.returncode}):\n"
            f"{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
        )

    tcl_arch_dir = tcl_out / "library" / arch
    tcl_lib_dir = tcl_arch_dir if tcl_arch_dir.is_dir() else (tcl_out / "library")
    if not tcl_lib_dir.is_dir():
        raise RuntimeError(f"TensileCreateLibrary did not produce {tcl_lib_dir}")

    # Match stock ROCm layout (`<export_dir>/<arch>` when stock uses per-arch subdirs, else flat).
    stock_dir = detect_stock_tensile_lib_dir(arch, library=lib_key, rocm_root=resolved_root)
    use_arch_subdir = stock_dir is not None and stock_dir.name == arch
    target_dir = (out_root / arch) if use_arch_subdir else out_root
    target_dir.mkdir(parents=True, exist_ok=True)

    generated: list[Path] = []
    for item in sorted(tcl_lib_dir.iterdir()):
        if not item.is_file():
            continue
        dst = target_dir / item.name
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        shutil.copy2(item, dst)
        generated.append(dst)

    if not generated:
        raise RuntimeError(f"TensileCreateLibrary produced no library files in {tcl_lib_dir}")

    shutil.rmtree(build_stage, ignore_errors=True)

    linked = _symlink_stock_fallbacks(
        target_dir=target_dir,
        stock_lib_dir=stock_dir,
        arch=arch,
        include_all_fallbacks=include_stock_fallbacks,
    )

    return ExportResult(
        export_dir=out_root,
        libpath_dir=target_dir,
        arch=arch,
        library=lib_key,
        env_var=LIBRARY_ENV_VARS[lib_key],
        library_format=fmt,
        generated_files=generated,
        linked_stock_files=linked,
        stock_lib_dir=stock_dir,
    )
