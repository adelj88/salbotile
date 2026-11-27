"""Incremental in-process TensileLite .o object cache and compact code-object packager."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import shutil
from typing import Any, Mapping, Sequence

from salbo import Config, canonical_key

from .space import build_single_solution


@dataclass(frozen=True)
class CompiledArtifact:
    """Cached compiled TensileLite solution object and its `.o` file on disk."""

    solution: Any
    obj_path: Path
    solution_name: str
    kernel_name: str


class IncrementalObjectCache:
    """Compiles each unique TensileLite assembly kernel at most once and caches its `.o` file.

    Across selective-shape rounds, previously built kernels incur zero codegen or assembly time:
    only newly proposed kernels run `KernelWriterAssembly` + `Assembler`, and only the active
    round's `.o` files are relinked via Tensile's `Linker` into a compact `.co`.
    """

    def __init__(
        self,
        *,
        work_dir: Path,
        problem_type: Any,
        constant_params: Mapping[str, Any],
        assembler: Any,
        debug_config: Any,
        isa_info_map: Mapping[Any, Any],
        gfx_name: str,
        jobs: int = 4,
    ) -> None:
        from Tensile.Toolchain.Component import Bundler, Compiler, Linker
        from Tensile.Toolchain.Validators import ToolchainDefaults, validateToolchain

        self.work_dir = Path(work_dir)
        self.obj_dir = self.work_dir / "obj_cache"
        self.obj_dir.mkdir(parents=True, exist_ok=True)

        self.problem_type = problem_type
        self.constant_params = constant_params
        self.assembler = assembler
        self.linker = Linker(assembler.path, "sha1")
        self.compiler = Compiler(assembler.path, "sha1")
        bundler_path = validateToolchain(ToolchainDefaults.OFFLOAD_BUNDLER)
        self.bundler = Bundler(bundler_path)
        self.debug_config = debug_config
        self.isa_info_map = isa_info_map
        self.gfx_name = gfx_name
        self.jobs = max(1, int(jobs))

        self._artifacts: dict[tuple[Any, ...], CompiledArtifact | None] = {}
        self._failure_reasons: dict[tuple[Any, ...], str] = {}

    def get_failure_reason(self, cfg: Config) -> str | None:
        return self._failure_reasons.get(canonical_key(cfg))

    def ensure_compiled(
        self,
        configs: Sequence[Config],
    ) -> tuple[dict[tuple[Any, ...], CompiledArtifact], dict[tuple[Any, ...], str]]:
        """Ensure every config in `configs` is built into `.o`, compiling only uncached ones."""
        from Tensile.KernelWriterAssembly import KernelWriterAssembly
        from Tensile.SolutionStructs.Naming import getKernelNameMin, getSolutionNameMin

        to_build: list[tuple[tuple[Any, ...], Config]] = []
        seen_batch: set[tuple[Any, ...]] = set()
        for cfg in configs:
            ck = canonical_key(cfg)
            if ck in seen_batch:
                continue
            seen_batch.add(ck)
            if ck not in self._artifacts:
                to_build.append((ck, cfg))

        def _compile_one(ck: tuple[Any, ...], cfg: Config) -> tuple[tuple[Any, ...], CompiledArtifact | None, str]:
            sol = build_single_solution(
                cfg,
                self.problem_type,
                self.constant_params,
                self.assembler,
                self.debug_config,
                self.isa_info_map,
                silent=True,
            )
            if sol is None:
                return ck, None, "solution_rejected"

            sol_name = getSolutionNameMin(sol, self.debug_config.splitGSU)
            kern_name = getKernelNameMin(sol, self.debug_config.splitGSU)
            sol["SolutionNameMin"] = sol_name
            sol["KernelNameMin"] = kern_name

            digest = hashlib.sha1(f"{self.gfx_name}:{kern_name}".encode("utf-8")).hexdigest()[:16]
            asm_path = self.obj_dir / f"k_{digest}.s"
            obj_path = self.obj_dir / f"k_{digest}.o"

            if not obj_path.is_file():
                kernels = sol.getKernels()
                if not kernels:
                    return ck, None, "solution_rejected"
                kernel = kernels[0]
                kernel.duplicate = False
                writer = KernelWriterAssembly(self.assembler, self.debug_config)
                try:
                    err, src = writer.getSourceFileString(kernel)
                except Exception as exc:
                    reason = "vgpr_spill" if "vgpr" in str(exc).lower() else "compile_failed"
                    return ck, None, reason
                if err != 0 or not src:
                    return ck, None, "vgpr_spill"

                tmp_asm = self.obj_dir / f"k_{digest}.tmp.s"
                tmp_obj = self.obj_dir / f"k_{digest}.tmp.o"
                try:
                    tmp_asm.write_text(src, encoding="utf-8")
                    wave_size = int(kernel.get("WavefrontSize", sol.get("WavefrontSize", 32)))
                    self.assembler(self.gfx_name, wave_size, str(tmp_asm), str(tmp_obj))
                    os.replace(tmp_asm, asm_path)
                    os.replace(tmp_obj, obj_path)
                except Exception:
                    tmp_asm.unlink(missing_ok=True)
                    tmp_obj.unlink(missing_ok=True)
                    return ck, None, "compile_failed"

            return (
                ck,
                CompiledArtifact(
                    solution=sol,
                    obj_path=obj_path,
                    solution_name=sol_name,
                    kernel_name=kern_name,
                ),
                "",
            )

        if to_build:
            workers = min(self.jobs, len(to_build))
            if workers <= 1:
                results = [_compile_one(ck, cfg) for ck, cfg in to_build]
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futs = [pool.submit(_compile_one, ck, cfg) for ck, cfg in to_build]
                    results = [f.result() for f in futs]

            for ck, artifact, reason in results:
                self._artifacts[ck] = artifact
                if artifact is None:
                    self._failure_reasons[ck] = reason or "compile_failed"

        ready: dict[tuple[Any, ...], CompiledArtifact] = {}
        failed: dict[tuple[Any, ...], str] = {}
        for cfg in configs:
            ck = canonical_key(cfg)
            art = self._artifacts.get(ck)
            if art is not None:
                ready[ck] = art
            else:
                failed[ck] = self._failure_reasons.get(ck, "compile_failed")
        return ready, failed

    def package_round(
        self,
        artifacts: Sequence[CompiledArtifact],
        round_dir: Path,
    ) -> tuple[list[Path], Path, list[str]]:
        """Relink `artifacts` into a round `.co` and write its TensileLibrary metadata file."""
        from Tensile import LibraryIO
        from Tensile.Common import state
        from Tensile.Common.GlobalParameters import globalParameters
        from Tensile.KernelHelperNaming import KernelHelperEnum, initHelperKernelObjects
        from Tensile.SolutionLibrary import MasterSolutionLibrary
        from Tensile.TensileCreateLibrary.Run import (
            KERNEL_HELPER_FILENAME_CPP,
            KERNEL_HELPER_FILENAME_H,
            copyStaticFiles,
            writeHelpers,
        )
        from Tensile.Toolchain.Source import buildSourceCodeObjectFiles

        if round_dir.exists():
            shutil.rmtree(round_dir)
        lib_root = round_dir / "library"
        lib_dir = lib_root / self.gfx_name
        lib_dir.mkdir(parents=True, exist_ok=True)

        # Deduplicate object files (multiple solutions can share a kernel binary) before linking.
        unique_objs: list[str] = []
        seen_objs: set[str] = set()
        solutions: list[Any] = []
        helper_objs: list[Any] = []
        seen_helpers: set[str] = set()
        for idx, art in enumerate(artifacts):
            art.solution["SolutionIndex"] = idx
            solutions.append(art.solution)
            obj_str = str(art.obj_path)
            if obj_str not in seen_objs:
                seen_objs.add(obj_str)
                unique_objs.append(obj_str)
            for ko in initHelperKernelObjects(
                art.solution, KernelHelperEnum.All, str(self.assembler.path), self.isa_info_map
            ):
                hname = ko.getKernelName()
                if hname not in seen_helpers:
                    seen_helpers.add(hname)
                    helper_objs.append(ko)

        co_path = lib_dir / f"TensileLibrary_{self.gfx_name}.co"
        self.linker(unique_objs, str(co_path))
        code_objects: list[Path] = [co_path]

        # Build/restore required helper kernels (e.g. PostGSU / BetaOnly) via Tensile's HelperKernelCache.
        if helper_objs:
            copyStaticFiles(round_dir)
            writeHelpers(
                round_dir, helper_objs, KERNEL_HELPER_FILENAME_CPP, KERNEL_HELPER_FILENAME_H
            )
            helper_cos = buildSourceCodeObjectFiles(
                self.compiler,
                self.bundler,
                lib_root,
                round_dir / "tmp_helper_obj",
                round_dir,
                round_dir / KERNEL_HELPER_FILENAME_CPP,
                [self.gfx_name],
            )
            for hco in helper_cos:
                code_objects.append(Path(hco))

        lib_format = globalParameters.get("LibraryFormat", "yaml")
        lib_base = lib_dir / "TensileLibrary"
        lib_ext = ".yaml" if lib_format == "yaml" else ".dat"
        lib_full = Path(str(lib_base) + lib_ext)

        lib_obj = MasterSolutionLibrary.BenchmarkingLibrary(
            solutions,
            self.assembler,
            self.debug_config.splitGSU,
            self.debug_config.printSolutionRejectionReason,
            self.debug_config.printIndexAssignmentInfo,
            self.isa_info_map,
        )
        lib_obj.applyNaming(self.debug_config.splitGSU)
        LibraryIO.write(str(lib_base), state(lib_obj), lib_format)
        final_names = [lib_obj.solutions[idx].name for idx in range(len(artifacts))]
        return code_objects, lib_full, final_names
