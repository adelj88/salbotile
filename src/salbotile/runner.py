"""Persistent TensileLite benchmark evaluator backed by `salbotile_runner` and `IncrementalObjectCache`.

`salbotile_runner` links directly against TensileLite's `libtensilelite-client-common.a`
(`parse_args`, `ClientProblemFactory`, `DataInitialization`, rotating buffers, and all
solution predicates / `MaxWorkspaceSize` guards). It accepts the exact same
`ClientParameters.ini` / CLI flags as `tensilelite-client` while keeping GPU tensors
allocated and initialized once across all optimization rounds.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
from typing import Any, Mapping, Sequence

import numpy as np

from salbo import Config, Infeasible, canonical_key

from .cache import CompiledArtifact, IncrementalObjectCache
from .evaluation import BatchEvaluation, INVALID_SCORE
from .selective import ShapeSpec


READY_BANNER = "SALBO_RUNNER_READY"


class PersistentServerProcess:
    """Manages one long-lived `salbotile_runner` subprocess initialized from a ClientParameters.ini."""

    def __init__(self, runner_bin: str, base_ini: Path) -> None:
        self.runner_bin = str(runner_bin)
        self.base_ini = Path(base_ini)
        self._stderr_log_path = self.base_ini.with_suffix(".runner.log")
        self._stderr_handle: Any = None
        self._proc: subprocess.Popen[str] | None = None
        self._last_lib_file: Path | None = None
        self._last_code_objects: list[Path] = []

    def start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        # Write stderr to a file instead of an unread PIPE so verbose TensileLite validator
        # output can never fill the OS pipe buffer and deadlock the runner.
        self._stderr_log_path.parent.mkdir(parents=True, exist_ok=True)
        self._stderr_handle = open(self._stderr_log_path, "w", encoding="utf-8")
        self._proc = subprocess.Popen(
            [self.runner_bin, "--config-file", str(self.base_ini)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_handle,
            text=True,
            bufsize=1,
        )
        assert self._proc.stdout is not None
        seen_lines: list[str] = []
        while True:
            line = self._proc.stdout.readline()
            if not line:
                self.close()
                err = ""
                if self._stderr_log_path.is_file():
                    err = self._stderr_log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
                raise RuntimeError(
                    f"Persistent runner '{self.runner_bin}' exited before {READY_BANNER} "
                    f"(stdout={seen_lines!r}): {err}"
                )
            stripped = line.strip()
            if stripped.startswith(READY_BANNER):
                return
            seen_lines.append(stripped)

    def _send(self, line: str) -> str:
        self.start()
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        try:
            self._proc.stdin.write(line + "\n")
            self._proc.stdin.flush()
            resp = self._proc.stdout.readline().strip()
            if not resp:
                self.restart()
                return "ERR empty_response"
            return resp
        except Exception as exc:
            self.restart()
            return f"ERR {exc}"

    def load_round(self, lib_file: Path, code_objects: Sequence[Path]) -> bool:
        self._last_lib_file = lib_file
        self._last_code_objects = list(code_objects)
        co_str = " ".join(str(p) for p in code_objects)
        resp = self._send(f"LOAD {lib_file} {len(code_objects)} {co_str}")
        if resp.startswith("OK"):
            return True
        self.restart()
        resp = self._send(f"LOAD {lib_file} {len(code_objects)} {co_str}")
        return resp.startswith("OK")

    def bench_result(
        self,
        sol_idx: int,
        prob_idx: int,
        *,
        warmup: int,
        iters: int,
        validate: bool = True,
    ) -> tuple[float | None, str | None]:
        """Run one benchmark call and return `(gflops, None)` or `(None, error_reason)`."""
        val_flag = 1 if validate else 0
        resp = self._send(f"BENCH {sol_idx} {prob_idx} {warmup} {iters} {val_flag}")
        parts = resp.split()
        if len(parts) >= 2 and parts[0] == "OK":
            try:
                val = float(parts[1])
                return (val, None) if val > 0.0 else (None, "non_positive_score")
            except ValueError:
                return None, "invalid_response"
        reason = parts[1] if len(parts) >= 2 and parts[0] == "ERR" else "benchmark_failed"
        # Restart and replay LOAD if a kernel left the HIP context in a sticky fault state.
        if any(tok in resp for tok in ("launch_failed", "sync_failed")):
            self.restart()
            if self._last_lib_file is not None and self._last_code_objects:
                co_str = " ".join(str(p) for p in self._last_code_objects)
                self._send(
                    f"LOAD {self._last_lib_file} {len(self._last_code_objects)} {co_str}"
                )
        return None, reason

    def bench(
        self,
        sol_idx: int,
        prob_idx: int,
        *,
        warmup: int,
        iters: int,
    ) -> float | None:
        val, _ = self.bench_result(sol_idx, prob_idx, warmup=warmup, iters=iters)
        return val

    def restart(self) -> None:
        self.close()
        self.start()

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.poll() is None and self._proc.stdin is not None:
                    self._proc.stdin.write("QUIT\n")
                    self._proc.stdin.flush()
                    self._proc.wait(timeout=5)
            except Exception:
                try:
                    self._proc.kill()
                    self._proc.wait(timeout=2)
                except Exception:
                    pass
            finally:
                for pipe in (self._proc.stdin, self._proc.stdout):
                    if pipe is not None:
                        try:
                            pipe.close()
                        except Exception:
                            pass
            self._proc = None
        if self._stderr_handle is not None:
            try:
                self._stderr_handle.close()
            except Exception:
                pass
            self._stderr_handle = None


class SelectiveTensileRunner:
    """Compiles uncached kernels once and evaluates selective or full `(kernel, shape)` batches.

    Uses the persistent `salbotile_runner` binary initialized from TensileLite's standard
    `ClientParameters.ini` so all TensileLite options, extensions, and guards are honored.
    """

    def __init__(
        self,
        *,
        work_dir: Path,
        benchmark_step: Any,
        problem_type: Any,
        constant_params: Mapping[str, Any],
        assembler: Any,
        debug_config: Any,
        isa_info_map: Mapping[Any, Any],
        gfx_name: str,
        device_id: int = 0,
        jobs: int = 4,
        runner_bin: str | None = None,
        warmup: int = 5,
        iters: int = 10,
        search_validate_elements: int = 32,
    ) -> None:
        resolved_bin = self._resolve_runner_bin(runner_bin)
        if resolved_bin is None:
            raise RuntimeError(
                "Persistent runner `salbotile_runner` was not found. Build it once against your "
                "TensileLite build directory:\n"
                "  ./cpp/build.sh /path/to/tensilelite/build_tmp\n"
                "or point SALBOTILE_RUNNER=/path/to/salbotile_runner."
            )

        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.benchmark_step = benchmark_step
        self.problem_type = problem_type
        self.debug_config = debug_config
        self.gfx_name = gfx_name
        self.device_id = int(device_id)
        self.warmup = max(1, int(warmup))
        self.iters = max(1, int(iters))
        self.search_validate_elements = max(0, int(search_validate_elements))
        self._round_counter = 0

        self.cache = IncrementalObjectCache(
            work_dir=self.work_dir,
            problem_type=problem_type,
            constant_params=constant_params,
            assembler=assembler,
            debug_config=debug_config,
            isa_info_map=isa_info_map,
            gfx_name=gfx_name,
            jobs=jobs,
        )

        # Map each ShapeSpec to its exact problem index inside benchmarkStep.problemSizes.
        self._shape_to_prob_idx: dict[ShapeSpec, int] = {}
        problem_sizes = getattr(benchmark_step, "problemSizes", None)
        for idx, prob in enumerate(getattr(problem_sizes, "problems", None) or []):
            sizes = getattr(prob, "sizes", prob)
            spec = ShapeSpec.from_tensile_size(sizes)
            if spec not in self._shape_to_prob_idx:
                self._shape_to_prob_idx[spec] = idx

        base_ini = self._write_base_client_ini()
        self._server = PersistentServerProcess(resolved_bin, base_ini)

    def _write_base_client_ini(self) -> Path:
        """Write one standard TensileLite ClientParameters.ini covering all BenchmarkStep problems."""
        from Tensile.ClientWriter import writeClientConfigIni
        from Tensile.Common.GlobalParameters import globalParameters
        from Tensile.Contractions import ProblemType as ContractionsProblemType

        base_ini = self.work_dir / "BaseClientParameters.ini"
        dummy_csv = self.work_dir / "base_unused.csv"
        con_problem_type = ContractionsProblemType.FromOriginalState(self.problem_type)
        prev_val = globalParameters.get("NumElementsToValidate", 0)
        try:
            globalParameters["NumElementsToValidate"] = self.search_validate_elements
            writeClientConfigIni(
                True,
                self.benchmark_step.problemSizes,
                self.benchmark_step.biasTypeArgs,
                self.benchmark_step.factorDimArgs,
                self.benchmark_step.activationArgs,
                self.benchmark_step.icacheFlushArgs,
                con_problem_type,
                str(self.work_dir),
                [],
                str(dummy_csv),
                str(base_ini),
                self.device_id,
                self.gfx_name,
                libraryFile=str(self.work_dir / "unused_library.yaml"),
                gateTypeArgs=getattr(self.benchmark_step, "gateTypeArgs", None),
            )
        finally:
            globalParameters["NumElementsToValidate"] = prev_val
        return base_ini

    @staticmethod
    def _resolve_runner_bin(runner_bin: str | None) -> str | None:
        repo_cpp = Path(__file__).resolve().parents[2] / "cpp"
        candidates = [
            runner_bin,
            os.environ.get("SALBOTILE_RUNNER"),
            os.environ.get("SALBO_TENSILE_RUNNER"),
            str(repo_cpp / "salbotile_runner"),
        ]
        for cand in candidates:
            if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
                return cand
        return None

    def close(self) -> None:
        self._server.close()

    @property
    def has_persistent_server(self) -> bool:
        return True

    def evaluate_full_batch(
        self,
        configs: Sequence[Config],
        shapes: Sequence[ShapeSpec],
    ) -> BatchEvaluation:
        """Build `configs` incrementally and time every valid kernel across all `shapes`."""
        if not configs or not shapes:
            return BatchEvaluation(
                scores=np.full((max(1, len(shapes)), len(configs)), INVALID_SCORE, dtype=np.float64),
                n_built=0,
                n_valid=0,
                results_filename=None,
            )

        ready, _ = self.cache.ensure_compiled(configs)
        round_artifacts: list[CompiledArtifact] = []
        ck_to_sol_idx: dict[tuple[Any, ...], int] = {}
        cand_to_sol_idx: list[int | None] = []
        for cfg in configs:
            ck = canonical_key(cfg)
            art = ready.get(ck)
            if art is None:
                cand_to_sol_idx.append(None)
                continue
            if ck not in ck_to_sol_idx:
                ck_to_sol_idx[ck] = len(round_artifacts)
                round_artifacts.append(art)
            cand_to_sol_idx.append(ck_to_sol_idx[ck])

        aligned = np.full((len(shapes), len(configs)), INVALID_SCORE, dtype=np.float64)
        if not round_artifacts:
            return BatchEvaluation(scores=aligned, n_built=0, n_valid=0, results_filename=None)

        self._round_counter += 1
        round_dir = self.work_dir / f"round_{self._round_counter:04d}"
        code_objects, lib_file, _ = self.cache.package_round(round_artifacts, round_dir)
        if not self._server.load_round(lib_file, code_objects):
            return BatchEvaluation(
                scores=aligned, n_built=len(round_artifacts), n_valid=0, results_filename=None
            )

        # Outer loop over shapes so the server's cached rotating GPU inputs stay hot per shape.
        sol_scores = np.full((len(shapes), len(round_artifacts)), INVALID_SCORE, dtype=np.float64)
        for shape_idx, shape in enumerate(shapes):
            prob_idx = self._shape_to_prob_idx.get(shape, shape_idx)
            for sol_idx in range(len(round_artifacts)):
                gflops = self._server.bench(
                    sol_idx,
                    prob_idx,
                    warmup=self.warmup,
                    iters=self.iters,
                )
                if gflops is not None and gflops > 0.0:
                    sol_scores[shape_idx, sol_idx] = float(gflops)

        for cand_idx, sol_idx in enumerate(cand_to_sol_idx):
            if sol_idx is not None:
                aligned[:, cand_idx] = sol_scores[:, sol_idx]

        valid_cols = int(np.sum(np.all(np.isfinite(aligned) & (aligned > 0.0), axis=0)))
        return BatchEvaluation(
            scores=aligned,
            n_built=sum(1 for x in cand_to_sol_idx if x is not None),
            n_valid=valid_cols,
            results_filename=None,
        )

    def __call__(
        self,
        pairs: Sequence[tuple[Config, ShapeSpec]],
        *,
        validate: bool = True,
    ) -> list[Any]:
        """Evaluate a selective batch of `(config, shape)` pairs and return GFLOPS or `Infeasible`."""
        if not pairs:
            return []

        unique_cfgs = [cfg for cfg, _ in pairs]
        ready, failed = self.cache.ensure_compiled(unique_cfgs)

        round_artifacts: list[CompiledArtifact] = []
        ck_to_sol_idx: dict[tuple[Any, ...], int] = {}
        valid_indices: list[int] = []
        prob_sol_map: dict[int, int] = {}

        for pair_idx, (cfg, _) in enumerate(pairs):
            ck = canonical_key(cfg)
            art = ready.get(ck)
            if art is None:
                continue
            if ck not in ck_to_sol_idx:
                ck_to_sol_idx[ck] = len(round_artifacts)
                round_artifacts.append(art)
            sol_idx = ck_to_sol_idx[ck]
            local_idx = len(valid_indices)
            valid_indices.append(pair_idx)
            prob_sol_map[local_idx] = sol_idx

        outcomes: list[Any] = [
            Infeasible(failed.get(canonical_key(cfg), "compile_failed")) for cfg, _ in pairs
        ]
        if not valid_indices:
            return outcomes

        self._round_counter += 1
        round_dir = self.work_dir / f"round_{self._round_counter:04d}"
        code_objects, lib_file, _ = self.cache.package_round(round_artifacts, round_dir)

        if not self._server.load_round(lib_file, code_objects):
            for idx in valid_indices:
                outcomes[idx] = Infeasible("runner_load_failed")
            return outcomes

        # Group by problem index so rotating GPU inputs are prepared at most once per shape.
        ordered = sorted(
            enumerate(valid_indices),
            key=lambda item: self._shape_to_prob_idx.get(pairs[item[1]][1], -1),
        )
        for local_idx, pair_idx in ordered:
            sol_idx = prob_sol_map[local_idx]
            _, shape = pairs[pair_idx]
            prob_idx = self._shape_to_prob_idx.get(shape)
            if prob_idx is None:
                outcomes[pair_idx] = Infeasible("unknown_shape")
                continue
            gflops, err_reason = self._server.bench_result(
                sol_idx,
                prob_idx,
                warmup=self.warmup,
                iters=self.iters,
                validate=validate,
            )
            if gflops is None or gflops <= 0.0:
                outcomes[pair_idx] = Infeasible(err_reason or "benchmark_failed")
            else:
                outcomes[pair_idx] = float(gflops)
        return outcomes
