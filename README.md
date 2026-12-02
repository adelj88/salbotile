# SalboTile

SalboTile is a runtime-discovering [TensileLite](https://github.com/ROCm/rocm-libraries) kernel tuner and `OptimizationBackend` built on [SALBO](https://github.com/adelj88/salbo) (Random Forest surrogate, Laplace-EIC, `NicheArchive` MAP-Elites GA, and SCBO constrained Thompson sampling). It targets TensileLite (`hipBLASLt`, `hipSPARSELt`, and modern `rocBLAS` paths routed through `hipBLASLt`), not legacy classic Tensile.

## Purpose

This repository aims to:

- Eliminate manual YAML hand-pruning and hardcoded knob lists by discovering every active `ValidParameters` knob and valid hardware tile directly from TensileLite at runtime (assembly-stream diff + live GPU smoke validation, cached per `(arch, ProblemType)`).
- Automatically pick up any active TensileLite tuning knobs across dtypes (`fp16`, `bf16`, `fp32`, `fp64`, `i8`, `fp8`, `bf8`) and layouts (`NN`, `NT`, `TN`, `TT`) without code changes.
- Model both throughput and failures (register spills, validator rejections, launch errors, and numerical mismatches) online via Random Forest surrogates, `LaplaceFeasibility`, and `NicheArchive`.
- Cut multi-shape tuning wall time via selective `(kernel, shape)` scheduling, an incremental `.o` object cache, a persistent C++ runner linked to `libtensilelite-client-common.a`, and a zero-compile cross-sweep of compiled kernels.
- Support atomic checkpoint/resume (`step-XX__salbo.jsonl`) and standalone deployment (`HIPBLASLT_TENSILE_LIBPATH`) without rebuilding ROCm, while remaining compatible with custom TensileLite YAMLs.

## Overview

In conventional TensileLite tuning, Cartesian parameter grids grow combinatorially as `ForkParameters` are added, forcing users to prune YAML configs down to a narrow subset before running exhaustive sweeps or genetic algorithms (`DuctileBackend`). Leaving a config wide causes blind mutations to waste budget on VGPR spills, LDS overflows, and broken schedules; pruning too tightly excludes faster kernels before tuning starts.

SalboTile addresses this through four components:

- Runtime zero-hardcoding parameter discovery (`autospace.py`): detects the GPU at `--device`, probes supported `MatrixInstruction` / SIMT geometries via `Tensile + amdclang++`, perturbs every key in TensileLite's `ValidParameters` in crash-isolated forked workers to find knobs that alter emitted assembly or `InternalSupportParams` dispatch, and runs a one-time GPU smoke-validation pass on three complementary shapes (`2048^3`, `256x256x4096`, `768x1536x1024`) to drop broken or inert values automatically (cached on disk per `(arch, ProblemType)`).
- Positive and negative surrogate modeling (`selective.py`, `backend.py`): fits a Random Forest on feasible log GFLOPS, a `LaplaceFeasibility` classifier on infeasible outcomes (`EIC = EI * P_smooth(feasible)`), and a `NicheArchive` MAP-Elites genetic archive with coordinate-factored vector recombination and SCBO constrained Thompson sampling. On multi-shape suites, `ask_multi_context` with cost cooling (`EI / cost^alpha`) times informative `(kernel, shape)` pairs and finishes with a zero-compile cross-sweep of top compiled kernels across all shapes.
- Persistent C++ runner (`cpp/salbotile_runner.cpp`, `runner.py`): links directly against TensileLite's `libtensilelite-client-common.a` (`parse_args`, `ClientProblemFactory`, `DataInitialization`, `ReferenceValidator`, rotating buffers, and solution predicates/`MaxWorkspaceSize` guards). Before timing each solution, it resets GPU output buffer `D` and runs a clean 1-launch `ReferenceValidator` check (matching `tensilelite-client`'s lifecycle) so broken kernels are rejected immediately and learned during search.
- Incremental build cache and library export (`cache.py`, `export.py`): compiles each unique kernel at most once, relinks rounds with `ld.lld`, verifies final winners with Tensile's validation pass (preserving valid per-shape specialists when `tensilelite-client` exits with `returncode=0`), and optionally runs `TensileCreateLibrary --library-format=msgpack` to build a standalone `HIPBLASLT_TENSILE_LIBPATH` directory.

### Comparison with Stock TensileLite and Ductile

| Aspect | Stock TensileLite (Grid) | Ductile (`DuctileBackend`) | SalboTile (`SalboBackend`) |
|---|---|---|---|
| Search space | Hand-authored YAML; exhaustive Cartesian grid | Hand-authored YAML; GA over `ForkParameters` | Capability-driven automatic space (~5M configs) or any custom YAML |
| Failure and spill handling | Compiles and rejects blindly | Mutates blindly into spills and invalid configs | `LaplaceFeasibility` learns spills and online validation failures |
| Multi-shape scaling | Evaluates every config on every shape | Evaluates every generation on every shape | Context-aware `(kernel, shape)` selection + zero-compile cross-sweep |
| Benchmark harness | Spawns `tensilelite-client` per step | Spawns `tensilelite-client` every generation | Persistent `salbotile_runner` linked to `libtensilelite-client-common.a` |
| Pause and resume | Not supported | Supported (`step-XX__ductile.checkpoint`) | Atomic JSONL checkpoint and resume (`step-XX__salbo.jsonl`) |
| Knob attribution | None | None | Reports top influential kernel knobs via `feature_importances()` |

### Modules

```
cpp/
├── salbotile_runner.cpp   # Persistent server linked against libtensilelite-client-common.a
└── build.sh               # Builds salbotile_runner against any TensileLite build directory
src/salbotile/
├── autospace.py           # GPU/capability inference and automatic ForkParameters generator
├── config.py              # Typed SalboBackendConfig dataclass and YAML validation
├── space.py               # ForkParameters + ParamGroups -> salbo.SearchSpace and Solution builders
├── evaluation.py          # Strict CSV score parsing, batch alignment, outcome conversion, winner selection
├── export.py              # ROCm root auto-detection (system + pip rocm-sdk) and TensileCreateLibrary export
├── selective.py           # Context-aware (M, N, K, aspect) selective engine and zero-compile cross-sweep
├── cache.py               # Incremental in-process .o object cache + ld.lld relinker + HelperKernelCache reuse
├── runner.py              # PersistentServerProcess and SelectiveTensileRunner
├── backend.py             # SalboBackend(OptimizationBackend), verification pass, BackendFactory registration
└── cli.py                 # Default capability-driven CLI and custom TensileLite YAML extension
```

## Building the Project

### Prerequisites

- AMD ROCm (system install or `pip` `rocm-sdk`)
- Python 3.10 or higher, `numpy`, `pyyaml`, `salbo`, and `msgpack` (for `--export-libpath`)
- A `rocm-libraries` checkout with TensileLite's `rocisa` and client libraries built once:
  ```bash
  cd /path/to/rocm-libraries/projects/hipblaslt/tensilelite
  invoke build-client
  ```

### Build Steps

1. Clone the repository and install Python dependencies:
   ```bash
   git clone https://github.com/adelj88/salbotile.git
   cd salbotile
   pip install git+https://github.com/adelj88/salbo.git
   pip install -e ".[export]"
   ```
2. Build the persistent C++ runner against TensileLite's build directory (~15 s):
   ```bash
   ./cpp/build.sh /path/to/tensilelite/build_tmp
   ```
   SalboTile automatically locates `./cpp/salbotile_runner` (or set `SALBOTILE_RUNNER=/path/to/salbotile_runner`).

### Usage

```bash
# Automatic capability-driven tuning (default)
salbotile \
  --tensile-path /path/to/tensilelite \
  --dtype fp16 --trans TN \
  --shapes 512,512,512 1024,4096,1024 4096,4096,4096 \
  --budget 512 --out ./out_salbotile

# Tune from a shapes file (one M,N,K or M,N,B,K per line) with fused bias + GELU
salbotile \
  --tensile-path /path/to/tensilelite \
  --dtype fp16 --trans TN --bias --activation gelu \
  --shapes-file shapes.txt --budget 1024 --out ./out_fused

# Inspect generated auto_tune.yaml before running
salbotile --dtype fp16 --trans TN --shapes 1024,1024,1024 --out ./out_dry --dry-run

# Select a specific GPU on a multi-GPU host (or shard across GPUs with ROCR_VISIBLE_DEVICES)
salbotile --device 1 --dtype bf16 --trans NT --shapes-file shapes.txt --out ./out_gpu1
ROCR_VISIBLE_DEVICES=0 salbotile --dtype fp16 --trans TN --shapes-file shapes.txt --out ./out_tn &
ROCR_VISIBLE_DEVICES=1 salbotile --dtype fp16 --trans NT --shapes-file shapes.txt --out ./out_nt &
wait

# Export a standalone library for installed ROCm (no ROCm rebuild required)
salbotile \
  --tensile-path /path/to/tensilelite \
  --dtype fp16 --trans TN --shapes-file shapes.txt \
  --budget 512 --out ./out_salbotile --export-libpath ./tuned_lib
export HIPBLASLT_TENSILE_LIBPATH=$PWD/tuned_lib/<gfx_arch>

# Or merge 3_LibraryLogic into rocm-libraries and rebuild hipBLASLt
python3 /path/to/tensilelite/Tensile/Utilities/merge.py \
  /path/to/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/<schedule>/<gfx>/Equality/ \
  ./out_salbotile/3_LibraryLogic/ \
  /path/to/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/<schedule>/<gfx>/Equality/
```

Supported `--dtype` presets: `fp16`, `bf16`, `fp32`, `fp64`, `f32_f16`, `f32_bf16`, `i8`, `fp8`, `bf8`. Supported `--trans` layouts: `NN`, `NT`, `TN`, `TT`. Final winners are verified with `--validate 128` by default, and `--tensile-path` (or `TENSILELITE_DIR`) automatically locates `rocisa` and `tensilelite-client` without manual `PYTHONPATH`.

### Custom TensileLite YAMLs

For existing TensileLite YAMLs (MXFP4/FP8, `ScaleAB`, `UseE`, 2:4 sparsity, grouped GEMM, custom `ParamGroups`, or Ductile A/B runs), add a top-level `Backend` block alongside `GlobalParameters` and `BenchmarkProblems`:

```yaml
Backend:
  Name: salbotile
  Config:
    budget: 256
    batch_size: 32
    selective_shapes: true
    cross_sweep_top_k: 16
    soo: false
    seed: 42
    patience: 3
    tol: 0.005
    n_elements_to_validate: 128
```

Run directly (or via `salbotile yaml`):

```bash
salbotile --tensile-path /path/to/tensilelite examples/sample_gemm_salbotile.yaml ./out_salbotile
```

| `Backend.Config` Key | Default | Description |
|---|---:|---|
| `budget` | `256` | Total evaluations (pair evals in selective mode; full-batch kernels in full mode) |
| `batch_size` | `32` | Candidates proposed per round/batch |
| `n_init` | `min(batch_size, 32)` | Initial random feasible evaluations before fitting surrogates |
| `selective_shapes` | `false` | Context-aware `ask_multi_context` + cost cooling + `IncrementalObjectCache` (auto-enabled by CLI for `>= 6` shapes) |
| `compile_cost` | `3.0` | Relative compile penalty vs GPU timing in selective mode (annealed with cost cooling) |
| `max_per_context` | auto | Max pairs per shape per round in selective mode |
| `cross_sweep_top_k` | `16` | Top compiled feasible kernels per shape (plus all shape leaders) cross-timed with zero new builds after selective search (`0` disables) |
| `soo` | `false` | `false` = per-size portfolio (`mode="max"`); `true` = single generalist (`mode="mean"`) |
| `acquisition_mode` | auto | Explicit override: `"max"`, `"mean"`, or `"min"` |
| `weights` | `null` | Optional per-size weights when `soo: true` |
| `seed` | `0` | Deterministic RNG seed |
| `patience` | `0` | Early-stop after N rounds without `> tol` relative improvement (`0` disables) |
| `tol` | `0.0` | Relative improvement threshold for `patience` |
| `n_estimators` | `80` | Trees in performance and feasibility Random Forests |
| `min_samples_leaf` | `2` | Minimum samples per RF leaf |
| `xi` | `0.01` | Expected Improvement exploration margin |
| `batch_strategy` | `"auto"` | `"auto"` or `"thompson"` |
| `n_elements_to_validate` | `0` | `NumElementsToValidate` during final winner verification (`salbotile` CLI defaults to `128`) |
| `resume` | `false` | Opt-in resume from `step-XX__salbo.jsonl` if present |

### Unit Tests

All 19 module and workflow tests run on CPU without requiring a GPU or TensileLite build:

```bash
PYTHONPATH=/path/to/salbo/src:src pytest -v tests/
```

## Performance Results

36-shape FP16 TN and 12-shape FP32 NN suites on Radeon RX 7900 GRE (`gfx1100`, `validate=128`, 8 compile threads), comparing `salbotile` (`budget=1728` / `960`, `batch_size=32`, default seed) against `ductile` (`64x4`):

| Suite | Backend / Mode | Space | Builds | GPU Evals | Mean GFLOPS | Peak GFLOPS | Wall Time |
|---|---|---:|---:|---:|---:|---:|---:|
| 36-shape `fp16 TN` | `salbotile` (zero-YAML auto) | 10.8B | 691 | 3,011 | 52,875 (+12.9%) | 76,131 (+6.1%) | 195 s |
| 36-shape `fp16 TN` | `ductile` (64x4, 18-knob YAML) | 217k | 236 | 9,288 | 46,824 | 71,751 | 110 s |
| 12-shape `fp32 NN` | `salbotile` (zero-YAML auto) | 2.6B | 317 | 1,086 | 16,936 (-0.3%) | 20,643 (-1.6%) | 86 s |
| 12-shape `fp32 NN` | `ductile` (64x4, same auto space) | 2.6B | 216 | 2,592 | 16,995 | 20,973 | 113 s |

- Zero-hardcoding discovery: first-time `ValidParameters` assembly + GPU smoke-validation runs once per `(arch, ProblemType)` and caches on disk (~0.01 s on subsequent runs), automatically pruning broken and inert flags while discovering high-impact knobs (`1LDSBuffer`, `LocalWritePerMfma`, `DepthU`, `WaveSeparateGlobalReadA`, `LdsPadB`, `StreamK`, `GlobalSplitU`, `UseDualFMAC`) and non-power-of-2 tiles.
- Validation and efficiency: `salbotile` validates every kernel online via `ReferenceValidator` with per-solution output-buffer resets (`ERR2=0` across all verified winners), using ~3x fewer GPU evaluations than `ductile` on 36-shape `fp16 TN` and matching `ductile` in 1.3x less wall time on 12-shape `fp32 NN`.
- Coverage and export: verified with `validate=128` across `fp16`, `bf16`, `fp32`, `fp64`, and `i8` (`NN`, `NT`, `TN`, `TT`), and `--export-libpath` verified live against stock `libhipblaslt.so` (`MAX_ERR=0.000000`).

## Tested Hardware

Tested on Radeon RX 7900 GRE and Radeon Pro W7800 (`gfx1100`, RDNA 3) and Radeon 860M (`gfx1152`, RDNA 3.5).

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
