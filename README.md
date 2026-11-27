# SalboTile

SalboTile is a capability-driven [TensileLite](https://github.com/ROCm/rocm-libraries) kernel tuner and `OptimizationBackend` built on [SALBO](https://github.com/adelj88/salbo) (Batch SMAC, Laplace-EIC, and SAEA). It targets TensileLite (`hipBLASLt`, `hipSPARSELt`, and modern `rocBLAS` paths routed through `hipBLASLt`), not legacy classic Tensile.

## Purpose

This repository aims to:

- Remove manual YAML hand-pruning from TensileLite tuning by querying TensileLite's `isaInfoMap` and searching wide hardware-valid spaces automatically (~5M configurations).
- Model both throughput and failures (register spills, validator rejections, launch errors, and numerical mismatches) online via Random Forest surrogates and `LaplaceFeasibility` without hardcoding architecture rules.
- Cut multi-shape tuning wall time via selective `(kernel, shape)` scheduling, an incremental `.o` object cache, a persistent C++ runner linked to `libtensilelite-client-common.a`, and a zero-compile cross-sweep of compiled kernels.
- Support atomic checkpoint/resume (`step-XX__salbo.jsonl`) and standalone deployment (`HIPBLASLT_TENSILE_LIBPATH`) without rebuilding ROCm, while remaining compatible with custom TensileLite YAMLs.

## Overview

In conventional TensileLite tuning, Cartesian parameter grids grow combinatorially as `ForkParameters` are added, forcing users to prune YAML configs down to a narrow subset before running exhaustive sweeps or genetic algorithms (`DuctileBackend`). Leaving a config wide causes blind mutations to waste budget on VGPR spills, LDS overflows, and broken schedules; pruning too tightly excludes faster kernels before tuning starts.

SalboTile addresses this through four components:

- Capability-driven space generation (`autospace.py`): detects the GPU at `--device`, queries TensileLite's `isaInfoMap`, and constructs a broad valid `ForkParameters` space for the requested dtype, layout, and optional bias/activation epilogues.
- Positive and negative surrogate modeling (`selective.py`, `backend.py`): fits a Random Forest on log GFLOPS and a `LaplaceFeasibility` classifier on infeasible outcomes (`EIC = EI * P_smooth(feasible)`). On multi-shape suites, `ask_multi_context` with cost cooling (`EI / cost^alpha`) times informative `(kernel, shape)` pairs and finishes with a zero-compile cross-sweep of top compiled kernels across all shapes.
- Persistent C++ runner (`cpp/salbotile_runner.cpp`, `runner.py`): links directly against TensileLite's `libtensilelite-client-common.a` (`parse_args`, `ClientProblemFactory`, `DataInitialization`, `ReferenceValidator`, rotating buffers, and solution predicates/`MaxWorkspaceSize` guards). GPU buffers stay allocated across rounds, and `ReferenceValidator` spot-checks 32 elements online so silently wrong kernels are rejected and learned during search.
- Incremental build cache and library export (`cache.py`, `export.py`): compiles each unique kernel at most once, relinks rounds with `ld.lld`, verifies final winners with Tensile's validation pass, and optionally runs `TensileCreateLibrary --library-format=msgpack` to build a standalone `HIPBLASLT_TENSILE_LIBPATH` directory.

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
| `batch_strategy` | `"auto"` | `"auto"`, `"constant_liar"`, or `"thompson"` |
| `n_elements_to_validate` | `0` | `NumElementsToValidate` during final winner verification (`salbotile` CLI defaults to `128`) |
| `resume` | `true` | Resume from `step-XX__salbo.jsonl` if present |

### Unit Tests

All 15 module and workflow tests run on CPU without requiring a GPU or TensileLite build:

```bash
PYTHONPATH=/path/to/salbo/src:src pytest -v tests/
```

## Performance Results

36-shape FP16 TN suite on Radeon RX 7900 GRE (`gfx1100`, `validate=128`, 8 compile threads), comparing `salbotile` (`budget=1728`, `batch_size=32`, 3 seeds: `0`, `42`, `99`) against `ductile` (`64x4`):

| Backend / Mode | Space | Builds | GPU Evals | Mean GFLOPS | Peak GFLOPS | 3-Seed Spread | Median Delta | Wall Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `salbotile` (matched YAML) | 217k | 302-337 | ~3,650 | 49,235 (+5.2%) | 75,559 (+5.3%) | 2.49% | +5.9% | 122-140 s |
| `salbotile` (zero-YAML auto) | 10.1M | 343-425 | ~3,800 | 49,043 (+4.7%) | 79,690 (+11.1%) | 3.59% | +3.3% | 145-166 s |
| `ductile` (64x4) | 217k | 236 | 9,288 | 46,824 | 71,751 | single run | baseline | 110 s |

- Matched YAML: beat `ductile` on 3/3 seeds (up to 33 wins / 3 ties / 0 losses, worst `-0.1%`) with ~2.5x fewer GPU evaluations.
- Zero-YAML auto: searched a 46x wider `1..8 x 1..8` space with no manual YAML, stayed within 0.4% of matched YAML, and found a 79,690 GFLOPS peak kernel.
- Wall time and validation: `salbotile` validates online via `ReferenceValidator` and stabilizes short-kernel timings (`MinFlopsPerSync` + clock wake-up, < 1.9% same-seed drift); `ductile` skips search-time validation (dropping 4/13 winners at final verify). Extra wall time is CPU kernel compilation at 8 threads (scales with `--jobs`).
- Coverage and export: verified with `validate=128` across `fp16`, `bf16`, `fp32`, `fp64`, and `i8` (`NN`, `NT`, `TN`, `TT`), and `--export-libpath` verified live against stock `libhipblaslt.so` (`MAX_ERR=0.000000`).

## Tested Hardware

Tested on Radeon RX 7900 GRE and Radeon Pro W7800 (`gfx1100`, RDNA 3) and Radeon 860M (`gfx1152`, RDNA 3.5).

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
