"""CLI entry point for `salbotile`.

Default mode generates a capability-filtered TensileLite search space automatically for the
target GPU, dtype, layout, and GEMM shapes, and tunes it with SALBO + `salbotile_runner`:
  salbotile --dtype fp16 --trans TN --shapes 512,512,512 1024,4096,1024 --out ./out

Existing TensileLite YAMLs remain supported as an extension:
  salbotile yaml [--tensile-path DIR] config.yaml out_dir
  salbotile [--tensile-path DIR] config.yaml out_dir
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

from .autospace import (
    DTYPE_PRESETS,
    TRANSPOSE_PRESETS,
    detect_local_gpu_arch,
    generate_tuning_config,
    parse_shape_token,
    parse_shapes_file,
    write_tuning_yaml,
)
from .backend import register_backend
from .export import LIBRARY_ENV_VARS, detect_rocm_root, export_tensile_library


def _bootstrap_tensile_paths(tensile_path: str | None) -> tuple[Path | None, Path | None]:
    """Add tensilelite and its built rocisa directory to sys.path, returning (tensile_dir, client_bin)."""
    candidates: list[Path] = []
    if tensile_path:
        candidates.append(Path(tensile_path).expanduser().resolve())
    env_tl = os.environ.get("TENSILELITE_DIR")
    if env_tl:
        candidates.append(Path(env_tl).expanduser().resolve())
    candidates.extend(
        [
            Path.cwd() / "tensilelite",
            Path.home() / "rocm-libraries" / "projects" / "hipblaslt" / "tensilelite",
        ]
    )

    found_tl: Path | None = None
    for cand in candidates:
        if (cand / "Tensile" / "__init__.py").is_file():
            found_tl = cand
            break

    client_bin: Path | None = None
    if found_tl is not None:
        if str(found_tl) not in sys.path:
            sys.path.insert(0, str(found_tl))
        rocisa_dir = found_tl / "build_tmp" / "tensilelite" / "rocisa"
        if (rocisa_dir / "rocisa").is_dir() and str(rocisa_dir) not in sys.path:
            sys.path.insert(0, str(rocisa_dir))
        cand_client = found_tl / "build_tmp" / "tensilelite" / "client" / "tensilelite-client"
        if cand_client.is_file():
            client_bin = cand_client

    return found_tl, client_bin


def _is_yaml_mode(raw_argv: list[str]) -> bool:
    """Return True when the user explicitly requests YAML mode or passes a TensileLite YAML path."""
    if not raw_argv:
        return False
    if raw_argv[0] == "yaml":
        return True
    if raw_argv[0] == "tune":
        return False
    skip_next = False
    value_flags = {
        "--dtype",
        "--trans",
        "--shapes-file",
        "--arch",
        "--device",
        "--budget",
        "--batch-size",
        "--mode",
        "--seed",
        "--jobs",
        "--rotating-mb",
        "--validate",
        "--activation",
        "--out",
        "--tensile-path",
        "--prebuilt-client",
        "--backend-name",
        "--export-libpath",
        "--library",
        "--library-format",
    }
    for tok in raw_argv:
        if skip_next:
            skip_next = False
            continue
        if tok in value_flags:
            skip_next = True
            continue
        if not tok.startswith("-") and tok.lower().endswith((".yaml", ".yml")):
            return True
    return False


def _run_auto_tune(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="salbotile",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Surrogate-guided TensileLite kernel tuner powered by SALBO. Auto-detects GPU "
            "capabilities, generates a wide hardware-valid search space, and uses positive/negative "
            "performance modeling (Random Forest + Laplace feasibility) with the persistent "
            "`salbotile_runner` to discover verified kernels without hand-pruning."
        ),
        epilog=(
            "Extension (existing TensileLite YAMLs):\n"
            "  salbotile yaml [--tensile-path DIR] config.yaml out_dir\n"
            "  salbotile [--tensile-path DIR] config.yaml out_dir"
        ),
    )
    parser.add_argument(
        "--dtype",
        default="fp16",
        choices=sorted(DTYPE_PRESETS.keys()),
        help="GEMM data type preset (default: fp16).",
    )
    parser.add_argument(
        "--trans",
        default="TN",
        choices=sorted(TRANSPOSE_PRESETS.keys()),
        help="Transpose layout NN/NT/TN/TT (default: TN).",
    )
    parser.add_argument(
        "--shapes",
        nargs="+",
        default=[],
        help="GEMM shapes as M,N,K, M,N,B,K, or M (e.g. 512,512,512 1024,4096,1024).",
    )
    parser.add_argument(
        "--shapes-file",
        default=None,
        help="Optional text file with one shape per line.",
    )
    parser.add_argument(
        "--arch",
        default=None,
        help="Target GPU gfx arch (default: auto-detect via rocm_agent_enumerator for --device).",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="GPU device index to benchmark on (default: 0; or isolate with ROCR_VISIBLE_DEVICES).",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=None,
        help=(
            "Evaluation budget (default: auto 128 kernels in full mode, "
            "max(512, 48 * num_shapes) pairs in selective mode)."
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Candidates per round/batch (default: auto 16 in full mode, 32 in selective mode).",
    )
    parser.add_argument(
        "--mode",
        default="auto",
        choices=["auto", "selective", "full"],
        help="Search mode: auto uses selective for >=6 shapes, full otherwise (default: auto).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42).")
    parser.add_argument("--jobs", type=int, default=8, help="Parallel compile threads (default: 8).")
    parser.add_argument(
        "--rotating-mb",
        type=int,
        default=0,
        help="Rotating L2-flush buffer size in MB (default: 0 for steady-state timing).",
    )
    parser.add_argument(
        "--validate",
        type=int,
        default=128,
        help="NumElementsToValidate during final winner verification (default: 128).",
    )
    parser.add_argument("--bias", action="store_true", help="Enable bias epilogue (UseBias=1).")
    parser.add_argument(
        "--activation",
        default="none",
        help="Activation epilogue (e.g. none, relu, gelu, silu; default: none).",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output directory for generated config, checkpoints, and 3_LibraryLogic.",
    )
    parser.add_argument(
        "--tensile-path",
        default=None,
        help="Path to tensilelite directory (or set TENSILELITE_DIR).",
    )
    parser.add_argument(
        "--prebuilt-client",
        default=None,
        help="Optional path to tensilelite-client binary (used by Tensile's final verification step).",
    )
    parser.add_argument(
        "--export-libpath",
        default=None,
        help=(
            "Build a standalone device library into this directory from 3_LibraryLogic/ and "
            "symlink stock ROCm fallbacks for HIPBLASLT_TENSILE_LIBPATH (no ROCm rebuild)."
        ),
    )
    parser.add_argument(
        "--library",
        default="hipblaslt",
        choices=sorted(LIBRARY_ENV_VARS.keys()),
        help="Target ROCm TensileLite consumer library for --export-libpath (default: hipblaslt).",
    )
    parser.add_argument(
        "--library-format",
        default="msgpack",
        choices=["msgpack", "yaml"],
        help="Metadata format for --export-libpath (default: msgpack for stock libhipblaslt.so).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Write the generated auto_tune.yaml to --out and exit without running.",
    )

    args = parser.parse_args(argv)

    shapes = [parse_shape_token(tok) for tok in args.shapes]
    if args.shapes_file:
        shapes.extend(parse_shapes_file(Path(args.shapes_file)))
    if not shapes:
        parser.error("Provide at least one shape via --shapes or --shapes-file.")

    arch = args.arch or detect_local_gpu_arch(device=args.device)
    if not arch:
        parser.error("Could not auto-detect GPU arch; pass --arch (e.g. --arch gfx1100).")

    _, auto_client = _bootstrap_tensile_paths(args.tensile_path)

    if args.mode == "auto":
        selective = len(shapes) >= 6
    else:
        selective = args.mode == "selective"

    if args.batch_size is not None:
        batch_size = int(args.batch_size)
    else:
        batch_size = 32 if selective else 16

    if args.budget is not None:
        budget = int(args.budget)
    elif selective:
        raw_budget = max(512, 48 * len(shapes))
        budget = ((raw_budget + batch_size - 1) // batch_size) * batch_size
    else:
        budget = 128

    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    yaml_path = out_dir / "auto_tune.yaml"

    config_dict = generate_tuning_config(
        arch=arch,
        dtype=args.dtype,
        trans=args.trans,
        shapes=shapes,
        budget=budget,
        batch_size=batch_size,
        selective_shapes=selective,
        device=args.device,
        seed=args.seed,
        cpu_threads=args.jobs,
        rotating_mb=args.rotating_mb,
        validate_elements=args.validate,
        use_bias=args.bias,
        activation=args.activation,
    )
    write_tuning_yaml(config_dict, yaml_path)
    n_knobs = len(config_dict["BenchmarkProblems"][0][1]["ForkParameters"])
    print(
        f"# salbotile: arch={arch} device={args.device} dtype={args.dtype} trans={args.trans} "
        f"shapes={len(shapes)} knobs={n_knobs} mode={'selective' if selective else 'full'} -> {yaml_path}",
        flush=True,
    )
    if args.dry_run:
        return

    os.environ["SALBOTILE_DEVICE"] = str(args.device)
    register_backend("salbotile")
    register_backend("salbo")
    from Tensile import Tensile

    tensile_argv = ["Tensile", f"--gpu-targets={arch}", f"--device={args.device}"]
    client_exe = args.prebuilt_client or (str(auto_client) if auto_client else None)
    if client_exe:
        tensile_argv.append(f"--prebuilt-client={client_exe}")
    tensile_argv.extend([str(yaml_path), str(out_dir)])
    sys.argv = tensile_argv
    Tensile.main()

    if args.export_libpath:
        logic_dir = out_dir / "3_LibraryLogic"
        rocm_root = detect_rocm_root()
        res = export_tensile_library(
            logic_dir=logic_dir,
            export_dir=Path(args.export_libpath),
            arch=arch,
            library=args.library,
            jobs=args.jobs,
            library_format=args.library_format,
            rocm_root=rocm_root,
        )
        print(
            f"# salbotile export: wrote {len(res.generated_files)} file(s) "
            f"(format={res.library_format}, linked {len(res.linked_stock_files)} stock fallback(s) "
            f"from {res.stock_lib_dir}) -> {res.libpath_dir}",
            flush=True,
        )
        print(f"# To use with installed ROCm: export {res.env_var}={res.libpath_dir}", flush=True)


def _run_yaml_extension(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="salbotile yaml",
        description="Run an existing TensileLite YAML with SalboTile registered as a backend.",
        add_help=False,
    )
    parser.add_argument(
        "--tensile-path",
        default=None,
        help="Path to the tensilelite directory (containing the `Tensile/` package).",
    )
    parser.add_argument(
        "--backend-name",
        default="salbotile",
        help="Backend name to register with Tensile BackendFactory (default: salbotile).",
    )
    parser.add_argument("-h", "--help", action="store_true", help="Show this help message.")

    args, tensile_args = parser.parse_known_args(argv)
    if args.help and not tensile_args:
        parser.print_help()
        print("\nAll other arguments are forwarded directly to Tensile (e.g. config.yaml out_dir).")
        return

    _bootstrap_tensile_paths(args.tensile_path)
    register_backend(args.backend_name)
    if args.backend_name.strip().lower() != "salbo":
        register_backend("salbo")

    # TensileLite reads GlobalParameters.Device in Tensile.py without storing it back into
    # globalParameters["Device"]; forward it to SALBOTILE_DEVICE so multi-GPU YAML runs
    # target the requested GPU consistently.
    if "SALBOTILE_DEVICE" not in os.environ:
        dev_from_cli: str | None = None
        for idx, tok in enumerate(tensile_args):
            if tok.startswith("--device="):
                dev_from_cli = tok.split("=", 1)[1]
            elif tok == "--device" and idx + 1 < len(tensile_args):
                dev_from_cli = tensile_args[idx + 1]
        if dev_from_cli is not None:
            os.environ["SALBOTILE_DEVICE"] = str(int(dev_from_cli))
        else:
            for tok in tensile_args:
                if tok.endswith((".yaml", ".yml")) and Path(tok).is_file():
                    try:
                        import yaml

                        doc = yaml.safe_load(Path(tok).read_text(encoding="utf-8")) or {}
                        gp = doc.get("GlobalParameters") or {}
                        if "Device" in gp and gp["Device"] is not None:
                            os.environ["SALBOTILE_DEVICE"] = str(int(gp["Device"]))
                    except Exception:
                        pass
                    break

    from Tensile import Tensile

    sys.argv = ["Tensile"] + (["--help"] if args.help else []) + tensile_args
    Tensile.main()


def main(argv: list[str] | None = None) -> None:
    """Default to capability-driven automatic tuning; dispatch to YAML extension when requested."""
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "tune":
        _run_auto_tune(raw_argv[1:])
        return
    if _is_yaml_mode(raw_argv):
        yaml_argv = raw_argv[1:] if raw_argv[0] == "yaml" else raw_argv
        _run_yaml_extension(yaml_argv)
        return
    _run_auto_tune(raw_argv)


if __name__ == "__main__":
    main()
