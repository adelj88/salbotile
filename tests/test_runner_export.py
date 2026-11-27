"""Module contract and failure-mode tests for `salbotile.runner` and `salbotile.export`."""

from __future__ import annotations

import os
from pathlib import Path
import stat
import sys
from types import SimpleNamespace

import pytest
import yaml

from salbotile.export import (
    _stage_normalized_logic_dir,
    _symlink_stock_fallbacks,
    detect_rocm_root,
    detect_stock_tensile_lib_dir,
    resolve_library_format,
)
from salbotile.runner import PersistentServerProcess, READY_BANNER


def _make_stub_runner(path: Path, body: str) -> Path:
    path.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def test_persistent_server_protocol_and_failure_recovery(tmp_path: Path) -> None:
    ini = tmp_path / "BaseClientParameters.ini"
    ini.write_text("# dummy ini\n", encoding="utf-8")

    # Stub server that speaks the real READY / LOAD / EVAL / QUIT protocol, simulates
    # validation_failed, and simulates a crash on "CRASH" so restart recovery is verified.
    stub = _make_stub_runner(
        tmp_path / "stub_runner.py",
        f"""
import sys
print("{READY_BANNER}", flush=True)
for raw in sys.stdin:
    line = raw.strip()
    if line == "QUIT":
        break
    if line.startswith("LOAD "):
        print("OK loaded", flush=True)
    elif line.startswith("EVAL "):
        parts = line.split()
        sol = parts[1]
        if sol == "bad_val":
            print("ERR validation_failed", flush=True)
        elif sol == "crash_once":
            sys.exit(1)
        else:
            print("OK 42000.5 0.123", flush=True)
""",
    )

    srv = PersistentServerProcess(str(stub), ini)
    try:
        srv.start()
        assert srv._send("LOAD dummy.yaml dummy.co") == "OK loaded"
        assert srv._send("EVAL good_sol 0") == "OK 42000.5 0.123"
        assert srv._send("EVAL bad_val 0") == "ERR validation_failed"
        # Crash triggers automatic restart and returns clean error rather than hanging/raising.
        crash_resp = srv._send("EVAL crash_once 0")
        assert crash_resp.startswith("ERR ")
        # Server recovers on subsequent calls.
        assert srv._send("EVAL good_sol 0") == "OK 42000.5 0.123"
    finally:
        srv.close()

    # Runner that exits before READY_BANNER must fail fast with diagnostic stderr included.
    broken = _make_stub_runner(
        tmp_path / "broken_runner.py",
        "import sys\nprint('HIP init failed', file=sys.stderr)\nsys.exit(1)\n",
    )
    bad_srv = PersistentServerProcess(str(broken), ini)
    with pytest.raises(RuntimeError, match="HIP init failed"):
        bad_srv.start()


def test_detect_rocm_root_and_stock_lib_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_rocm = tmp_path / "custom_rocm"
    fake_rocm.mkdir()
    monkeypatch.setenv("ROCM_PATH", str(fake_rocm))
    assert detect_rocm_root() == fake_rocm.resolve()

    # Pip wheel fallback when ROCM_PATH and rocm-sdk CLI are absent.
    pkg_root = tmp_path / "_rocm_sdk_core"
    (pkg_root / "lib").mkdir(parents=True)
    monkeypatch.delenv("ROCM_PATH", raising=False)
    monkeypatch.setattr("salbotile.export.shutil.which", lambda _name: None)
    monkeypatch.setattr(
        "salbotile.export.importlib.util.find_spec",
        lambda name: SimpleNamespace(origin=str(pkg_root / "__init__.py"))
        if name == "_rocm_sdk_core"
        else None,
    )
    assert detect_rocm_root() == pkg_root.resolve()

    per_arch = fake_rocm / "lib" / "hipblaslt" / "library" / "gfx1100"
    per_arch.mkdir(parents=True)
    assert detect_stock_tensile_lib_dir("gfx1100", library="hipblaslt", rocm_root=fake_rocm) == per_arch

    flat_sparse = fake_rocm / "lib" / "hipsparselt" / "library"
    flat_sparse.mkdir(parents=True)
    assert detect_stock_tensile_lib_dir("gfx942", library="hipsparselt", rocm_root=fake_rocm) == flat_sparse


def test_export_logic_normalization_msgpack_guard_and_safe_fallbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src_dir = tmp_path / "3_LibraryLogic"
    src_dir.mkdir()
    orig_doc = {
        "ScheduleName": "navi31",
        "Solutions": [
            {"DepthU": 16, "LocalReadVectorWidthA": 8, "LocalReadVectorWidthB": 8},
            {"DepthU": 32, "LocalReadVectorWidth": 4, "LocalReadVectorWidthA": 4, "LocalReadVectorWidthB": 4},
        ],
    }
    src_file = src_dir / "gfx1100_HHS.yaml"
    src_file.write_text(yaml.safe_dump(orig_doc, sort_keys=False), encoding="utf-8")

    staged_dir = tmp_path / "staged"
    assert _stage_normalized_logic_dir(src_dir, staged_dir) == 1
    staged_doc = yaml.safe_load((staged_dir / "gfx1100_HHS.yaml").read_text(encoding="utf-8"))
    assert staged_doc["Solutions"][0]["LocalReadVectorWidthA"] == -1
    assert staged_doc["Solutions"][0]["LocalReadVectorWidthB"] == -1
    assert staged_doc["Solutions"][1]["LocalReadVectorWidthA"] == 4
    assert yaml.safe_load(src_file.read_text(encoding="utf-8"))["Solutions"][0]["LocalReadVectorWidthA"] == 8

    monkeypatch.setattr("salbotile.export.importlib.util.find_spec", lambda _name: None)
    with pytest.raises(RuntimeError, match="pip install msgpack"):
        resolve_library_format("msgpack")
    assert resolve_library_format("yaml") == "yaml"

    stock = tmp_path / "stock"
    target = tmp_path / "target"
    stock.mkdir()
    target.mkdir()
    (stock / "Kernels.so-000-gfx1100.hsaco").write_bytes(b"ext")
    (stock / "TensileLibrary_lazy_gfx1100.dat.zlib").write_bytes(b"old_lazy")
    (stock / "TensileLibrary_HHS_TN_gfx1100.co").write_bytes(b"old_co")
    (stock / "TensileLibrary_BB_NN_gfx1100.co").write_bytes(b"other_co")
    (target / "TensileLibrary_lazy_gfx1100.dat").write_bytes(b"new_lazy")
    (target / "TensileLibrary_HHS_TN_gfx1100.co").write_bytes(b"new_co")

    _symlink_stock_fallbacks(target_dir=target, stock_lib_dir=stock, arch="gfx1100")
    assert (target / "Kernels.so-000-gfx1100.hsaco").is_symlink()
    assert (target / "TensileLibrary_BB_NN_gfx1100.co").is_symlink()
    assert not (target / "TensileLibrary_lazy_gfx1100.dat.zlib").exists()
    assert (target / "TensileLibrary_HHS_TN_gfx1100.co").read_bytes() == b"new_co"
