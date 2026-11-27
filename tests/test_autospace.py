"""Module contract and failure-mode tests for `salbotile.autospace`."""

from __future__ import annotations

from pathlib import Path

import pytest

from salbotile.autospace import (
    DTYPE_PRESETS,
    ShapeSpec,
    build_auto_fork_params,
    generate_tuning_config,
    parse_shape_token,
    parse_shapes_file,
)


def test_parse_shape_token_and_shapes_file_including_errors(tmp_path: Path) -> None:
    assert parse_shape_token("1024") == ShapeSpec(1024, 1024, 1, 1024)
    assert parse_shape_token("64,4096,1024") == ShapeSpec(64, 4096, 1, 1024)
    assert parse_shape_token("256x512x1024") == ShapeSpec(256, 512, 1, 1024)
    assert parse_shape_token("128,256,4,512") == ShapeSpec(128, 256, 4, 512)

    shapes_file = tmp_path / "shapes.txt"
    shapes_file.write_text("# comment\n\n64,1024,1,1024  # decode\n2048x2048x2048\n", encoding="utf-8")
    assert parse_shapes_file(shapes_file) == [
        ShapeSpec(64, 1024, 1, 1024),
        ShapeSpec(2048, 2048, 1, 2048),
    ]

    for bad in ("", "128,256", "0,256,256", "-64,64,64", "abc,128,128"):
        with pytest.raises(ValueError):
            parse_shape_token(bad)

    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("# only comments\n\n", encoding="utf-8")
    with pytest.raises(ValueError):
        parse_shapes_file(empty_file)


def test_build_auto_fork_params_adapts_across_rdna_cdna_and_all_dtypes() -> None:
    # RDNA3 (gfx1100): WMMA for 16-bit/8-bit int; automatic SIMT fallback for fp32/fp64/fp8.
    rdna3_caps = {"HasWMMA": True, "HasWMMA_V1": True, "HasMFMA": False, "HasDirectToLds": False}
    fp16_map = {k: v for d in build_auto_fork_params("gfx1100", "fp16", rdna3_caps) for k, v in d.items()}
    assert "MatrixInstruction" in fp16_map and len(fp16_map["MatrixInstruction"]) >= 80
    # Full integer tile grid must include odd tiles (3, 5, 7) as well as even tiles, not a hand-picked subset.
    tt_vals = {mi[5] for mi in fp16_map["MatrixInstruction"]} | {mi[6] for mi in fp16_map["MatrixInstruction"]}
    assert {1, 2, 3, 4, 5, 6, 7, 8}.issubset(tt_vals)
    assert fp16_map["DepthU"] == [16, 32, 64]
    assert "DirectToLds" not in fp16_map and "WorkGroupMappingXCC" not in fp16_map

    for simt_dt in ("fp32", "fp64", "fp8"):
        simt_map = {k: v for d in build_auto_fork_params("gfx1100", simt_dt, rdna3_caps) for k, v in d.items()}
        assert "MatrixInstruction" not in simt_map
        assert simt_map["ScheduleIterAlg"] == [1]
        assert "ThreadTile" in simt_map and "WorkGroup" in simt_map
        assert all(v > 0 for v in simt_map["GlobalReadVectorWidthA"])

    # RDNA4 (gfx1200): WMMA_V2 supports fp8 matrix instructions.
    rdna4_caps = {"HasWMMA": True, "HasWMMA_V2": True, "HasMFMA": False, "HasDirectToLds": False}
    fp8_rdna4 = {k: v for d in build_auto_fork_params("gfx1200", "fp8", rdna4_caps) for k, v in d.items()}
    assert "MatrixInstruction" in fp8_rdna4

    # CDNA3 (gfx942): MFMA supports fp16, bf16, fp32, fp64, i8, fp8 — never hardcoded to SIMT.
    cdna3_caps = {
        "HasWMMA": False,
        "HasMFMA": True,
        "HasMFMA_f64": True,
        "HasMFMA_f8": True,
        "HasMFMA_b8": True,
        "HasDirectToLds": True,
    }
    for dt in ("fp16", "bf16", "fp32", "fp64", "i8", "fp8"):
        m = {k: v for d in build_auto_fork_params("gfx942", dt, cdna3_caps) for k, v in d.items()}
        assert "MatrixInstruction" in m, f"CDNA3 {dt} should use MFMA"
        assert m["DirectToLds"] == [0, 1]
        assert m["WorkGroupMappingXCC"] == [1, 8]

    # Explicit live-probed base_matrix_instructions overrides capability fallback cleanly.
    custom = {
        k: v
        for d in build_auto_fork_params(
            "gfx950",
            "fp8",
            cdna3_caps,
            base_matrix_instructions=[[16, 16, 128, 1]],
        )
        for k, v in d.items()
    }
    assert {tuple(mi[:4]) for mi in custom["MatrixInstruction"]} == {(16, 16, 128, 1)}
    assert custom["DepthU"] == [128]

    # Empty probed list forces clean SIMT fallback even on a matrix-capable arch.
    forced_simt = {
        k: v
        for d in build_auto_fork_params("gfx942", "fp32", cdna3_caps, base_matrix_instructions=[])
        for k, v in d.items()
    }
    assert "MatrixInstruction" not in forced_simt and forced_simt["ScheduleIterAlg"] == [1]


def test_generate_tuning_config_covers_all_layouts_epilogues_and_rejects_bad_inputs() -> None:
    shapes = [ShapeSpec(128, 256, 1, 512), ShapeSpec(1024, 1024, 1, 1024)]
    caps = {"HasWMMA": True, "HasWMMA_V1": True, "HasMFMA": False, "HasDirectToLds": False}

    for trans, (ta, tb) in [("NN", (False, False)), ("NT", (False, True)), ("TN", (True, False)), ("TT", (True, True))]:
        cfg = generate_tuning_config(
            arch="gfx1100",
            dtype="bf16",
            trans=trans,
            shapes=shapes,
            budget=96,
            batch_size=16,
            selective_shapes=True,
            device=1,
            use_bias=True,
            activation="gelu",
            caps=caps,
        )
        assert cfg["GlobalParameters"]["Device"] == 1
        assert cfg["GlobalParameters"]["MinFlopsPerSync"] > 0
        assert cfg["GlobalParameters"]["MaxEnqueuesPerSync"] > 0
        fork_map = {k: v for d in cfg["BenchmarkProblems"][0][1]["ForkParameters"] for k, v in d.items()}
        assert "Groups" in fork_map and len(fork_map["Groups"][0]) == 2
        prob = cfg["BenchmarkProblems"][0][0]
        assert prob["DataType"] == DTYPE_PRESETS["bf16"].data_type
        assert (prob["TransposeA"], prob["TransposeB"]) == (ta, tb)
        assert prob["UseBias"] == 1 and prob["Activation"] is True and prob["ActivationType"] == "gelu"

    with pytest.raises(ValueError):
        generate_tuning_config(
            arch="gfx1100", dtype="bogus", trans="TN", shapes=shapes, budget=32, batch_size=8, selective_shapes=False, caps=caps
        )
    with pytest.raises(ValueError):
        generate_tuning_config(
            arch="gfx1100", dtype="fp16", trans="XX", shapes=shapes, budget=32, batch_size=8, selective_shapes=False, caps=caps
        )
    with pytest.raises(ValueError):
        generate_tuning_config(
            arch="gfx1100", dtype="fp16", trans="TN", shapes=[], budget=32, batch_size=8, selective_shapes=False, caps=caps
        )
    with pytest.raises(ValueError):
        generate_tuning_config(
            arch="gfx1100", dtype="fp16", trans="TN", shapes=shapes, budget=32, batch_size=8, selective_shapes=False, device=-1, caps=caps
        )
