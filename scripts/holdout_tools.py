# SPDX-License-Identifier: Apache-2.0
"""Schema validator and synthetic sample generator for Stage 3 sealed private holdouts.

Strictly for holdout authors/operators outside `tests/`. Real private holdout manifests
must remain outside the repository (or in gitignored `private_holdouts/` / CI secret
mounts) and must NEVER be committed to git.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

HOLDOUT_SCHEMA_VERSION = "xdna2-private-holdout/v1"
ALLOWED_CASE_KINDS = frozenset({"execute_f32", "expect_compile_reject"})
EXECUTE_F32_ALLOWED_KEYS = frozenset(
    {"kind", "mlir", "inputs", "input_shapes", "expected_output", "output_shape", "rtol", "atol"}
)
REJECT_ALLOWED_KEYS = frozenset({"kind", "mlir"})


class HoldoutSchemaError(ValueError):
    """Raised when a Stage 3 private holdout manifest violates CONTRACT.md."""


def _validate_positive_shape(shape: Any, field: str, case_idx: int) -> int:
    if not isinstance(shape, list) or not shape:
        raise HoldoutSchemaError(f"case[{case_idx}].{field} must be a non-empty list of positive ints")
    total = 1
    for dim in shape:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
            raise HoldoutSchemaError(f"case[{case_idx}].{field} contains non-positive/non-int dim: {dim!r}")
        total *= dim
    return total


def _validate_finite_float_list(vals: Any, expected_len: int, field: str, case_idx: int) -> None:
    if not isinstance(vals, list) or len(vals) != expected_len:
        raise HoldoutSchemaError(
            f"case[{case_idx}].{field} must be a list of length {expected_len}"
        )
    for v in vals:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            raise HoldoutSchemaError(f"case[{case_idx}].{field} contains non-finite value: {v!r}")


def validate_holdout_manifest(data: Any) -> dict[str, Any]:
    """Validates a Stage 3 private holdout manifest against `CONTRACT.md`."""
    if not isinstance(data, dict):
        raise HoldoutSchemaError("manifest root must be a JSON object")

    schema_ver = data.get("schema_version")
    if schema_ver is not None and schema_ver != HOLDOUT_SCHEMA_VERSION:
        raise HoldoutSchemaError(
            f"unsupported schema_version={schema_ver!r}, expected {HOLDOUT_SCHEMA_VERSION!r}"
        )

    cases = data.get("cases")
    if not isinstance(cases, list) or not cases:
        raise HoldoutSchemaError("manifest `cases` must be a non-empty list")

    execute_count = 0
    reject_count = 0
    for idx, case in enumerate(cases):
        if not isinstance(case, dict):
            raise HoldoutSchemaError(f"case[{idx}] must be a JSON object")
        kind = case.get("kind")
        if kind not in ALLOWED_CASE_KINDS:
            raise HoldoutSchemaError(f"case[{idx}].kind={kind!r} not in {sorted(ALLOWED_CASE_KINDS)}")
        mlir = case.get("mlir")
        if not isinstance(mlir, str) or not mlir.strip():
            raise HoldoutSchemaError(f"case[{idx}].mlir must be a non-empty string")

        if kind == "expect_compile_reject":
            extra = set(case.keys()) - REJECT_ALLOWED_KEYS
            if extra:
                raise HoldoutSchemaError(f"case[{idx}] has unexpected keys: {sorted(extra)}")
            reject_count += 1
        else:
            extra = set(case.keys()) - EXECUTE_F32_ALLOWED_KEYS
            if extra:
                raise HoldoutSchemaError(f"case[{idx}] has unexpected keys: {sorted(extra)}")
            inputs = case.get("inputs")
            input_shapes = case.get("input_shapes")
            if not isinstance(inputs, list) or not isinstance(input_shapes, list) or not inputs:
                raise HoldoutSchemaError(f"case[{idx}] requires non-empty `inputs` and `input_shapes`")
            if len(inputs) != len(input_shapes):
                raise HoldoutSchemaError(f"case[{idx}] len(inputs) != len(input_shapes)")
            for arg_i, (arr, shp) in enumerate(zip(inputs, input_shapes, strict=True)):
                expected_elems = _validate_positive_shape(shp, f"input_shapes[{arg_i}]", idx)
                _validate_finite_float_list(arr, expected_elems, f"inputs[{arg_i}]", idx)

            out_elems = _validate_positive_shape(case.get("output_shape"), "output_shape", idx)
            _validate_finite_float_list(case.get("expected_output"), out_elems, "expected_output", idx)

            for tol_key in ("rtol", "atol"):
                if tol_key in case:
                    tol = case[tol_key]
                    if isinstance(tol, bool) or not isinstance(tol, (int, float)) or not math.isfinite(float(tol)) or float(tol) < 0.0:
                        raise HoldoutSchemaError(f"case[{idx}].{tol_key} must be finite >= 0.0")
            execute_count += 1

    return {
        "status": "PASS",
        "schema_version": schema_ver or HOLDOUT_SCHEMA_VERSION,
        "case_count": len(cases),
        "execute_f32_cases": execute_count,
        "expect_compile_reject_cases": reject_count,
    }


def generate_sample_holdout(seed: int = 20261228) -> dict[str, Any]:
    """Generates a deterministic synthetic sample holdout manifest (for local/CI harness drills)."""
    rng = np.random.default_rng(seed)

    # Case 1: Asymmetric rank-2 GEMM [6, 12] x [12, 8] -> [6, 8]
    a_gemm = rng.uniform(-1.5, 1.5, size=(6, 12)).astype(np.float32)
    b_gemm = rng.uniform(-1.5, 1.5, size=(12, 8)).astype(np.float32)
    c_gemm = (a_gemm @ b_gemm).astype(np.float32)

    # Case 2: Fused elementwise (x + y) * y on 48 elements
    x_elem = rng.uniform(-2.0, 2.0, size=(48,)).astype(np.float32)
    y_elem = rng.uniform(-2.0, 2.0, size=(48,)).astype(np.float32)
    z_elem = ((x_elem + y_elem) * y_elem).astype(np.float32)

    # Case 3: RMSNorm [3, 16] with weight [16]
    x_rms = rng.uniform(-2.0, 2.0, size=(3, 16)).astype(np.float32)
    w_rms = rng.uniform(0.5, 1.5, size=(16,)).astype(np.float32)
    mean_sq = np.mean(x_rms * x_rms, axis=-1, keepdims=True)
    y_rms = (x_rms / np.sqrt(mean_sq + np.float32(1e-6)) * w_rms).astype(np.float32)

    manifest: dict[str, Any] = {
        "schema_version": HOLDOUT_SCHEMA_VERSION,
        "cases": [
            {
                "kind": "execute_f32",
                "mlir": (
                    "module @sample_holdout_gemm_6x12x8 {\n"
                    "  func.func @main(%a: tensor<6x12xf32>, %b: tensor<12x8xf32>) -> (tensor<6x8xf32>) {\n"
                    "    %0 = stablehlo.dot_general %a, %b : tensor<6x8xf32>\n"
                    "    return %0 : tensor<6x8xf32>\n"
                    "  }\n"
                    "}\n"
                ),
                "inputs": [a_gemm.ravel().tolist(), b_gemm.ravel().tolist()],
                "input_shapes": [[6, 12], [12, 8]],
                "expected_output": c_gemm.ravel().tolist(),
                "output_shape": [6, 8],
                "rtol": 1e-4,
                "atol": 1e-4,
            },
            {
                "kind": "execute_f32",
                "mlir": (
                    "module @sample_holdout_fused_48 {\n"
                    "  func.func @main(%x: tensor<48xf32>, %y: tensor<48xf32>) -> (tensor<48xf32>) {\n"
                    "    %0 = stablehlo.add %x, %y : tensor<48xf32>\n"
                    "    %1 = stablehlo.multiply %0, %y : tensor<48xf32>\n"
                    "    return %1 : tensor<48xf32>\n"
                    "  }\n"
                    "}\n"
                ),
                "inputs": [x_elem.ravel().tolist(), y_elem.ravel().tolist()],
                "input_shapes": [[48], [48]],
                "expected_output": z_elem.ravel().tolist(),
                "output_shape": [48],
                "rtol": 1e-5,
                "atol": 1e-5,
            },
            {
                "kind": "execute_f32",
                "mlir": (
                    "module @sample_holdout_rms_3x16 {\n"
                    "  func.func @main(%x: tensor<3x16xf32>, %w: tensor<16xf32>) -> (tensor<3x16xf32>) {\n"
                    "    %0 = stablehlo.rms_norm %x, %w : tensor<3x16xf32>\n"
                    "    return %0 : tensor<3x16xf32>\n"
                    "  }\n"
                    "}\n"
                ),
                "inputs": [x_rms.ravel().tolist(), w_rms.ravel().tolist()],
                "input_shapes": [[3, 16], [16]],
                "expected_output": y_rms.ravel().tolist(),
                "output_shape": [3, 16],
                "rtol": 1e-4,
                "atol": 1e-4,
            },
            {
                "kind": "expect_compile_reject",
                "mlir": (
                    "module @sample_holdout_reject_ret_mismatch {\n"
                    "  func.func @main(%a: tensor<16xf32>) -> (tensor<32xf32>) {\n"
                    "    return %a : tensor<16xf32>\n"
                    "  }\n"
                    "}\n"
                ),
            },
            {
                "kind": "expect_compile_reject",
                "mlir": (
                    "module @sample_holdout_reject_dup_ssa {\n"
                    "  func.func @main(%a: tensor<8xf32>, %b: tensor<8xf32>) -> (tensor<8xf32>) {\n"
                    "    %0 = stablehlo.add %a, %b : tensor<8xf32>\n"
                    "    %0 = stablehlo.multiply %a, %b : tensor<8xf32>\n"
                    "    return %0 : tensor<8xf32>\n"
                    "  }\n"
                    "}\n"
                ),
            },
        ],
    }
    validate_holdout_manifest(manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 3 sealed holdout schema validator & sample generator")
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Validate a Stage 3 private holdout manifest JSON")
    p_val.add_argument("--manifest", required=True, help="Path to holdout JSON file")

    p_gen = sub.add_parser("generate-sample", help="Generate a synthetic sample holdout manifest")
    p_gen.add_argument(
        "--output",
        default="private_holdouts/sample.sealed-holdout.json",
        help="Output path (must stay outside public tests/; default is gitignored)",
    )
    p_gen.add_argument("--seed", type=int, default=20261228)

    args = parser.parse_args(argv)

    if args.command == "validate":
        path = Path(args.manifest).resolve()
        raw = path.read_bytes()
        data = json.loads(raw.decode("utf-8"))
        summary = validate_holdout_manifest(data)
        summary["manifest_sha256"] = hashlib.sha256(raw).hexdigest()
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    if args.command == "generate-sample":
        out_path = Path(args.output).resolve()
        if "tests" in out_path.parts:
            raise HoldoutSchemaError(
                f"refusing to write sealed holdout fixture inside tests/: {out_path}"
            )
        manifest = generate_sample_holdout(seed=args.seed)
        encoded = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(encoded)
        print(
            json.dumps(
                {
                    "status": "GENERATED",
                    "output_path": str(out_path),
                    "manifest_sha256": hashlib.sha256(encoded).hexdigest(),
                    "case_count": len(manifest["cases"]),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    return 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001
        print(f"HOLDOUT_TOOL_ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
