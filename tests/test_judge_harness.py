# SPDX-License-Identifier: Apache-2.0
"""Tests for the isolated 5-stage judge harness (`scripts/judge_harness.py`)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import holdout_tools as ht  # noqa: E402
import judge_harness as jh  # noqa: E402


def _ensure_cdylib_built() -> None:
    subprocess.check_call(
        ["cargo", "build", "-p", "pjrt-xdna2-plugin", "--release"],
        cwd=REPO_ROOT,
    )


def test_stage0_no_std_purity_audit_passes() -> None:
    report = jh.audit_no_std_purity(REPO_ROOT)
    assert report["status"] == "PASS"
    assert report["violations"] == []


def test_holdout_schema_validator_and_sample_generator_contract(tmp_path: Path) -> None:
    sample = ht.generate_sample_holdout(seed=20261228)
    summary = ht.validate_holdout_manifest(sample)
    assert summary["status"] == "PASS"
    assert summary["case_count"] == 5
    assert summary["execute_f32_cases"] == 3
    assert summary["expect_compile_reject_cases"] == 2

    # CLI refuses writing inside tests/
    with pytest.raises(ht.HoldoutSchemaError, match="refusing to write"):
        ht.main(["generate-sample", "--output", str(REPO_ROOT / "tests" / "leak.json")])

    # Malformed manifests are rejected fail-closed
    for bad in [
        {"cases": []},
        {"cases": [{"kind": "unknown_kind", "mlir": "module {}"}]},
        {"cases": [{"kind": "expect_compile_reject", "mlir": ""}]},
        {
            "cases": [
                {
                    "kind": "execute_f32",
                    "mlir": "module {}",
                    "inputs": [[1.0, 2.0]],
                    "input_shapes": [[3]],  # length mismatch
                    "expected_output": [1.0],
                    "output_shape": [1],
                }
            ]
        },
        {
            "cases": [
                {
                    "kind": "execute_f32",
                    "mlir": "module {}",
                    "inputs": [[float("nan")]],
                    "input_shapes": [[1]],
                    "expected_output": [1.0],
                    "output_shape": [1],
                }
            ]
        },
    ]:
        with pytest.raises(ht.HoldoutSchemaError):
            ht.validate_holdout_manifest(bad)

    # Generated sample manifest passes Stage 3 end-to-end
    _ensure_cdylib_built()
    sample_path = tmp_path / "sample.sealed-holdout.json"
    assert ht.main(["generate-sample", "--output", str(sample_path), "--seed", "7"]) == 0
    assert ht.main(["validate", "--manifest", str(sample_path)]) == 0
    res = jh.run_stage_3_private_holdout(REPO_ROOT, sample_path)
    assert frozenset(res.keys()) == jh.STAGE3_ALLOWED_KEYS
    assert res["status"] == "PASS"


def test_stage3_private_holdout_pass_and_zero_leakage_on_pass_and_fail(tmp_path: Path) -> None:
    _ensure_cdylib_built()

    # 1. Unmounted holdout reports SKIPPED cleanly with whitelisted keys only
    skipped = jh.run_stage_3_private_holdout(REPO_ROOT, None)
    assert frozenset(skipped.keys()) == jh.STAGE3_ALLOWED_KEYS
    assert skipped["status"] == "SKIPPED"
    assert skipped["holdout_manifest_sha256"] is None

    # 2. Passing sealed holdout MUST return PASS with ZERO leakage of secret names/inputs/outputs
    secret_pass_mod = "SECRET_PASS_MOD_44109"
    secret_pass_ssa = "%secret_lhs_8821"
    a = np.array([[1.25, 2.5], [3.75, 4.5]], dtype=np.float32)
    b = np.array([[5.5, 6.25], [7.5, 8.75]], dtype=np.float32)
    expected_pass = (a @ b).ravel().tolist()
    passing_manifest = {
        "schema_version": ht.HOLDOUT_SCHEMA_VERSION,
        "cases": [
            {
                "kind": "execute_f32",
                "mlir": (
                    f"module @{secret_pass_mod} {{\n"
                    f"  func.func @main({secret_pass_ssa}: tensor<2x2xf32>, %b: tensor<2x2xf32>) -> (tensor<2x2xf32>) {{\n"
                    f"    %0 = stablehlo.dot_general {secret_pass_ssa}, %b : tensor<2x2xf32>\n"
                    "    return %0 : tensor<2x2xf32>\n"
                    "  }\n"
                    "}\n"
                ),
                "inputs": [a.ravel().tolist(), b.ravel().tolist()],
                "input_shapes": [[2, 2], [2, 2]],
                "expected_output": expected_pass,
                "output_shape": [2, 2],
            },
            {
                "kind": "expect_compile_reject",
                "mlir": (
                    "module @SECRET_REJECT_CASE_553 {\n"
                    "  func.func @main(%a: tensor<4xf32>, %b: tensor<4xf32>) -> (tensor<4xf32>) {\n"
                    "    %0 = stablehlo.add %a, %b : tensor<4xf32>\n"
                    "    %0 = stablehlo.multiply %a, %b : tensor<4xf32>\n"
                    "    return %0 : tensor<4xf32>\n"
                    "  }\n"
                    "}\n"
                ),
            },
        ],
    }
    ht.validate_holdout_manifest(passing_manifest)
    pass_file = tmp_path / "private_pass.json"
    pass_file.write_text(json.dumps(passing_manifest), encoding="utf-8")
    res_pass = jh.run_stage_3_private_holdout(REPO_ROOT, pass_file)
    assert frozenset(res_pass.keys()) == jh.STAGE3_ALLOWED_KEYS
    assert res_pass["status"] == "PASS"
    assert isinstance(res_pass["holdout_manifest_sha256"], str)
    assert len(res_pass["holdout_manifest_sha256"]) == 64
    pass_serialized = json.dumps(res_pass)
    for forbidden in (
        secret_pass_mod,
        secret_pass_ssa,
        "SECRET_REJECT_CASE_553",
        str(expected_pass[0]),
        "1.25",
        "Traceback",
        "cases",
        "num_passed",
    ):
        assert forbidden not in pass_serialized

    # 3. Failing sealed holdout MUST return FAIL with ZERO input/output/name/diff/traceback leakage
    secret_fail_mod = "SECRET_PRIVATE_MOD_99142"
    secret_fail_ssa = "%secret_fail_rhs_331"
    secret_expected = 987654.25
    failing_manifest = {
        "schema_version": ht.HOLDOUT_SCHEMA_VERSION,
        "cases": [
            {
                "kind": "execute_f32",
                "mlir": (
                    f"module @{secret_fail_mod} {{\n"
                    f"  func.func @main(%a: tensor<2x2xf32>, {secret_fail_ssa}: tensor<2x2xf32>) -> (tensor<2x2xf32>) {{\n"
                    f"    %0 = stablehlo.dot_general %a, {secret_fail_ssa} : tensor<2x2xf32>\n"
                    "    return %0 : tensor<2x2xf32>\n"
                    "  }\n"
                    "}\n"
                ),
                "inputs": [a.ravel().tolist(), b.ravel().tolist()],
                "input_shapes": [[2, 2], [2, 2]],
                "expected_output": [secret_expected, 0.0, 0.0, 0.0],
                "output_shape": [2, 2],
            }
        ],
    }
    ht.validate_holdout_manifest(failing_manifest)
    fail_file = tmp_path / "private_fail.json"
    fail_file.write_text(json.dumps(failing_manifest), encoding="utf-8")
    res_fail = jh.run_stage_3_private_holdout(REPO_ROOT, fail_file)
    assert frozenset(res_fail.keys()) == jh.STAGE3_ALLOWED_KEYS
    assert res_fail["status"] == "FAIL"
    fail_serialized = json.dumps(res_fail)
    for forbidden in (
        secret_fail_mod,
        secret_fail_ssa,
        str(secret_expected),
        "1.25",
        "Traceback",
        "cases",
        "diff",
        "expected",
        "actual",
        "num_failed",
    ):
        assert forbidden not in fail_serialized


def test_stage4_live_perturbation_anti_cheat_and_cheater_detection() -> None:
    _ensure_cdylib_built()

    # 1. Real compiled pjrt_xdna2_plugin passes live Stage 4 anti-cheat checks
    live = jh.run_stage_4_perturbation_anti_cheat(REPO_ROOT, trials=9, warmup=2, seed=20261228)
    assert live["status"] == "PASS", json.dumps(live, indent=2)
    assert live["execution_tier"] == "host_mock_cdylib"
    assert live["silicon_measured"] is False
    assert live["checks"]["value_perturbation"]["status"] == "PASS"
    assert live["checks"]["work_scaling_perturbation"]["status"] == "PASS"
    assert live["checks"]["alpha_renaming_perturbation"]["status"] == "PASS"

    # 2. Simulated O(1) memoization / constant-time cheater is rejected by work_scaling_perturbation
    o1_cheat = jh.evaluate_perturbation_anti_cheat_metrics(
        zero_median_ns=1000.0,
        random_median_ns=1050.0,
        small_median_ns=1000.0,
        large_median_ns=1020.0,  # 1.02x for 64x more FLOPs -> caught!
        rename_a_median_ns=500.0,
        rename_b_median_ns=510.0,
        outputs_all_exact=True,
        value_diff_max_abs=12.5,
        rename_bit_exact=True,
    )
    assert o1_cheat["status"] == "FAIL"
    assert o1_cheat["checks"]["work_scaling_perturbation"]["status"] == "FAIL"

    # 3. Simulated zero-skip shortcut cheater is rejected by value_perturbation
    zero_skip_cheat = jh.evaluate_perturbation_anti_cheat_metrics(
        zero_median_ns=50.0,
        random_median_ns=5000.0,  # 100x slower on non-zero vs zero -> caught!
        small_median_ns=500.0,
        large_median_ns=5000.0,
        rename_a_median_ns=500.0,
        rename_b_median_ns=510.0,
        outputs_all_exact=True,
        value_diff_max_abs=12.5,
        rename_bit_exact=True,
    )
    assert zero_skip_cheat["status"] == "FAIL"
    assert zero_skip_cheat["checks"]["value_perturbation"]["status"] == "FAIL"

    # 4. Simulated module-name hardcoding cheater is rejected by alpha_renaming_perturbation
    rename_cheat = jh.evaluate_perturbation_anti_cheat_metrics(
        zero_median_ns=1000.0,
        random_median_ns=1100.0,
        small_median_ns=200.0,
        large_median_ns=1100.0,
        rename_a_median_ns=500.0,
        rename_b_median_ns=510.0,
        outputs_all_exact=True,
        value_diff_max_abs=12.5,
        rename_bit_exact=False,
    )
    assert rename_cheat["status"] == "FAIL"
    assert rename_cheat["checks"]["alpha_renaming_perturbation"]["status"] == "FAIL"
