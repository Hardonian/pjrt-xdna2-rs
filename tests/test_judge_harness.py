# SPDX-License-Identifier: Apache-2.0
"""Tests for the isolated 5-stage judge harness (`scripts/judge_harness.py`)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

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


def test_stage3_private_holdout_pass_and_zero_leakage_on_failure(tmp_path: Path) -> None:
    _ensure_cdylib_built()

    # 1. Unmounted holdout reports SKIPPED cleanly with whitelisted keys only
    skipped = jh.run_stage_3_private_holdout(REPO_ROOT, None)
    assert frozenset(skipped.keys()) == jh.STAGE3_ALLOWED_KEYS
    assert skipped["status"] == "SKIPPED"
    assert skipped["holdout_manifest_sha256"] is None

    # 2. Passing sealed holdout returns PASS with whitelisted keys only
    a = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    b = np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float32)
    passing_manifest = {
        "cases": [
            {
                "kind": "execute_f32",
                "mlir": (
                    "module @private_gemm_ok {\n"
                    "  func.func @main(%a: tensor<2x2xf32>, %b: tensor<2x2xf32>) -> (tensor<2x2xf32>) {\n"
                    "    %0 = stablehlo.dot_general %a, %b : tensor<2x2xf32>\n"
                    "    return %0 : tensor<2x2xf32>\n"
                    "  }\n"
                    "}\n"
                ),
                "inputs": [a.ravel().tolist(), b.ravel().tolist()],
                "input_shapes": [[2, 2], [2, 2]],
                "expected_output": (a @ b).ravel().tolist(),
                "output_shape": [2, 2],
            },
            {
                "kind": "expect_compile_reject",
                "mlir": (
                    "module @private_reject_dup {\n"
                    "  func.func @main(%a: tensor<4xf32>, %b: tensor<4xf32>) -> (tensor<4xf32>) {\n"
                    "    %0 = stablehlo.add %a, %b : tensor<4xf32>\n"
                    "    %0 = stablehlo.multiply %a, %b : tensor<4xf32>\n"
                    "    return %0 : tensor<4xf32>\n"
                    "  }\n"
                    "}\n"
                ),
            },
        ]
    }
    pass_file = tmp_path / "private_pass.json"
    pass_file.write_text(json.dumps(passing_manifest), encoding="utf-8")
    res_pass = jh.run_stage_3_private_holdout(REPO_ROOT, pass_file)
    assert frozenset(res_pass.keys()) == jh.STAGE3_ALLOWED_KEYS
    assert res_pass["status"] == "PASS"
    assert isinstance(res_pass["holdout_manifest_sha256"], str)
    assert len(res_pass["holdout_manifest_sha256"]) == 64

    # 3. Failing sealed holdout MUST return FAIL with ZERO input/output/name/error leakage
    secret_mod = "SECRET_PRIVATE_MOD_99142"
    secret_expected = 987654.25
    failing_manifest = {
        "cases": [
            {
                "kind": "execute_f32",
                "mlir": (
                    f"module @{secret_mod} {{\n"
                    "  func.func @main(%a: tensor<2x2xf32>, %b: tensor<2x2xf32>) -> (tensor<2x2xf32>) {\n"
                    "    %0 = stablehlo.dot_general %a, %b : tensor<2x2xf32>\n"
                    "    return %0 : tensor<2x2xf32>\n"
                    "  }\n"
                    "}\n"
                ),
                "inputs": [a.ravel().tolist(), b.ravel().tolist()],
                "input_shapes": [[2, 2], [2, 2]],
                "expected_output": [secret_expected, 0.0, 0.0, 0.0],
                "output_shape": [2, 2],
            }
        ]
    }
    fail_file = tmp_path / "private_fail.json"
    fail_file.write_text(json.dumps(failing_manifest), encoding="utf-8")
    res_fail = jh.run_stage_3_private_holdout(REPO_ROOT, fail_file)
    assert frozenset(res_fail.keys()) == jh.STAGE3_ALLOWED_KEYS
    assert res_fail["status"] == "FAIL"
    serialized = json.dumps(res_fail)
    assert secret_mod not in serialized
    assert str(secret_expected) not in serialized
    assert "Traceback" not in serialized
    assert "cases" not in serialized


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
