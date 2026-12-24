# SPDX-License-Identifier: Apache-2.0
"""Tests for deterministic canonical JSON + Ed25519 receipt-to-artifact binding."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import receipt_bind as rb  # noqa: E402
import verify_sram_panic_freedom as panic_audit  # noqa: E402


def _sample_regions() -> list[dict[str, int]]:
    return [
        {"offset": 0, "size": 16_384},
        {"offset": 16_384, "size": 16_384},
        {"offset": 32_768, "size": 32_768},
    ]


def test_canonical_json_is_key_order_independent() -> None:
    a = {"b": 1, "a": {"z": True, "m": [3, 2, 1]}}
    b = {"a": {"m": [3, 2, 1], "z": True}, "b": 1}
    assert rb.canonical_json_bytes(a) == rb.canonical_json_bytes(b)
    assert rb.canonical_json_bytes(a) == b'{"a":{"m":[3,2,1],"z":true},"b":1}'


@pytest.mark.parametrize(
    ("triple", "expected_family"),
    [
        ("x86_64-pc-windows-gnullvm", "x86_64"),
        ("x86_64-unknown-linux-gnu", "x86_64"),
        ("aarch64-unknown-linux-gnu", "aarch64"),
        ("aie2p-amd-xdna2", "aie"),
        ("xdna2-amd-aie2p", "aie"),
    ],
)
def test_target_triple_classification(triple: str, expected_family: str) -> None:
    assert rb.classify_target_triple(triple) == expected_family


def test_target_triple_rejects_unknown() -> None:
    with pytest.raises(rb.ReceiptError):
        rb.classify_target_triple("mips64-unknown-none")
    with pytest.raises(rb.ReceiptError):
        rb.classify_target_triple("")


def test_sign_and_verify_real_sram_kernel_object_and_tamper_detection(tmp_path: Path) -> None:
    # Build & audit the real isolated SRAM kernel object for Kraken panic-freedom
    obj_path = panic_audit.emit_sram_object(REPO_ROOT, target=None)
    audit_report = panic_audit.audit_object(obj_path)
    assert audit_report["status"] == "PASS"
    assert audit_report["panic_unwind_call_violations"] == 0

    rustc_info = rb.probe_rustc_info()
    git_info = rb.probe_git_info(REPO_ROOT)
    priv_raw, pub_raw = rb.generate_ed25519_keypair()

    payload = rb.build_receipt_payload(
        artifact_path=obj_path,
        artifact_display_path=str(obj_path.relative_to(REPO_ROOT)),
        artifact_kind="rust-object",
        target_triple=rustc_info["host_triple"],
        opt_level="2",
        rustc_info=rustc_info,
        git_info=git_info,
        align_bytes=64,
        sram_limit_bytes=65_536,
        regions=_sample_regions(),
        kraken_panic_free_verified=True,
        miri_c_abi_verified=True,
        xdna2_hw_conformance="skipped_no_hardware",
    )
    envelope = rb.sign_receipt_payload(payload, priv_raw)

    # 1. Valid verification succeeds and binds every expected field
    verified = rb.verify_receipt_envelope(
        envelope,
        artifact_path=obj_path,
        expected_public_key_hex=pub_raw.hex(),
        expected_target_triple=rustc_info["host_triple"],
        expected_git_commit=git_info["git_commit_sha"],
        expected_rustc_version=rustc_info["rustc_version"],
    )
    assert verified["artifact"]["sha256"] == audit_report["artifact_sha256"]
    assert verified["sram_budget"]["total_allocated_bytes"] == 65_536
    assert verified["assurance_status"]["xdna2_hw_conformance"] == "skipped_no_hardware"

    # 2. Tamper artifact bytes on disk -> SHA-256 mismatch
    tampered_art = tmp_path / "tampered.o"
    raw_bytes = bytearray(obj_path.read_bytes())
    raw_bytes[0] ^= 0xFF
    tampered_art.write_bytes(bytes(raw_bytes))
    with pytest.raises(rb.ReceiptError, match="SHA-256 mismatch"):
        rb.verify_receipt_envelope(envelope, artifact_path=tampered_art)

    # 3. Tamper rustc_version -> rejected
    bad_rustc = copy.deepcopy(envelope)
    bad_rustc["payload"]["toolchain"]["rustc_version"] = "rustc 1.0.0-fake"
    with pytest.raises(rb.ReceiptError):
        rb.verify_receipt_envelope(bad_rustc, artifact_path=obj_path)

    # 4. Tamper target_triple (x86_64 -> aarch64) -> rejected
    bad_target = copy.deepcopy(envelope)
    bad_target["payload"]["toolchain"]["target_triple"] = "aarch64-unknown-linux-gnu"
    with pytest.raises(rb.ReceiptError):
        rb.verify_receipt_envelope(bad_target, artifact_path=obj_path)

    # 5. Tamper git_commit_sha -> rejected
    bad_git = copy.deepcopy(envelope)
    bad_git["payload"]["source"]["git_commit_sha"] = "0" * 40
    with pytest.raises(rb.ReceiptError):
        rb.verify_receipt_envelope(bad_git, artifact_path=obj_path)

    # 6. Tamper SRAM budget -> rejected
    bad_sram = copy.deepcopy(envelope)
    bad_sram["payload"]["sram_budget"]["sram_limit_bytes"] = 524_288
    with pytest.raises(rb.ReceiptError):
        rb.verify_receipt_envelope(bad_sram, artifact_path=obj_path)

    # 7. Wrong public key -> rejected
    _, other_pub = rb.generate_ed25519_keypair()
    with pytest.raises(rb.ReceiptError, match="public key mismatch"):
        rb.verify_receipt_envelope(
            envelope,
            artifact_path=obj_path,
            expected_public_key_hex=other_pub.hex(),
        )

    # 8. Corrupted Ed25519 signature -> rejected
    bad_sig = copy.deepcopy(envelope)
    sig_hex = bad_sig["signature"]["signature_hex"]
    flipped = ("0" if sig_hex[0] != "0" else "1") + sig_hex[1:]
    bad_sig["signature"]["signature_hex"] = flipped
    with pytest.raises(rb.ReceiptError, match="Ed25519 signature verification failed"):
        rb.verify_receipt_envelope(bad_sig, artifact_path=obj_path)


def test_invalid_sram_budget_rejected_before_signing(tmp_path: Path) -> None:
    dummy = tmp_path / "dummy.bin"
    dummy.write_bytes(b"xdna2-test-artifact")
    rustc_info = rb.probe_rustc_info()
    git_info = rb.probe_git_info(REPO_ROOT)

    # Overlapping regions rejected
    with pytest.raises(rb.ReceiptError, match="overlapping"):
        rb.build_receipt_payload(
            artifact_path=dummy,
            artifact_display_path="dummy.bin",
            artifact_kind="aie-xclbin",
            target_triple="aie2p-amd-xdna2",
            opt_level="2",
            rustc_info=rustc_info,
            git_info=git_info,
            align_bytes=64,
            sram_limit_bytes=65_536,
            regions=[{"offset": 0, "size": 1024}, {"offset": 512, "size": 512}],
        )

    # Unaligned offset rejected
    with pytest.raises(rb.ReceiptError, match="not aligned"):
        rb.build_receipt_payload(
            artifact_path=dummy,
            artifact_display_path="dummy.bin",
            artifact_kind="aie-xclbin",
            target_triple="aie2p-amd-xdna2",
            opt_level="2",
            rustc_info=rustc_info,
            git_info=git_info,
            align_bytes=64,
            sram_limit_bytes=65_536,
            regions=[{"offset": 32, "size": 64}],
        )


def test_cli_roundtrip_keygen_sign_verify(tmp_path: Path) -> None:
    artifact = tmp_path / "kernel.xclbin"
    artifact.write_bytes(b"synthetic-aie2p-binary-for-cli-test")
    priv_path = tmp_path / "ed25519.key"
    pub_path = tmp_path / "ed25519.pub"
    receipt_path = tmp_path / "receipt.json"

    assert rb.main(["keygen", "--private-key", str(priv_path), "--public-key", str(pub_path)]) == 0
    assert (
        rb.main(
            [
                "sign",
                "--artifact",
                str(artifact),
                "--kind",
                "aie-xclbin",
                "--target-triple",
                "aie2p-amd-xdna2",
                "--sram-align",
                "64",
                "--sram-limit",
                "524288",
                "--regions",
                json.dumps([{"offset": 0, "size": 32_768}, {"offset": 32_768, "size": 32_768}]),
                "--private-key",
                str(priv_path),
                "--output",
                str(receipt_path),
                "--repo-dir",
                str(REPO_ROOT),
                "--stablehlo-sha256",
                "a" * 64,
                "--mlir-aie-sha256",
                "b" * 64,
                "--conformance-digest-sha256",
                "c" * 64,
                "--aie-toolchain-version",
                "mlir-aie-0.1.0-pending",
            ]
        )
        == 0
    )
    assert (
        rb.main(
            [
                "verify",
                "--receipt",
                str(receipt_path),
                "--artifact",
                str(artifact),
                "--expected-public-key-file",
                str(pub_path),
                "--expected-target-triple",
                "aie2p-amd-xdna2",
            ]
        )
        == 0
    )
    parsed = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert parsed["payload"]["compilation_chain"]["stablehlo_sha256"] == "a" * 64
    assert parsed["payload"]["compilation_chain"]["mlir_aie_sha256"] == "b" * 64
