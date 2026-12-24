# SPDX-License-Identifier: Apache-2.0
"""Deterministic canonical-JSON + Ed25519 receipt-to-artifact binding for pjrt-xdna2-rs.

Binds every compiled/partitioned artifact to:
  - exact artifact SHA-256 and byte length
  - exact `rustc --version` / commit hash / LLVM version / opt level
  - explicit target triple (`x86_64`, `aarch64`, or `aie`/`xdna2`)
  - exact git commit SHA (+ working tree dirty flag)
  - validated SRAM budget parameters (align, sram_limit, regions, total_allocated_bytes)
  - honest assurance status (never claiming unexecuted hardware conformance)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519

SCHEMA_VERSION = "pjrt-xdna2-receipt/v1"
SIGNATURE_DOMAIN = "pjrt-xdna2-rs:receipt:v1"
U64_MAX = (1 << 64) - 1
HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
ALLOWED_HW_STATUS = frozenset({"skipped_no_hardware", "simulator_passed", "hil_passed"})


class ReceiptError(ValueError):
    """Fail-closed validation or cryptographic verification error."""


def canonical_json_bytes(obj: Any) -> bytes:
    """Deterministic canonical JSON encoding (UTF-8, sorted keys, compact separators)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def sha256_file(path: Path) -> tuple[str, int]:
    """Compute lowercase SHA-256 hex digest and exact size in bytes of `path`."""
    if not path.is_file():
        raise ReceiptError(f"artifact does not exist or is not a file: {path}")
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
            size += len(chunk)
    return h.hexdigest(), size


def classify_target_triple(target_triple: str) -> str:
    """Classify and validate target triple into `x86_64`, `aarch64`, or `aie`."""
    if not isinstance(target_triple, str) or not target_triple.strip():
        raise ReceiptError("target_triple must be a non-empty string")
    lower = target_triple.strip().lower()
    if lower.startswith("x86_64-"):
        return "x86_64"
    if lower.startswith("aarch64-") or lower.startswith("arm64-"):
        return "aarch64"
    if lower.startswith(("aie-", "aie2-", "aie2p-", "xdna2-")):
        return "aie"
    raise ReceiptError(
        f"unsupported target_triple '{target_triple}'; expected x86_64-*, aarch64-*, or aie*/xdna2-*"
    )


def _is_power_of_two(val: int) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val > 0 and (val & (val - 1)) == 0


def validate_sram_budget(
    align_bytes: int,
    sram_limit_bytes: int,
    regions: list[dict[str, int]],
) -> int:
    """Mirror `xdna2-sram-kernel::validate_partition` invariants fail-closed."""
    if not _is_power_of_two(align_bytes) or align_bytes > U64_MAX:
        raise ReceiptError(f"invalid align_bytes: {align_bytes}")
    if (
        not isinstance(sram_limit_bytes, int)
        or isinstance(sram_limit_bytes, bool)
        or sram_limit_bytes <= 0
        or sram_limit_bytes > U64_MAX
    ):
        raise ReceiptError(f"invalid sram_limit_bytes: {sram_limit_bytes}")
    if not isinstance(regions, list):
        raise ReceiptError("regions must be a list")

    parsed: list[tuple[int, int]] = []
    total = 0
    for idx, reg in enumerate(regions):
        if not isinstance(reg, dict) or set(reg.keys()) != {"offset", "size"}:
            raise ReceiptError(f"region[{idx}] must have exact keys {{'offset', 'size'}}")
        offset = reg["offset"]
        size = reg["size"]
        for field_name, val in (("offset", offset), ("size", size)):
            if not isinstance(val, int) or isinstance(val, bool) or val < 0 or val > U64_MAX:
                raise ReceiptError(f"region[{idx}].{field_name} out of u64 range: {val}")
        if size == 0:
            raise ReceiptError(f"region[{idx}] has zero size")
        if offset % align_bytes != 0:
            raise ReceiptError(
                f"region[{idx}].offset ({offset}) is not aligned to {align_bytes}"
            )
        end = offset + size
        if end > U64_MAX:
            raise ReceiptError(f"region[{idx}] offset + size overflows u64")
        if end > sram_limit_bytes:
            raise ReceiptError(
                f"region[{idx}] end ({end}) exceeds sram_limit_bytes ({sram_limit_bytes})"
            )
        total += size
        if total > sram_limit_bytes or total > U64_MAX:
            raise ReceiptError(
                f"total allocated bytes ({total}) exceeds sram_limit_bytes ({sram_limit_bytes})"
            )
        parsed.append((offset, end))

    for i in range(len(parsed)):
        a_off, a_end = parsed[i]
        for j in range(i + 1, len(parsed)):
            b_off, b_end = parsed[j]
            if not (a_end <= b_off or b_end <= a_off):
                raise ReceiptError(f"overlapping SRAM regions at indices {i} and {j}")

    return total


def probe_rustc_info() -> dict[str, str]:
    """Read exact `rustc --version` and `rustc -Vv` metadata."""
    ver = subprocess.check_output(["rustc", "--version"], text=True).strip()
    vv = subprocess.check_output(["rustc", "-Vv"], text=True)
    meta: dict[str, str] = {"rustc_version": ver}
    for line in vv.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            key = k.strip().lower().replace("-", "_").replace(" ", "_")
            meta[key] = v.strip()
    return {
        "rustc_version": meta["rustc_version"],
        "rustc_commit_hash": meta.get("commit_hash", "unknown"),
        "llvm_version": meta.get("llvm_version", "unknown"),
        "host_triple": meta.get("host", "unknown"),
    }


def probe_git_info(repo_dir: Path) -> dict[str, Any]:
    """Read exact git HEAD commit SHA and working-tree cleanliness."""
    sha = subprocess.check_output(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True
    ).strip()
    status = subprocess.check_output(
        ["git", "-C", str(repo_dir), "status", "--porcelain"], text=True
    ).strip()
    if not HEX40_RE.match(sha):
        raise ReceiptError(f"invalid git commit sha: {sha}")
    return {
        "git_commit_sha": sha,
        "git_dirty": bool(status),
    }


def generate_ed25519_keypair() -> tuple[bytes, bytes]:
    """Return raw `(private_key_32_bytes, public_key_32_bytes)`."""
    priv = ed25519.Ed25519PrivateKey.generate()
    priv_raw = priv.private_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PrivateFormat.Raw,
        encryption_algorithm=serialization.NoEncryption(),
    )
    pub_raw = priv.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    return priv_raw, pub_raw


def _signing_message(payload_bytes: bytes) -> bytes:
    return SIGNATURE_DOMAIN.encode("ascii") + b"\n" + payload_bytes


def build_receipt_payload(
    *,
    artifact_path: Path,
    artifact_display_path: str,
    artifact_kind: str,
    target_triple: str,
    opt_level: str,
    rustc_info: dict[str, str],
    git_info: dict[str, Any],
    align_bytes: int,
    sram_limit_bytes: int,
    regions: list[dict[str, int]],
    kraken_panic_free_verified: bool = False,
    miri_c_abi_verified: bool = False,
    xdna2_hw_conformance: str = "skipped_no_hardware",
    compilation_chain: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build and validate a canonical receipt payload bound to an artifact."""
    arch_family = classify_target_triple(target_triple)
    if xdna2_hw_conformance not in ALLOWED_HW_STATUS:
        raise ReceiptError(f"invalid xdna2_hw_conformance status: {xdna2_hw_conformance}")
    if not HEX40_RE.match(str(git_info.get("git_commit_sha", ""))):
        raise ReceiptError(f"invalid git_commit_sha: {git_info.get('git_commit_sha')}")
    if not rustc_info.get("rustc_version"):
        raise ReceiptError("rustc_version must be non-empty")

    artifact_sha256, size_bytes = sha256_file(artifact_path)
    total_allocated = validate_sram_budget(align_bytes, sram_limit_bytes, regions)

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "artifact": {
            "kind": artifact_kind,
            "path": artifact_display_path.replace("\\", "/"),
            "sha256": artifact_sha256,
            "size_bytes": size_bytes,
        },
        "toolchain": {
            "host_triple": rustc_info["host_triple"],
            "llvm_version": rustc_info["llvm_version"],
            "opt_level": str(opt_level),
            "rustc_commit_hash": rustc_info["rustc_commit_hash"],
            "rustc_version": rustc_info["rustc_version"],
            "target_arch_family": arch_family,
            "target_triple": target_triple.strip(),
        },
        "source": {
            "git_commit_sha": git_info["git_commit_sha"],
            "git_dirty": bool(git_info["git_dirty"]),
        },
        "sram_budget": {
            "align_bytes": align_bytes,
            "regions": [{"offset": r["offset"], "size": r["size"]} for r in regions],
            "sram_limit_bytes": sram_limit_bytes,
            "total_allocated_bytes": total_allocated,
        },
        "assurance_status": {
            "aeneas_scope": "crates/xdna2-sram-kernel",
            "kraken_panic_free_verified": bool(kraken_panic_free_verified),
            "miri_c_abi_verified": bool(miri_c_abi_verified),
            "xdna2_hw_conformance": xdna2_hw_conformance,
        },
    }
    if compilation_chain:
        allowed_chain_keys = {
            "stablehlo_sha256",
            "mlir_aie_sha256",
            "insts_bin_sha256",
            "conformance_digest_sha256",
            "aie_toolchain_version",
            "aeneas_proof_sha256",
            "kraken_proof_sha256",
        }
        unknown = set(compilation_chain.keys()) - allowed_chain_keys
        if unknown:
            raise ReceiptError(f"unsupported compilation_chain keys: {sorted(unknown)}")
        for k, v in compilation_chain.items():
            if k.endswith("_sha256") and (not isinstance(v, str) or not HEX64_RE.match(v)):
                raise ReceiptError(f"invalid SHA-256 hex for compilation_chain.{k}")
        payload["compilation_chain"] = dict(sorted(compilation_chain.items()))
    return payload


def sign_receipt_payload(payload: dict[str, Any], private_key_raw: bytes) -> dict[str, Any]:
    """Sign a canonical JSON receipt payload with domain-separated Ed25519."""
    if len(private_key_raw) != 32:
        raise ReceiptError("Ed25519 private key must be exactly 32 raw bytes")
    priv = ed25519.Ed25519PrivateKey.from_private_bytes(private_key_raw)
    pub_raw = priv.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    payload_bytes = canonical_json_bytes(payload)
    payload_sha256 = hashlib.sha256(payload_bytes).hexdigest()
    sig_bytes = priv.sign(_signing_message(payload_bytes))
    return {
        "payload": payload,
        "payload_sha256": payload_sha256,
        "signature": {
            "algorithm": "Ed25519",
            "domain": SIGNATURE_DOMAIN,
            "public_key_hex": pub_raw.hex(),
            "signature_hex": sig_bytes.hex(),
        },
    }


def verify_receipt_envelope(
    envelope: dict[str, Any],
    *,
    artifact_path: Path,
    expected_public_key_hex: str | None = None,
    expected_target_triple: str | None = None,
    expected_git_commit: str | None = None,
    expected_rustc_version: str | None = None,
) -> dict[str, Any]:
    """Verify Ed25519 signature, canonical payload hash, SRAM invariants, and artifact SHA-256."""
    if not isinstance(envelope, dict):
        raise ReceiptError("receipt envelope must be a JSON object")
    for req in ("payload", "payload_sha256", "signature"):
        if req not in envelope:
            raise ReceiptError(f"missing top-level key: {req}")

    payload = envelope["payload"]
    sig_block = envelope["signature"]
    if not isinstance(payload, dict) or not isinstance(sig_block, dict):
        raise ReceiptError("payload and signature must be JSON objects")
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ReceiptError(f"unexpected schema_version: {payload.get('schema_version')}")

    if sig_block.get("algorithm") != "Ed25519":
        raise ReceiptError(f"unsupported signature algorithm: {sig_block.get('algorithm')}")
    if sig_block.get("domain") != SIGNATURE_DOMAIN:
        raise ReceiptError(f"unexpected signature domain: {sig_block.get('domain')}")

    pub_hex = sig_block.get("public_key_hex", "")
    sig_hex = sig_block.get("signature_hex", "")
    if not isinstance(pub_hex, str) or not HEX64_RE.match(pub_hex):
        raise ReceiptError("invalid public_key_hex")
    if not isinstance(sig_hex, str) or len(sig_hex) != 128:
        raise ReceiptError("invalid signature_hex length")
    if expected_public_key_hex is not None and pub_hex != expected_public_key_hex.lower():
        raise ReceiptError("public key mismatch")

    payload_bytes = canonical_json_bytes(payload)
    actual_payload_sha = hashlib.sha256(payload_bytes).hexdigest()
    if envelope["payload_sha256"] != actual_payload_sha:
        raise ReceiptError("payload_sha256 mismatch (payload tampered)")

    try:
        pub_key = ed25519.Ed25519PublicKey.from_public_bytes(bytes.fromhex(pub_hex))
        pub_key.verify(bytes.fromhex(sig_hex), _signing_message(payload_bytes))
    except (ValueError, InvalidSignature) as exc:
        raise ReceiptError(f"Ed25519 signature verification failed: {exc}") from exc

    # Re-validate bound toolchain, source, SRAM budget, and artifact SHA-256
    toolchain = payload.get("toolchain", {})
    target_triple = toolchain.get("target_triple", "")
    arch_family = classify_target_triple(target_triple)
    if toolchain.get("target_arch_family") != arch_family:
        raise ReceiptError("target_arch_family does not match target_triple")
    if expected_target_triple is not None and target_triple != expected_target_triple:
        raise ReceiptError(
            f"target_triple mismatch: expected {expected_target_triple}, got {target_triple}"
        )
    rustc_ver = toolchain.get("rustc_version", "")
    if not isinstance(rustc_ver, str) or not rustc_ver.strip():
        raise ReceiptError("missing rustc_version")
    if expected_rustc_version is not None and rustc_ver != expected_rustc_version:
        raise ReceiptError(
            f"rustc_version mismatch: expected {expected_rustc_version}, got {rustc_ver}"
        )

    source = payload.get("source", {})
    git_sha = source.get("git_commit_sha", "")
    if not isinstance(git_sha, str) or not HEX40_RE.match(git_sha):
        raise ReceiptError(f"invalid git_commit_sha: {git_sha}")
    if expected_git_commit is not None and git_sha != expected_git_commit:
        raise ReceiptError(f"git_commit_sha mismatch: expected {expected_git_commit}, got {git_sha}")

    budget = payload.get("sram_budget", {})
    computed_total = validate_sram_budget(
        budget.get("align_bytes"),
        budget.get("sram_limit_bytes"),
        budget.get("regions"),
    )
    if budget.get("total_allocated_bytes") != computed_total:
        raise ReceiptError(
            f"total_allocated_bytes mismatch: receipt={budget.get('total_allocated_bytes')} computed={computed_total}"
        )

    artifact_meta = payload.get("artifact", {})
    actual_sha, actual_size = sha256_file(artifact_path)
    if artifact_meta.get("sha256") != actual_sha:
        raise ReceiptError(
            f"artifact SHA-256 mismatch: receipt={artifact_meta.get('sha256')} disk={actual_sha}"
        )
    if artifact_meta.get("size_bytes") != actual_size:
        raise ReceiptError(
            f"artifact size mismatch: receipt={artifact_meta.get('size_bytes')} disk={actual_size}"
        )

    return payload


def _cmd_keygen(args: argparse.Namespace) -> int:
    priv_raw, pub_raw = generate_ed25519_keypair()
    Path(args.private_key).write_text(priv_raw.hex() + "\n", encoding="utf-8")
    Path(args.public_key).write_text(pub_raw.hex() + "\n", encoding="utf-8")
    print(json.dumps({"public_key_hex": pub_raw.hex()}, sort_keys=True))
    return 0


def _cmd_sign(args: argparse.Namespace) -> int:
    repo_dir = Path(args.repo_dir).resolve()
    artifact_path = Path(args.artifact).resolve()
    try:
        display_path = str(artifact_path.relative_to(repo_dir))
    except ValueError:
        display_path = artifact_path.name

    priv_hex = Path(args.private_key).read_text(encoding="utf-8").strip()
    regions = json.loads(args.regions)
    chain: dict[str, str] = {}
    for flag_name, key_name in (
        ("stablehlo_sha256", "stablehlo_sha256"),
        ("mlir_aie_sha256", "mlir_aie_sha256"),
        ("insts_bin_sha256", "insts_bin_sha256"),
        ("conformance_digest_sha256", "conformance_digest_sha256"),
        ("aie_toolchain_version", "aie_toolchain_version"),
        ("aeneas_proof_sha256", "aeneas_proof_sha256"),
        ("kraken_proof_sha256", "kraken_proof_sha256"),
    ):
        val = getattr(args, flag_name, None)
        if val:
            chain[key_name] = val

    payload = build_receipt_payload(
        artifact_path=artifact_path,
        artifact_display_path=display_path,
        artifact_kind=args.kind,
        target_triple=args.target_triple,
        opt_level=args.opt_level,
        rustc_info=probe_rustc_info(),
        git_info=probe_git_info(repo_dir),
        align_bytes=args.sram_align,
        sram_limit_bytes=args.sram_limit,
        regions=regions,
        kraken_panic_free_verified=args.kraken_panic_free,
        miri_c_abi_verified=args.miri_c_abi,
        xdna2_hw_conformance=args.hw_status,
        compilation_chain=chain or None,
    )
    envelope = sign_receipt_payload(payload, bytes.fromhex(priv_hex))
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(canonical_json_bytes(envelope) + b"\n")
    print(
        json.dumps(
            {
                "output": str(out_path),
                "artifact_sha256": payload["artifact"]["sha256"],
                "payload_sha256": envelope["payload_sha256"],
                "public_key_hex": envelope["signature"]["public_key_hex"],
            },
            sort_keys=True,
        )
    )
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    envelope = json.loads(Path(args.receipt).read_text(encoding="utf-8"))
    pub_hex = args.expected_public_key_hex
    if args.expected_public_key_file:
        pub_hex = Path(args.expected_public_key_file).read_text(encoding="utf-8").strip()
    verified = verify_receipt_envelope(
        envelope,
        artifact_path=Path(args.artifact),
        expected_public_key_hex=pub_hex,
        expected_target_triple=args.expected_target_triple,
        expected_git_commit=args.expected_git_commit,
        expected_rustc_version=args.expected_rustc_version,
    )
    print(
        json.dumps(
            {
                "verified": True,
                "artifact_sha256": verified["artifact"]["sha256"],
                "target_triple": verified["toolchain"]["target_triple"],
                "git_commit_sha": verified["source"]["git_commit_sha"],
            },
            sort_keys=True,
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="pjrt-xdna2-rs signed receipt-to-artifact binder")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_kg = sub.add_parser("keygen", help="Generate raw hex Ed25519 keypair")
    p_kg.add_argument("--private-key", required=True)
    p_kg.add_argument("--public-key", required=True)
    p_kg.set_defaults(func=_cmd_keygen)

    p_sign = sub.add_parser("sign", help="Bind and Ed25519-sign a compilation/partitioning receipt")
    p_sign.add_argument("--artifact", required=True)
    p_sign.add_argument("--kind", default="rust-object")
    p_sign.add_argument("--target-triple", required=True)
    p_sign.add_argument("--opt-level", default="2")
    p_sign.add_argument("--sram-align", type=int, required=True)
    p_sign.add_argument("--sram-limit", type=int, required=True)
    p_sign.add_argument("--regions", required=True, help="JSON list of {offset,size} objects")
    p_sign.add_argument("--private-key", required=True)
    p_sign.add_argument("--output", required=True)
    p_sign.add_argument("--repo-dir", default=".")
    p_sign.add_argument("--kraken-panic-free", action="store_true")
    p_sign.add_argument("--miri-c-abi", action="store_true")
    p_sign.add_argument("--hw-status", default="skipped_no_hardware")
    p_sign.add_argument("--stablehlo-sha256")
    p_sign.add_argument("--mlir-aie-sha256")
    p_sign.add_argument("--insts-bin-sha256")
    p_sign.add_argument("--conformance-digest-sha256")
    p_sign.add_argument("--aie-toolchain-version")
    p_sign.add_argument("--aeneas-proof-sha256")
    p_sign.add_argument("--kraken-proof-sha256")
    p_sign.set_defaults(func=_cmd_sign)

    p_ver = sub.add_parser("verify", help="Verify signed receipt against disk artifact")
    p_ver.add_argument("--receipt", required=True)
    p_ver.add_argument("--artifact", required=True)
    p_ver.add_argument("--expected-public-key-hex")
    p_ver.add_argument("--expected-public-key-file")
    p_ver.add_argument("--expected-target-triple")
    p_ver.add_argument("--expected-git-commit")
    p_ver.add_argument("--expected-rustc-version")
    p_ver.set_defaults(func=_cmd_verify)

    parsed = parser.parse_args(argv)
    try:
        return parsed.func(parsed)
    except ReceiptError as exc:
        print(f"RECEIPT_ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
