<!-- SPDX-License-Identifier: Apache-2.0 -->
# Signed Receipt-to-Artifact Binding (`pjrt-xdna2-receipt/v1`)

This specification defines deterministic cryptographic binding between compiled/partitioned artifacts (`.o`, `.rlib`, PJRT shared libraries, and future AIE2P `.xclbin` binaries) and their exact build provenance and SRAM budget parameters.

## Bound Payload Fields

Canonicalized via `json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")`:

- **`schema_version`**: `"pjrt-xdna2-receipt/v1"`
- **`artifact`**: `path`, `kind`, exact lowercase `sha256`, `size_bytes`
- **`toolchain`**: `rustc_version`, `rustc_commit_hash`, `llvm_version`, `host_triple`, `target_triple`, `target_arch_family` (`x86_64` | `aarch64` | `aie`), `opt_level`
- **`source`**: 40-hex `git_commit_sha`, `git_dirty`
- **`sram_budget`**: `align_bytes`, `sram_limit_bytes`, `regions` (`[{offset, size}]` re-validated against `xdna2-sram-kernel` invariants), `total_allocated_bytes`
- **`assurance_status`**: `aeneas_scope`, `kraken_panic_free_verified`, `miri_c_abi_verified`, `xdna2_hw_conformance` (`skipped_no_hardware` | `simulator_passed` | `hil_passed`)

## Ed25519 Signature Envelope

The signer signs the domain-separated byte string:

```text
b"pjrt-xdna2-rs:receipt:v1\n" + canonical_json_bytes(payload)
```

Verification is strictly fail-closed: any mismatch in artifact SHA-256, `payload_sha256`, Ed25519 signature, expected public key, target triple, `rustc_version`, `git_commit_sha`, or SRAM partition invariants terminates with a non-zero exit code.

## CLI Usage

```sh
# 1. Generate ephemeral Ed25519 keypair (never commit private keys)
python scripts/receipt_bind.py keygen \
  --private-key target/receipt.key \
  --public-key target/receipt.pub

# 2. Audit SRAM kernel panic-freedom and sign the emitted object
python scripts/verify_sram_panic_freedom.py
python scripts/receipt_bind.py sign \
  --artifact <path/to/xdna2_sram_kernel.o> \
  --kind rust-object \
  --target-triple x86_64-unknown-linux-gnu \
  --sram-align 64 \
  --sram-limit 65536 \
  --regions '[{"offset":0,"size":16384},{"offset":16384,"size":49152}]' \
  --private-key target/receipt.key \
  --kraken-panic-free \
  --miri-c-abi \
  --output target/xdna2_sram_kernel.receipt.json

# 3. Verify receipt against artifact on disk
python scripts/receipt_bind.py verify \
  --receipt target/xdna2_sram_kernel.receipt.json \
  --artifact <path/to/xdna2_sram_kernel.o> \
  --expected-public-key-file target/receipt.pub \
  --expected-target-triple x86_64-unknown-linux-gnu
```
