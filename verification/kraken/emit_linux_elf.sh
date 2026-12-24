#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Reproducible Linux ELF (x86_64 & aarch64) emission + panic-freedom audit + receipt signing
# for Kraken assembly -> Lean 4 lifting of `crates/xdna2-sram-kernel`.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
OUT_DIR="${SCRIPT_DIR}/generated"
mkdir -p "${OUT_DIR}"

TARGETS=("x86_64-unknown-linux-gnu" "aarch64-unknown-linux-gnu")

for target in "${TARGETS[@]}"; do
  if ! rustup target list --installed | grep -qx "${target}"; then
    echo "SKIP: rustup target '${target}' is not installed."
    continue
  fi
  echo "=== Emitting & auditing ${target} (-C opt-level=2) ==="
  python3 "${REPO_ROOT}/scripts/verify_sram_panic_freedom.py" \
    --repo-dir "${REPO_ROOT}" \
    --target "${target}" \
    > "${OUT_DIR}/panic_audit_${target}.json"
done
