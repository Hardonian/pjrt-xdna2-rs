#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Isolated Charon -> Aeneas -> Lean 4 extraction & proof check for `crates/xdna2-sram-kernel`.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

for tool in charon aeneas lake; do
  if ! command -v "${tool}" >/dev/null 2>&1; then
    echo "SKIP/BLOCKED: required tool '${tool}' is not installed on this host." >&2
    exit 2
  fi
done

mkdir -p "${SCRIPT_DIR}/generated"

charon cargo --preset=aeneas \
  --manifest-path "${REPO_ROOT}/crates/xdna2-sram-kernel/Cargo.toml" \
  --dest-file "${SCRIPT_DIR}/generated/xdna2_sram_kernel.llbc"

aeneas -backend lean \
  -dest "${SCRIPT_DIR}/generated" \
  "${SCRIPT_DIR}/generated/xdna2_sram_kernel.llbc"

(cd "${SCRIPT_DIR}" && lake build)
echo "AENEAS_LEAN_VERIFICATION=PASS"
