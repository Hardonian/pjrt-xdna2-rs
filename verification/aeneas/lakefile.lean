-- SPDX-License-Identifier: Apache-2.0
-- Isolated Lake project for Aeneas -> Lean 4 proofs of `crates/xdna2-sram-kernel`.
-- Toolchain is strictly pinned in `./lean-toolchain` and never cross-imports Kraken.

import Lake
open Lake DSL

package «xdna2_sram_aeneas» where
  leanOptions := #[
    ⟨`pp.unicode.fun, true⟩,
    ⟨`autoImplicit, false⟩
  ]

-- Wire to the local Aeneas Lean runtime in CI via `AENEAS_LEAN_LIB` or Nix flake path:
-- require aeneas from "../path/to/aeneas/backends/lean"

@[default_target]
lean_lib «Spec» where
  roots := #[`Spec]
