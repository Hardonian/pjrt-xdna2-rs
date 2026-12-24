# SPDX-License-Identifier: Apache-2.0
"""Verify that `crates/xdna2-sram-kernel` compiles without panic/unwind branches for Kraken."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

REQUIRED_KRAKEN_SYMBOLS = (
    "next_aligned_region",
    "check_all_disjoint",
    "validate_partition",
)

FORBIDDEN_DISASM_RE = re.compile(
    r"\b(callq?|bl|blr|ud2|brk|int3|syscall|svc)\b|panic|unwind|__C_specific_handler|_Unwind_Resume",
    re.IGNORECASE,
)


def find_objdump() -> str:
    for candidate in ("llvm-objdump", "objdump"):
        found = shutil.which(candidate)
        if found:
            return found
    raise RuntimeError("neither llvm-objdump nor objdump found on PATH")


def emit_sram_object(repo_dir: Path, target: str | None) -> Path:
    cmd = ["cargo", "rustc", "-p", "xdna2-sram-kernel", "--release"]
    if target:
        cmd.extend(["--target", target])
    cmd.extend(["--", "--emit=asm,obj", "-C", "opt-level=2"])
    subprocess.check_call(cmd, cwd=repo_dir)

    search_root = repo_dir / "target" / target / "release" if target else repo_dir / "target" / "release"
    candidates = sorted(
        search_root.rglob("xdna2_sram_kernel*.o"),
        key=lambda p: p.stat().st_mtime_ns,
        reverse=True,
    )
    if not candidates:
        raise RuntimeError(f"no xdna2_sram_kernel*.o object emitted under {search_root}")
    return candidates[0]


def audit_object(obj_path: Path) -> dict[str, object]:
    objdump = find_objdump()
    headers = subprocess.check_output([objdump, "-h", str(obj_path)], text=True)
    disasm = subprocess.check_output([objdump, "-d", "--demangle", str(obj_path)], text=True)
    symtab = subprocess.check_output([objdump, "-t", "--demangle", str(obj_path)], text=True)

    # Check .data and .bss are strictly 0 bytes
    for sec in (".data", ".bss"):
        m = re.search(rf"\b{re.escape(sec)}\s+([0-9a-fA-F]+)\b", headers)
        if m and int(m.group(1), 16) != 0:
            raise AssertionError(f"section {sec} must be 0 bytes, found 0x{m.group(1)}")

    # Check required Kraken symbols exist
    missing_syms = [s for s in REQUIRED_KRAKEN_SYMBOLS if s not in symtab]
    if missing_syms:
        raise AssertionError(f"missing Kraken target symbols: {missing_syms}")

    # Check every instruction line in disassembly for forbidden call/trap/panic/unwind ops
    violations: list[str] = []
    for line in disasm.splitlines():
        # Instruction lines in llvm-objdump start with whitespace + hex offset + ':'
        if re.match(r"^\s+[0-9a-fA-F]+:", line):
            if FORBIDDEN_DISASM_RE.search(line):
                violations.append(line.strip())
    if violations:
        raise AssertionError(
            "found forbidden call/trap/panic/unwind instructions in .text:\n" + "\n".join(violations)
        )

    sha256 = hashlib.sha256(obj_path.read_bytes()).hexdigest()
    return {
        "object_path": str(obj_path),
        "artifact_sha256": sha256,
        "size_bytes": obj_path.stat().st_size,
        "objdump": objdump,
        "symbols_present": list(REQUIRED_KRAKEN_SYMBOLS),
        "panic_unwind_call_violations": 0,
        "status": "PASS",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify xdna2-sram-kernel panic-freedom for Kraken")
    parser.add_argument("--repo-dir", default=".")
    parser.add_argument("--target", default=None)
    parser.add_argument("--obj", default=None, help="Skip cargo build and audit existing .o file")
    args = parser.parse_args(argv)

    obj_path = Path(args.obj) if args.obj else emit_sram_object(Path(args.repo_dir).resolve(), args.target)
    report = audit_object(obj_path)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001
        print(f"PANIC_FREEDOM_AUDIT_FAILED: {exc}", file=sys.stderr)
        raise SystemExit(1)
