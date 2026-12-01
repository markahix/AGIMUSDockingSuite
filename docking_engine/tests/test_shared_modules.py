#!/usr/bin/env python3
"""
Guards the modules that exist as identical copies in more than one component.

Each container image is built from its own directory and gets only what `COPY
*.py` finds there, so a module needed by two components is physically duplicated
rather than imported across directories. Nothing enforces that the copies match.
A fix applied to one and not the other produces exactly the failure mode this
project has already hit twice: two components disagreeing about the same
operation, with no error anywhere — the ligand manager writing data the docking
engine interprets by different rules.

This compares the copies byte for byte. If it fails, the fix is to copy the
newer file over the older one, not to edit one of them further.

Run: python3 -I test_shared_modules.py   (stdlib only)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

# module name -> the component directories that must each hold an identical copy
SHARED = {
    "reconstruct_hydrogens.py": ["docking_engine", "ligand_library_manager"],
    "chirality.py":             ["docking_engine", "ligand_library_manager"],
}

FAIL = []


def check(c, m):
    print(f"  [{'PASS' if c else 'FAIL'}] {m}")
    if not c:
        FAIL.append(m)


print(f"repo root: {ROOT}")
for module, components in SHARED.items():
    paths = [ROOT / c / module for c in components]
    missing = [str(p.relative_to(ROOT)) for p in paths if not p.exists()]
    if missing:
        check(False, f"{module}: missing copy at {', '.join(missing)}")
        continue
    blobs = [p.read_bytes() for p in paths]
    same = all(b == blobs[0] for b in blobs)
    sizes = ", ".join(f"{c}={len(b)}B" for c, b in zip(components, blobs))
    check(same, f"{module}: copies identical across {len(paths)} components ({sizes})")

print()
if FAIL:
    print(f"{len(FAIL)} FAILED")
    print("Fix by copying the newer file over the other(s); do not hand-edit one copy.")
    sys.exit(1)
print("all tests passed")
