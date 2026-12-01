#!/usr/bin/env python3
"""
Guard: the complex audit must fail the defects it exists to catch.

An audit that passes everything is worse than no audit, because it manufactures
confidence. Each case here is a defect this project actually shipped, injected
into an otherwise clean complex:

  - a mirrored ligand (stereochemistry)
  - a hydrogen sitting on a neighbouring heavy atom (hydrogen geometry)
  - a hydroxyl H-O-C driven to 180 degrees (polar angles)
  - a stretched bond (internal geometry vs source)

The complexes are built here from ideal geometry, so the suite needs no data
files and cannot drift with the library.

Run: python3 -I test_audit_complex.py   (numpy only)
"""

import json
import math
import sys
import tempfile
import importlib.util
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("audit_complex",
                                              HERE.parent / "audit_complex.py")
ac = importlib.util.module_from_spec(spec)
sys.modules["audit_complex"] = ac
spec.loader.exec_module(ac)

FAILURES = []


def check(cond, msg):
    print(f"  {'PASS' if cond else 'FAIL'}  {msg}")
    if not cond:
        FAILURES.append(msg)


def _unit(v):
    return np.asarray(v, float) / np.linalg.norm(v)


def ligand_atoms():
    """
    A small chiral ligand: C1 bearing O1(H), C2, C3 and H1, plus a hydroxyl.

    C1 has three distinct heavy neighbours and one hydrogen, so it is a genuine
    tetrahedral stereocentre under the pipeline's rule.
    """
    t = 1.0 / math.sqrt(3.0)
    tet = [np.array(v, float) * t for v in
           ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))]
    c1 = np.zeros(3)
    o1 = c1 + 1.43 * tet[0]
    c2 = c1 + 1.54 * tet[1]
    c3 = c1 + 1.54 * tet[2]
    h1 = c1 + 1.09 * tet[3]
    # Place the hydroxyl H at a real tetrahedral angle to C1. Extending along
    # the C1->O1 direction instead puts H-O-C near 180 degrees, which is the
    # very defect this fixture is supposed to represent as *absent*.
    d_oc = _unit(c1 - o1)
    perp = _unit(np.cross(d_oc, np.array([0.0, 0.0, 1.0])))
    th = math.radians(108.0)
    ho = o1 + 0.97 * _unit(math.cos(th) * d_oc + math.sin(th) * perp)
    atoms = [("C1", "C", c1), ("O1", "O", o1), ("C2", "C", c2),
             ("C3", "C", c3), ("H1", "H", h1), ("HO", "H", ho)]
    for k, base in (("H2", c2), ("H3", c3)):
        atoms.append((k, "H", base + 1.09 * _unit(base - c1)))
    return atoms


def write_complex(path, atoms):
    """Write a minimal complex: one receptor residue plus the ligand as LIG."""
    lines = []
    rec = [("N", "N", (8.0, 0.0, 0.0)), ("CA", "C", (9.4, 0.0, 0.0)),
           ("C", "C", (10.0, 1.4, 0.0))]
    for i, (nm, el, xyz) in enumerate(rec, start=1):
        lines.append(f"ATOM  {i:>5} {nm:<4} ALA A   1    "
                     f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}"
                     f"  1.00  0.00          {el:>2}")
    for i, (nm, el, xyz) in enumerate(atoms, start=len(rec) + 1):
        lines.append(f"HETATM{i:>5} {nm:<4} LIG A 999    "
                     f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}"
                     f"  1.00  0.00          {el:>2}")
    lines.append("END")
    Path(path).write_text("\n".join(lines) + "\n")


def write_source(path, atoms):
    lines = []
    for i, (nm, el, xyz) in enumerate(atoms, start=1):
        lines.append(f"HETATM{i:>5} {nm:<4} LIG A   1    "
                     f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}"
                     f"  1.00  0.00          {el:>2}")
    lines.append("END")
    Path(path).write_text("\n".join(lines) + "\n")


def write_chirality(path, atoms):
    """Signature for C1 from the clean geometry."""
    pos = {nm: np.asarray(x, float) for nm, _, x in atoms}
    refs = ["O1", "C2", "C3"]
    c = pos["C1"]
    a, b, d = (pos[r] - c for r in refs)
    v = float(np.dot(a, np.cross(b, d)))
    Path(path).write_text(json.dumps({"centres": [
        {"atom": "C1", "refs": refs, "sign": 1 if v > 0 else -1,
         "volume": round(v, 4)}]}))
    return abs(v)


def run_case(mutate=None):
    """Build a complex, optionally corrupt it, and return (nproblems, report)."""
    clean = ligand_atoms()
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        vol = write_chirality(td / "chirality.json", clean)
        write_source(td / "src.pdb", clean)
        atoms = [(nm, el, np.array(x, float)) for nm, el, x in clean]
        if mutate:
            atoms = mutate(atoms)
        write_complex(td / "cx.pdb", atoms)
        n, rep = ac.audit(td / "cx.pdb", td / "src.pdb", td / "chirality.json",
                          "LIG", "A", "999", verbose=False)
    return n, rep, vol


def failed_sections(rep):
    return {line.split("FAIL")[1].strip() for line in rep if "FAIL" in line}


def test_clean_complex_passes():
    n, rep, vol = run_case()
    check(vol >= 0.5, f"the test stereocentre is non-planar (|V| = {vol:.2f} A^3)")
    atoms = {nm: np.asarray(x, float) for nm, _, x in ligand_atoms()}
    v1, v2 = atoms["HO"] - atoms["O1"], atoms["C1"] - atoms["O1"]
    hoc = math.degrees(math.acos(
        v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2))))
    check(95.0 <= hoc <= 120.0,
          f"the fixture's own hydroxyl is bent, not linear ({hoc:.1f} deg)")
    check(n == 0, f"a clean complex reports no problems (got {n})")
    check(not failed_sections(rep), "no section fails on clean input")


def test_mirrored_ligand_is_caught():
    def mirror(atoms):
        return [(nm, el, x * np.array([1.0, 1.0, -1.0])) for nm, el, x in atoms]
    n, rep, _ = run_case(mirror)
    secs = failed_sections(rep)
    check(n > 0, f"a mirrored ligand is rejected ({n} problems)")
    check(any("stereo" in s for s in secs),
          f"stereochemistry is the section that fails (got {secs})")


def test_displaced_hydrogen_is_caught():
    def shove(atoms):
        out = []
        for nm, el, x in atoms:
            if nm == "H1":
                o1 = next(p for n2, _, p in atoms if n2 == "O1")
                x = o1 + np.array([0.25, 0.0, 0.0])   # sitting on O1
            out.append((nm, el, x))
        return out
    n, rep, _ = run_case(shove)
    secs = failed_sections(rep)
    check(n > 0, f"a hydrogen on top of a heavy atom is rejected ({n} problems)")
    check(any("hydrogen" in s for s in secs),
          f"hydrogen geometry is the section that fails (got {secs})")


def test_linear_hydroxyl_is_caught():
    def straighten(atoms):
        pos = {nm: x for nm, _, x in atoms}
        d = _unit(pos["O1"] - pos["C1"])
        out = []
        for nm, el, x in atoms:
            if nm == "HO":
                x = pos["O1"] + 0.97 * d          # H-O-C = 180 deg
            out.append((nm, el, x))
        return out
    n, rep, _ = run_case(straighten)
    secs = failed_sections(rep)
    check(n > 0, f"a 180-degree hydroxyl is rejected ({n} problems)")
    check(any("hydroxyl" in s for s in secs),
          f"polar angles is the section that fails (got {secs})")


def test_stretched_bond_is_caught():
    def stretch(atoms):
        pos = {nm: x for nm, _, x in atoms}
        d = _unit(pos["C2"] - pos["C1"])
        out = []
        for nm, el, x in atoms:
            if nm in ("C2", "H2"):
                x = x + 0.5 * d                   # C1-C2 lengthened
            out.append((nm, el, x))
        return out
    n, rep, _ = run_case(stretch)
    secs = failed_sections(rep)
    check(n > 0, f"a stretched bond is rejected ({n} problems)")
    check(any("source" in s for s in secs),
          f"geometry-vs-source is the section that fails (got {secs})")


def test_missing_ligand_is_reported_not_crashed():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        write_complex(td / "cx.pdb", [])
        n, rep = ac.audit(td / "cx.pdb", None, None, "LIG", "A", "999",
                          verbose=False)
    check(n > 0, "a complex with no ligand records is a failure, not a crash")
    check(any("no ligand records" in line for line in rep),
          "the message says the ligand is missing")


def main():
    print("Complex audit guard")
    for fn in (test_clean_complex_passes,
               test_mirrored_ligand_is_caught,
               test_displaced_hydrogen_is_caught,
               test_linear_hydroxyl_is_caught,
               test_stretched_bond_is_caught,
               test_missing_ligand_is_reported_not_crashed):
        print(f"\n{fn.__name__}:")
        fn()
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}):")
        for m in FAILURES:
            print(f"  - {m}")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
