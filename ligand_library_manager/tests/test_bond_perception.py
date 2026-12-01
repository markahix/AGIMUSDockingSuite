#!/usr/bin/env python3
"""
Guard: bond perception must be element-aware.

build_bonds once used a flat 2.0 A cutoff for every atom pair. That sits above
several non-bonded distances present in essentially every molecule in this
library -- intramolecular O-H...O hydrogen bonds near 1.6-2.0 A, geminal H...H
contacts near 1.75 A, and 1,3 H...C contacts near 1.9 A -- so those contacts
entered the molecular graph as bonds. In Ligand_A1 that produced 18 spurious
bonds, left 25 of 102 atoms over-valent, and closed false rings that suppressed
rotation: the molecule was perceived as having 3 rotatable bonds instead of 19.

These cases are built from exact geometry rather than from library files, so
the suite stays self-contained.
"""

import sys
import math
import importlib.util
from pathlib import Path

HERE   = Path(__file__).resolve().parent
MODULE = HERE.parent / "prep_ligand.py"

sys.path.insert(0, str(HERE.parent))        # prep_ligand imports library_state
spec = importlib.util.spec_from_file_location("prep_ligand", MODULE)
prep_ligand = importlib.util.module_from_spec(spec)
sys.modules["prep_ligand"] = prep_ligand
spec.loader.exec_module(prep_ligand)

build_bonds = prep_ligand.build_bonds

FAILURES = []


def check(cond, msg):
    if cond:
        print(f"  PASS  {msg}")
    else:
        print(f"  FAIL  {msg}")
        FAILURES.append(msg)


def atom(name, element, x, y, z):
    return {"aname": name, "element": element, "x": x, "y": y, "z": z}


def degree(bonds, i):
    return len(bonds[i])


def bonded(bonds, i, j):
    return j in bonds[i] and i in bonds[j]


def test_geminal_hydrogens_are_not_bonded():
    """Two H on one carbon sit ~1.75 A apart -- under the old 2.0 A cutoff."""
    # Tetrahedral CH2 with two heavy stubs.
    d, a = 1.09, math.radians(109.47 / 2)
    atoms = [
        atom("C1", "C", 0.0, 0.0, 0.0),
        atom("H1", "H",  d * math.sin(a), 0.0,  d * math.cos(a)),
        atom("H2", "H", -d * math.sin(a), 0.0,  d * math.cos(a)),
        atom("C2", "C", 0.0,  1.54 * math.sin(a), -1.54 * math.cos(a)),
        atom("C3", "C", 0.0, -1.54 * math.sin(a), -1.54 * math.cos(a)),
    ]
    sep = math.dist((atoms[1]["x"], atoms[1]["y"], atoms[1]["z"]),
                    (atoms[2]["x"], atoms[2]["y"], atoms[2]["z"]))
    b = build_bonds(atoms)
    check(sep < 2.0, f"the two H really are under the old cutoff ({sep:.2f} A)")
    check(not bonded(b, 1, 2), "geminal H-H is not a bond")
    check(degree(b, 0) == 4, f"carbon has 4 bonds (got {degree(b, 0)})")
    check(degree(b, 1) == 1 and degree(b, 2) == 1, "each H has exactly one bond")


def test_hydrogen_bond_is_not_a_covalent_bond():
    """O-H...O at 1.70 A H...O -- a hydrogen bond, not a bond."""
    atoms = [
        atom("O1", "O", 0.00, 0.0, 0.0),
        atom("H1", "H", 0.97, 0.0, 0.0),
        atom("O2", "O", 2.67, 0.0, 0.0),      # 1.70 A from H1
        atom("C1", "C", 3.40, 1.2, 0.0),
    ]
    b = build_bonds(atoms)
    check(bonded(b, 0, 1), "the real O-H bond is kept")
    check(not bonded(b, 1, 2), "the H...O hydrogen bond is rejected")
    check(degree(b, 1) == 1, f"H has exactly one bond (got {degree(b, 1)})")


def test_hydrogen_keeps_only_its_nearest_partner():
    """A bridging H equidistant-ish between two acceptors binds the nearer."""
    atoms = [
        atom("O1", "O", 0.00, 0.0, 0.0),
        atom("H1", "H", 1.00, 0.0, 0.0),      # 1.00 from O1
        atom("N1", "N", 2.05, 0.0, 0.0),      # 1.05 from H1
    ]
    b = build_bonds(atoms)
    check(degree(b, 1) == 1, f"H has exactly one bond (got {degree(b, 1)})")
    check(bonded(b, 0, 1), "H keeps the nearer partner (O at 1.00 A)")
    check(not bonded(b, 1, 2), "H drops the farther candidate (N at 1.05 A)")


def test_long_single_bonds_are_kept():
    """A 1.57 A C-C is real; a 3% tolerance would drop it."""
    for d in (1.54, 1.57, 1.60):
        atoms = [atom("C1", "C", 0.0, 0.0, 0.0), atom("C2", "C", d, 0.0, 0.0)]
        b = build_bonds(atoms)
        check(bonded(b, 0, 1), f"C-C at {d:.2f} A is a bond")


def test_nonbonded_heavy_contact_is_rejected():
    """Two oxygens 2.6 A apart are a contact, not a bond."""
    atoms = [atom("O1", "O", 0.0, 0.0, 0.0), atom("O2", "O", 2.6, 0.0, 0.0)]
    b = build_bonds(atoms)
    check(not bonded(b, 0, 1), "O...O at 2.60 A is not a bond")


def test_sulfur_bonds_are_not_dropped():
    """S-O 1.44 and S-N 1.63 are both well inside the limit."""
    atoms = [
        atom("S1", "S", 0.00, 0.00, 0.0),
        atom("O1", "O", 1.44, 0.00, 0.0),
        atom("N1", "N", 0.00, 1.63, 0.0),
    ]
    b = build_bonds(atoms)
    check(bonded(b, 0, 1), "S-O at 1.44 A is a bond")
    check(bonded(b, 0, 2), "S-N at 1.63 A is a bond")


def test_no_atom_is_over_valent_on_a_tetrahedral_carbon():
    """The whole point: a carbon ends with four bonds, never five."""
    d = 1.09
    v = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
    k = d / math.sqrt(3.0)
    atoms = [atom("C1", "C", 0.0, 0.0, 0.0)]
    for n, (x, y, z) in enumerate(v, start=1):
        atoms.append(atom(f"H{n}", "H", k * x, k * y, k * z))
    b = build_bonds(atoms)
    check(degree(b, 0) == 4, f"methane carbon has 4 bonds (got {degree(b, 0)})")
    check(all(degree(b, i) == 1 for i in range(1, 5)),
          "every methane H has exactly one bond")


def main():
    print("Bond perception guard")
    for fn in (test_geminal_hydrogens_are_not_bonded,
               test_hydrogen_bond_is_not_a_covalent_bond,
               test_hydrogen_keeps_only_its_nearest_partner,
               test_long_single_bonds_are_kept,
               test_nonbonded_heavy_contact_is_rejected,
               test_sulfur_bonds_are_not_dropped,
               test_no_atom_is_over_valent_on_a_tetrahedral_carbon):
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
