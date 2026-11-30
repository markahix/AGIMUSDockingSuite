#!/usr/bin/env python3
"""
Regression test for cofactor handling in complex assembly
(reconstruct_hydrogens.reconstruct_complex_hydrogens).

Guards the bug where the complex was split by record type — ATOM as receptor,
HETATM as ligand — which swept the receptor's cofactor records in with the
docked ligand. The first cofactor atom then supplied the residue name, chain
and number stamped on every reconstructed ligand hydrogen, and a cofactor atom
sharing an atom name with the ligand silently captured the ligand's hydrogens.

Also guards: cofactor records survive the rewrite untouched, a calcium ion
(atom named CA) gets no backbone HA, and protein hydrogens stay contiguous with
their own residue rather than landing in a trailing block.

Run: python3 -I test_cofactor_split.py   (numpy only)
"""
import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import reconstruct_hydrogens as rh

FAIL = []


def check(c, m):
    print(f"  [{'PASS' if c else 'FAIL'}] {m}")
    if not c:
        FAIL.append(m)


def line(rec, serial, name, resname, chain, resseq, xyz, elem):
    nm = name if len(name) >= 4 else f" {name:<3s}"
    return (f"{rec:<6s}{serial:5d} {nm:<4s} {resname:>3s} {chain}{resseq:>4s}    "
            f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00          {elem:>2s}\n")


tmp = Path("/tmp/claude_cofactor_regress")
tmp.mkdir(exist_ok=True)
pdb = tmp / "complex.pdb"

# ── A minimal complex: one ALA, a TPP cofactor, a Ca ion, and the ligand ─────
# The cofactor deliberately carries atom names C1/O2 that the ligand also uses,
# and a calcium whose atom name is CA — the backbone-template trap.
rows = [
    # protein residue (heavy atoms only, as build_complex writes it)
    ("ATOM",   "N",  "ALA", "A", "1",  (0.000, 0.000, 0.000), "N"),
    ("ATOM",   "CA", "ALA", "A", "1",  (1.458, 0.000, 0.000), "C"),
    ("ATOM",   "C",  "ALA", "A", "1",  (2.009, 1.420, 0.000), "C"),
    ("ATOM",   "O",  "ALA", "A", "1",  (1.251, 2.390, 0.000), "O"),
    ("ATOM",   "CB", "ALA", "A", "1",  (1.988,-0.773,-1.199), "C"),
    # cofactor, with hydrogens already present from the input structure
    ("HETATM", "C1", "TPP", "A", "401",(10.000, 0.000, 0.000), "C"),
    ("HETATM", "O2", "TPP", "A", "401",(11.200, 0.000, 0.000), "O"),
    ("HETATM", "H1", "TPP", "A", "401",( 9.640, 1.028, 0.000), "H"),
    # metal ion whose atom name collides with the protein backbone CA
    ("HETATM", "CA", " CA", "B", "1",  (20.000, 0.000, 0.000), "CA"),
]
lig = [
    ("HETATM", "C1", "LIG", "A", "999",(30.000, 0.000, 0.000), "C"),
    ("HETATM", "O2", "LIG", "A", "999",(31.430, 0.000, 0.000), "O"),
]

with open(pdb, "w") as f:
    n = 0
    for rec, nm, rn, ch, rs, xyz, el in rows:
        n += 1
        f.write(line(rec, n, nm, rn, ch, rs, np.array(xyz), el))
    f.write("TER\n")
    for rec, nm, rn, ch, rs, xyz, el in lig:
        n += 1
        f.write(line(rec, n, nm, rn, ch, rs, np.array(xyz), el))
    f.write("END\n")

# Ligand template: one hydroxyl H on O2, recorded in O2's local frame.
template = {
    "O2": {"element": "O", "refs": ["C1"],
           "hydrogens": [{"aname": "HO2", "local": [0.296, 0.913, 0.0]}]},
}

rh.reconstruct_complex_hydrogens(
    pdb, ligand_template=template, ligand_key=("LIG", "A", "999"))

out = [l for l in pdb.read_text().splitlines() if l.startswith(("ATOM", "HETATM"))]


def rows_of(resname, chain=None):
    return [l for l in out
            if l[17:20].strip() == resname and (chain is None or l[21] == chain)]


def names(ls):
    return [l[12:16].strip() for l in ls]


print("ligand hydrogen identity:")
lig_h = [l for l in out if l[12:16].strip() == "HO2"]
check(len(lig_h) == 1, "ligand hydroxyl H was reconstructed")
if lig_h:
    h = lig_h[0]
    check(h[17:20].strip() == "LIG",
          f"ligand H carries the ligand residue name (got {h[17:20].strip()!r})")
    check(h[21] == "A" and h[22:26].strip() == "999",
          f"ligand H carries the ligand chain/resSeq (got {h[21]}{h[22:26].strip()})")
    check(h.startswith("HETATM"), "ligand H is written as HETATM")
    # it must sit on the LIGAND O2 at (31.430, 0, 0), not the cofactor O2 at (11.2, 0, 0)
    hx = float(h[30:38])
    check(abs(hx - 31.430) < 2.0,
          f"ligand H placed on the ligand O2, not the cofactor's (x={hx:.3f})")

print("cofactor retention:")
tpp = rows_of("TPP")
check(len(tpp) == 3, f"all 3 TPP records retained (got {len(tpp)})")
check("H1" in names(tpp), "cofactor's own hydrogen survived the rewrite")
check(all(l.startswith("HETATM") for l in tpp), "cofactor stays HETATM")
check(all(float(l[30:38]) in (10.000, 11.200, 9.640) for l in tpp),
      "cofactor coordinates unchanged")
check(not any(l[17:20].strip() == "TPP" and l[12:16].strip().startswith("H")
              and l[12:16].strip() != "H1" for l in out),
      "no hydrogens invented on the cofactor")

print("metal ion:")
ca = rows_of("CA", chain="B")
check(len(ca) == 1, f"calcium ion kept as a single record (got {len(ca)})")
check(not any(n.startswith("H") for n in names(ca)),
      f"no backbone HA invented on the calcium (names {names(ca)})")

print("protein hydrogens:")
ala = rows_of("ALA")
check("HA" in names(ala) and "H" in names(ala), "ALA backbone H rebuilt")
check(len([n for n in names(ala) if n.startswith("HB")]) == 3, "ALA methyl H rebuilt")
idx = [i for i, l in enumerate(out) if l[17:20].strip() == "ALA"]
check(idx == list(range(idx[0], idx[-1] + 1)),
      "ALA hydrogens are contiguous with the residue, not a trailing block")

print("serials:")
ser = [int(l[6:11]) for l in out]
check(ser == list(range(1, len(ser) + 1)), "serials renumbered sequentially")

print()
if FAIL:
    print(f"{len(FAIL)} FAILED")
    sys.exit(1)
print("all tests passed")
