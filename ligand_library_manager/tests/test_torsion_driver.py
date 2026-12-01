#!/usr/bin/env python3
"""
Guard: the torsion driver must turn the bond it thinks it is turning.

In the Z-matrix the dihedral placing atom `idx` is measured over
ggp-gp-p-idx, so it is the torsion about the **gp-p** bond, not about the
idx-p bond that `idx` sits on. The driver used to decide rotatability with
`(idx, p) in rot_set`, which names a different bond. In Ligand_A1 that meant 9
of 17 driven torsions turned a bond that was not rotatable, and every one of
those was a ring bond. Rotating a ring bond in a spanning-tree rebuild tears
the ring open -- the ring-closure neighbour is reached the long way round and
swings away -- which inverts the handedness of a ring carbon.

The second half of the same defect: the driver set an absolute dihedral for a
single atom. Turning a bond has to add the same delta to every child measured
over that axis; moving one while its siblings keep their recorded dihedrals
shears the substituents apart rather than rotating anything.

A torsion rotation changes no bond length, no bond angle, and no stereocentre,
and leaves every rigid group rigid. Those are the invariants asserted here. The
test molecule is built from ideal geometry so the suite needs no library files.

Run: python3 -I test_torsion_driver.py   (numpy only)
"""

import math
import sys
import random
import tempfile
import importlib.util
from pathlib import Path

import numpy as np

HERE   = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

spec = importlib.util.spec_from_file_location("prep_ligand", HERE.parent / "prep_ligand.py")
prep_ligand = importlib.util.module_from_spec(spec)
sys.modules["prep_ligand"] = prep_ligand
spec.loader.exec_module(prep_ligand)

import chirality

FAILURES = []


def check(cond, msg):
    print(f"  {'PASS' if cond else 'FAIL'}  {msg}")
    if not cond:
        FAILURES.append(msg)


def _unit(v):
    return np.asarray(v, dtype=float) / np.linalg.norm(v)


def complete_tetrahedral(c, nbrs, count, length):
    """Positions for `count` further bonds at a tetrahedral centre."""
    c = np.asarray(c, float)
    dirs = [_unit(np.asarray(p, float) - c) for p in nbrs]
    if len(dirs) == 1:
        a = dirs[0]
        tmp = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
        perp = _unit(np.cross(a, tmp))
        th, out = math.radians(109.47), []
        for k in range(count):
            phi = 2 * math.pi * k / max(count, 1)
            out.append(c + length * _unit(
                math.cos(th) * a + math.sin(th) *
                (math.cos(phi) * perp + math.sin(phi) * _unit(np.cross(a, perp)))))
        return out
    if len(dirs) == 2:
        bis, nrm = _unit(dirs[0] + dirs[1]), _unit(np.cross(dirs[0], dirs[1]))
        half = math.radians(109.47) / 2.0
        return [c + length * _unit(-bis * math.cos(half) + s * nrm * math.sin(half))
                for s in (1.0, -1.0)][:count]
    if len(dirs) == 3:
        return [c + length * _unit(-(dirs[0] + dirs[1] + dirs[2]))][:count]
    raise ValueError("unsupported neighbour count")


RING_NAMES = [f"C{k}" for k in range(1, 7)]


def build_molecule():
    """
    Chair cyclohexane. C1 carries OH and H, making it a ring stereocentre;
    C4 carries a CH2OH arm -- the molecule's one rotatable bond -- and an H.
    Every other ring carbon takes two hydrogens.

    This is the configuration that broke: a rotatable bond hanging off a ring
    carbon that is itself a stereocentre. Under the old rule the atom C7 was
    marked rotatable because C7-C4 is rotatable, but C7's dihedral turns
    C4-C3 -- a ring bond.
    """
    R, Z = 1.46, 0.25
    atoms = []

    def add(nm, el, p):
        p = np.asarray(p, float)
        atoms.append({"aname": nm, "element": el, "serial": len(atoms) + 1,
                      "resname": "LIG", "chain": "A", "resseq": 1,
                      "x": float(p[0]), "y": float(p[1]), "z": float(p[2])})
        return p

    ring = [add(f"C{k+1}", "C",
                (R * math.cos(math.radians(60 * k)),
                 R * math.sin(math.radians(60 * k)),
                 Z * (1 if k % 2 == 0 else -1)))
            for k in range(6)]
    nb = {k: (ring[(k - 1) % 6], ring[(k + 1) % 6]) for k in range(6)}

    o1, h2 = complete_tetrahedral(ring[0], nb[0], 2, 1.43)
    add("O1", "O", o1)
    add("H2", "H", ring[0] + 1.09 * _unit(h2 - ring[0]))
    add("H1", "H", o1 + 0.97 * _unit(o1 - ring[0] + np.array([0.4, 0.4, 0.3])))

    c7, h6 = complete_tetrahedral(ring[3], nb[3], 2, 1.54)
    add("C7", "C", c7)
    add("H6", "H", ring[3] + 1.09 * _unit(h6 - ring[3]))
    o2, h4, h5 = complete_tetrahedral(c7, [ring[3]], 3, 1.43)
    add("O2", "O", o2)
    add("H4", "H", c7 + 1.09 * _unit(h4 - c7))
    add("H5", "H", c7 + 1.09 * _unit(h5 - c7))
    add("H3", "H", o2 + 0.97 * _unit(o2 - c7 + np.array([0.3, -0.4, 0.5])))

    nh = 7
    for k in (1, 2, 4, 5):
        for p in complete_tetrahedral(ring[k], nb[k], 2, 1.09):
            add(f"H{nh}", "H", p)
            nh += 1
    return atoms


def read_conformer(path, anames):
    """
    Read a conformer PDBQT back into input-index order.

    write_flexible_pdbqt emits atoms in PDBQT branch order, NOT input index
    order, so reading positionally silently compares different atoms and makes
    even an untouched structure look displaced by several angstroms. Map by
    atom name.
    """
    pos = {}
    for line in path.read_text().splitlines():
        if line.startswith(("ATOM", "HETATM")):
            pos[line[12:16].strip()] = (float(line[30:38]),
                                        float(line[38:46]),
                                        float(line[46:54]))
    missing = [n for n in anames if n not in pos]
    if missing:
        raise AssertionError(f"{path.name} is missing atoms: {missing[:5]}")
    return np.array([pos[n] for n in anames])


def prepare():
    atoms = build_molecule()
    bonds = prep_ligand.build_bonds(atoms)
    elems = [a["element"] for a in atoms]
    anames = [a["aname"] for a in atoms]
    coords = np.array([[a["x"], a["y"], a["z"]] for a in atoms])
    arom = prep_ligand.get_aromaticity(atoms, bonds)
    rot = prep_ligand.get_rotatable_bonds(atoms, bonds, arom)
    return atoms, bonds, elems, anames, coords, arom, rot


def generate(n_confs=30):
    atoms, bonds, elems, anames, coords, arom, rot = prepare()
    charges = {a["serial"]: 0.0 for a in atoms}
    random.seed(20261201)
    with tempfile.TemporaryDirectory() as td:
        cdir = Path(td) / "conformers"
        n, err = prep_ligand.generate_conformers(
            Path("synthetic.pdb"), atoms, bonds, arom, rot, charges,
            cdir, n_confs, rmsd_threshold=0.25)
        frames = [read_conformer(f, anames) for f in sorted(cdir.glob("conf_*.pdbqt"))]
    return n, err, frames, (atoms, bonds, elems, anames, coords, rot)


def test_molecule_is_chemically_valid():
    atoms, bonds, elems, anames, coords, arom, rot = prepare()
    want = {"H": 1, "C": 4, "O": 2}
    bad = [anames[i] for i, nbs in enumerate(bonds)
           if len(nbs) != want[elems[i]]]
    check(bad == [], f"every atom has its expected valence (bad: {bad})")
    names = {(anames[i], anames[j]) for i, j in rot}
    check(names == {("C4", "C7")},
          f"exactly one rotatable bond, C4-C7 (got {sorted(names)})")
    sig = chirality.signature(anames, elems, coords, bonds)
    got = sorted(c["atom"] for c in sig["centres"])
    check(got == ["C1", "C4"], f"two ring stereocentres C1 and C4 (got {got})")


def test_generation_succeeds():
    n, err, frames, _ = generate()
    check(not err, f"no error reported (got {err[:90] if err else 'none'})")
    check(n >= 5, f"generated a useful number of conformers (got {n})")
    check(len(frames) == n, f"wrote one file per conformer ({len(frames)}/{n})")


def test_first_conformer_is_the_input():
    n, err, frames, ctx = generate()
    coords = ctx[4]
    rms = float(np.sqrt(((frames[0] - coords) ** 2).sum(axis=1).mean()))
    check(rms < 1e-3, f"conf_0001 reproduces the input geometry (RMSD {rms:.5f} A)")


def test_bond_lengths_and_angles_are_preserved():
    """A torsion changes neither. Tolerance is PDB write precision."""
    n, err, frames, ctx = generate()
    atoms, bonds, elems, anames, coords, rot = ctx
    pairs = [(i, j) for i in range(len(atoms)) for j in bonds[i] if j > i]
    ref_b = {(i, j): np.linalg.norm(coords[i] - coords[j]) for i, j in pairs}
    triples = []
    for j in range(len(atoms)):
        nbs = bonds[j]
        for x in range(len(nbs)):
            for y in range(x + 1, len(nbs)):
                triples.append((nbs[x], j, nbs[y]))

    def angle(P, i, j, k):
        v1, v2 = P[i] - P[j], P[k] - P[j]
        return math.acos(np.clip(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1, 1))

    ref_a = {t: angle(coords, *t) for t in triples}
    db = max(abs(np.linalg.norm(P[i] - P[j]) - d)
             for P in frames for (i, j), d in ref_b.items())
    da = max(abs(angle(P, *t) - a) for P in frames for t, a in ref_a.items())
    check(db < 0.01, f"every bond length preserved (max drift {db:.4f} A)")
    check(math.degrees(da) < 0.5,
          f"every bond angle preserved (max drift {math.degrees(da):.3f} deg)")


def test_the_ring_stays_rigid():
    """
    The sharp one. No bond in the ring is rotatable, so every distance between
    ring atoms must be identical in every conformer. Turning a ring bond -- the
    original defect -- opens the ring and this blows up immediately.
    """
    n, err, frames, ctx = generate()
    atoms, bonds, elems, anames, coords, rot = ctx
    idx = [anames.index(nm) for nm in RING_NAMES]
    ref = {(a, b): np.linalg.norm(coords[a] - coords[b])
           for ai, a in enumerate(idx) for b in idx[ai + 1:]}
    worst = max(abs(np.linalg.norm(P[a] - P[b]) - d)
                for P in frames for (a, b), d in ref.items())
    check(worst < 0.01,
          f"all 15 ring interatomic distances fixed (max drift {worst:.4f} A)")


def test_stereocentres_never_invert():
    n, err, frames, ctx = generate()
    atoms, bonds, elems, anames, coords, rot = ctx
    sig = chirality.signature(anames, elems, coords, bonds)
    comp = chirality.compile_signature(sig, anames)
    bad = sum(1 for P in frames if chirality.verify_compiled(comp, P))
    check(bad == 0, f"no conformer inverts a stereocentre ({bad} of {len(frames)} did)")


def test_the_arm_actually_moves():
    """Guard against a driver that preserves everything by doing nothing."""
    n, err, frames, ctx = generate()
    atoms, bonds, elems, anames, coords, rot = ctx
    arm = [anames.index(nm) for nm in ("O2", "H3", "H4", "H5")]
    spread = max(float(np.linalg.norm(P[i] - coords[i])) for P in frames for i in arm)
    check(spread > 0.5,
          f"the CH2OH arm is genuinely rotated (max displacement {spread:.2f} A)")
    diffs = [float(np.sqrt(((frames[i] - frames[0]) ** 2).sum(axis=1).mean()))
             for i in range(1, len(frames))]
    check(diffs and min(diffs) > 0.05,
          f"conformers are distinct (smallest RMSD to conf_0001 {min(diffs):.3f} A)"
          if diffs else "conformers are distinct")


def main():
    print("Torsion driver guard")
    for fn in (test_molecule_is_chemically_valid,
               test_generation_succeeds,
               test_first_conformer_is_the_input,
               test_bond_lengths_and_angles_are_preserved,
               test_the_ring_stays_rigid,
               test_stereocentres_never_invert,
               test_the_arm_actually_moves):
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
