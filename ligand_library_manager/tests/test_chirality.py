#!/usr/bin/env python3
"""
Tests for the chirality invariant (chirality.py).

A reflection preserves every bond length and bond angle and negates every signed
volume, so it is invisible to clash checks, RMSD and bond-length validation.
This module is the thing that sees it. These tests pin down the three properties
the rest of the pipeline relies on:

  1. the invariant is blind to what should not matter — translation, rotation,
     torsion rotation;
  2. it catches what should — a global reflection, and a single inverted centre;
  3. planar centres, whose sign is meaningless, are excluded rather than
     producing noise.

Run: python3 -I test_chirality.py   (numpy only)
"""
import math
import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import chirality as ch

FAIL = []


def check(c, m):
    print(f"  [{'PASS' if c else 'FAIL'}] {m}")
    if not c:
        FAIL.append(m)


def rot(seed):
    """A proper rotation (det +1), via QR of a random matrix."""
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q @ np.diag(np.sign(np.diag(r)))
    return q * np.linalg.det(q)


# ── a small molecule with four tetrahedral centres on a chain ────────────────
# Built by placing substituents at ideal tetrahedral directions so the geometry
# is chemically sane without depending on any external file.
t = 1.0 / math.sqrt(3.0)
TET = [np.array(v, dtype=float) * t for v in
       ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))]

anames, elems, xyz, bonds = [], [], [], []


def add(name, elem, pos, parent=None):
    anames.append(name)
    elems.append(elem)
    xyz.append(np.asarray(pos, dtype=float))
    bonds.append([])
    i = len(anames) - 1
    if parent is not None:
        bonds[i].append(parent)
        bonds[parent].append(i)
    return i


# Backbone C0-C1-C2-C3, every carbon tetravalent and every carbon a
# stereocentre. The two interior carbons already have two chain neighbours, so
# they take two substituents each; the two ends take three. Getting this wrong
# is not a harmless test detail: an earlier version of this fixture gave the
# interior carbons two chain neighbours plus O, N and H, making them
# pentavalent, and find_centres accepted them because it only counted heavy
# neighbours. It now requires a carbon with exactly four bonds, so an
# impossible atom is rejected here as it would be in a real structure.
prev = add("C0", "C", (0.0, 0.0, 0.0))
chain = [prev]
for k in range(1, 4):
    prev = add(f"C{k}", "C", xyz[prev] + 1.53 * TET[0] * (1 if k % 2 else -1)
               + np.array([0.0, 1.2 * k, 0.0]), prev)
    chain.append(prev)
for k, c in enumerate(chain):
    interior = 0 < k < len(chain) - 1
    add(f"O{k}", "O", xyz[c] + 1.43 * TET[1], c)
    add(f"N{k}", "N", xyz[c] + 1.47 * TET[2], c)
    if not interior:
        add(f"H{k}", "H", xyz[c] + 1.09 * TET[3], c)

# Every carbon must now be tetravalent, or the fixture is not a molecule.
for k, c in enumerate(chain):
    assert len(bonds[c]) == 4, f"C{k} has {len(bonds[c])} bonds, expected 4"

X = np.array(xyz)
sig = ch.signature(anames, elems, X, bonds)
n = len(sig["centres"])

print("signature:")
check(n >= 4, f"found {n} chiral centre(s) in the test molecule")
check(all(abs(c["volume"]) >= ch.MIN_VOLUME for c in sig["centres"]),
      "every recorded centre is far enough from planar for its sign to mean something")
check(all(isinstance(c["atom"], str) and len(c["refs"]) == 3
          for c in sig["centres"]),
      "centres are keyed by atom name with three named references")

print("\ninvariant under things that should not matter:")
comp = ch.compile_signature(sig, anames)
check(len(comp) == n, f"signature compiles against its own atom names ({len(comp)}/{n})")
check(ch.verify_compiled(comp, X) == [], "unchanged geometry passes")
check(ch.verify_compiled(comp, X + np.array([13.0, -7.0, 2.5])) == [],
      "translation passes")
for seed in (1, 2, 3):
    moved = X @ rot(seed).T
    if ch.verify_compiled(comp, moved) != []:
        check(False, f"rotation (seed {seed}) passes")
        break
else:
    check(True, "rotation passes (3 random proper rotations)")

print("\ncaught, as it must be:")
mirrored = X * np.array([1.0, 1.0, -1.0])
bad = ch.verify_compiled(comp, mirrored)
check(len(bad) == n, f"a global reflection inverts every centre ({len(bad)}/{n})")
# reflection composed with a rotation is still a reflection
bad2 = ch.verify_compiled(comp, (X * np.array([-1.0, 1.0, 1.0])) @ rot(5).T)
check(len(bad2) == n, f"reflection plus rotation still caught ({len(bad2)}/{n})")

# Invert exactly one centre: reflect its third reference atom through the plane
# containing the centre and its other two references. That negates the triple
# product at that centre alone — a local error rather than a whole-molecule
# reflection, which is the other failure mode the invariant has to separate.
entry = next(c for c in sig["centres"] if c["atom"] == "C1")
ic = anames.index("C1")
r1, r2, r3 = (anames.index(r) for r in entry["refs"])
single = X.copy()
nrm = np.cross(X[r1] - X[ic], X[r2] - X[ic])
nrm = nrm / np.linalg.norm(nrm)
v = X[r3] - X[ic]
single[r3] = X[ic] + v - 2.0 * np.dot(v, nrm) * nrm
bad3 = ch.verify_compiled(comp, single)
check(len(bad3) == 1 and anames[bad3[0]] == "C1",
      f"inverting one centre is caught, and only that centre "
      f"({[anames[b] for b in bad3]})")
check(len(ch.describe(bad3, n)) and "mirror image" not in ch.describe(
          [anames[b] for b in bad3], n),
      "describe() does not call a single inverted centre a mirror image")

print("\nname-keyed form and reporting:")
pos = {nm: X[i] for i, nm in enumerate(anames)}
check(ch.verify(sig, pos) == [], "verify() by name agrees on the good geometry")
mpos = {nm: mirrored[i] for i, nm in enumerate(anames)}
check(len(ch.verify(sig, mpos)) == n, "verify() by name catches the reflection")
partial = {nm: X[i] for i, nm in enumerate(anames) if elems[i] != "H"}
check(ch.verify(sig, partial) == [],
      "a heavy-atom-only pose still verifies (hydrogens are not referenced)")
check("mirror image" in ch.describe(ch.verify(sig, mpos), n),
      "describe() names the all-inverted case as a mirror image")
check("OK" in ch.describe([], n), "describe() reports a clean result")

print("\nplanar centres are excluded:")
pl_names = ["C", "A", "B", "D"]
pl_elems = ["C", "C", "C", "C"]
pl_xyz = np.array([[0.0, 0, 0], [1.4, 0, 0],
                   [-0.7, 1.21, 0], [-0.7, -1.21, 0]])
pl_bonds = [[1, 2, 3], [0], [0], [0]]
pl_sig = ch.signature(pl_names, pl_elems, pl_xyz, pl_bonds)
check(len(pl_sig["centres"]) == 0,
      "a planar sp2 centre is not recorded (its sign carries no information)")

print()
if FAIL:
    print(f"{len(FAIL)} FAILED")
    sys.exit(1)
print("all tests passed")
