#!/usr/bin/env python3
"""
Regression test for conformer stereochemistry (prep_ligand._nerf).

Guards the bug where _nerf placed an atom at MINUS the dihedral that
generate_conformers' calc_dihedral_angle() measured. Conformers are rebuilt from
a Z-matrix, so every torsion came out negated and each conformer was written as
the mirror image of the input ligand: bond lengths and angles perfect, every
stereocentre inverted. Nothing downstream noticed, and AutoDock docked the
enantiomer. Conformer 1 escaped because it is written from the input coordinates
rather than reconstructed, so spot-checking conf_0001 looked fine.

The property under test is purely geometric, so no chemistry is needed: rebuild
an arbitrary tree of points from its own Z-matrix with no torsion overrides and
the result must be the input, not its mirror image. Random trees are used so the
stereocentres sit at many different depths — the original bug is invisible at a
centre whose neighbours all land in the copied root prefix.

Run: python3 -I test_conformer_chirality.py   (numpy only, no rdkit)
"""
import math
import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import prep_ligand as pl

FAIL = []


def check(c, m):
    print(f"  [{'PASS' if c else 'FAIL'}] {m}")
    if not c:
        FAIL.append(m)


def dihedral(a, b, c, d):
    """IUPAC signed dihedral a-b-c-d — the convention generate_conformers uses."""
    b1, b2, b3 = b - a, c - b, d - c
    n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
    n1 /= np.linalg.norm(n1)
    n2 /= np.linalg.norm(n2)
    m1 = np.cross(n1, b2 / np.linalg.norm(b2))
    return math.atan2(float(np.dot(m1, n2)), float(np.dot(n1, n2)))


def signed_volumes(P, children):
    """Chirality proxy: a reflection negates every one of these."""
    out = {}
    for i, kids in children.items():
        if len(kids) >= 3:
            u, v, w = (P[k] - P[i] for k in kids[:3])
            out[i] = float(np.dot(np.cross(u, v), w))
    return out


# ── 1. _nerf must reproduce the dihedral it is handed ────────────────────────
print("dihedral round trip (place an atom at a measured dihedral, re-measure):")
rng = np.random.default_rng(20261130)
worst = 0.0
for _ in range(500):
    a, b, c, d = rng.normal(size=(4, 3)) * 2.0
    want = dihedral(a, b, c, d)
    bl = float(np.linalg.norm(d - c))
    ba = math.acos(np.clip(float(np.dot((b - c) / np.linalg.norm(b - c), (d - c) / bl)), -1, 1))
    got = dihedral(a, b, c, pl._nerf(a, b, c, bl, ba, want))
    worst = max(worst, abs(math.degrees(want - got)))
check(worst < 1e-6, f"rebuilt dihedral matches the measured one (worst {worst:.2e} deg)")
print(f"         (the mirror-image bug shows here as ~2x the dihedral, up to 360 deg)")


# ── 2. Z-matrix round trip over random trees ─────────────────────────────────
print("\nZ-matrix round trip, no torsion overrides (must return the input):")
n_trials, bad_rmsd, bad_chir, depths, checked = 25, 0, 0, [], 0
for trial in range(n_trials):
    n = int(rng.integers(14, 26))
    parent = [-1, 0, 1] + [int(rng.integers(0, i)) for i in range(3, n)]
    X = rng.normal(size=(n, 3)) * 2.0

    children = {}
    for i, p in enumerate(parent):
        if p >= 0:
            children.setdefault(p, []).append(i)

    order = sorted(range(n), key=lambda i: (len({}), i))  # parents precede children
    order = []
    stack = [0]
    while stack:
        cur = stack.pop(0)
        order.append(cur)
        stack.extend(children.get(cur, []))

    # build the Z-matrix exactly as generate_conformers does
    zmat = {}
    for idx in order:
        p = parent[idx]
        if p < 0:
            zmat[idx] = None
            continue
        gp = parent[p]
        if gp < 0:
            zmat[idx] = (float(np.linalg.norm(X[idx] - X[p])), None, None)
            continue
        ggp = parent[gp]
        bl = float(np.linalg.norm(X[idx] - X[p]))
        ba = math.acos(np.clip(float(np.dot(
            (X[gp] - X[p]) / np.linalg.norm(X[gp] - X[p]), (X[idx] - X[p]) / bl)), -1, 1))
        zmat[idx] = (bl, ba, 0.0 if ggp < 0 else dihedral(X[ggp], X[gp], X[p], X[idx]))

    P = np.zeros((n, 3))
    for idx in order:
        e = zmat.get(idx)
        if e is None:
            P[idx] = X[idx]
            continue
        bl, ba, dih = e
        p = parent[idx]
        gp = parent[p] if p >= 0 else -1
        ggp = parent[gp] if gp >= 0 else -1
        if ba is None or ggp < 0:
            P[idx] = X[idx]
            continue
        P[idx] = pl._nerf(P[ggp], P[gp], P[p], bl, ba, dih)

    if float(np.sqrt(((P - X) ** 2).sum(axis=1).mean())) > 1e-8:
        bad_rmsd += 1
    ref, got = signed_volumes(X, children), signed_volumes(P, children)
    for k in ref:
        checked += 1
        d = 0
        cur = k
        while parent[cur] >= 0:
            cur = parent[cur]
            d += 1
        depths.append(d)
        if np.sign(ref[k]) != np.sign(got[k]):
            bad_chir += 1

check(bad_rmsd == 0, f"all {n_trials} trees rebuild to the input geometry ({bad_rmsd} failed)")
check(checked > 0, f"chirality centres exercised: {checked} across {n_trials} trees")
check(bad_chir == 0, f"no centre inverted handedness ({bad_chir} of {checked} inverted)")
check(max(depths) >= 3,
      f"centres reach depth {max(depths)} in the tree — deep enough to be "
      f"reconstructed rather than copied from the root prefix")

print()
if FAIL:
    print(f"{len(FAIL)} FAILED")
    sys.exit(1)
print("all tests passed")
