#!/usr/bin/env python3
"""
Regression test for ligand hydrogen reconstruction (reconstruct_hydrogens).

Guards the bug where a hydroxyl oxygen was tagged sp (from its bonded-atom
count) and its hydrogen splayed to a 180 deg H-O-C angle. Hydrogens are now
transferred from the prepared ligand's real local geometry, so angle and
torsion survive an arbitrary rigid displacement of the heavy atoms.

Run: python3 -I test_reconstruct_h.py   (numpy only, no rdkit)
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


def _ang(a, b, c):
    v1, v2 = a - b, c - b
    return np.degrees(np.arccos(np.clip(
        np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1, 1)))


def _line(i, name, elem, xyz):
    return (f"HETATM{i:>5} {name:<4} LIG A   1    "
            f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00          {elem:>2}\n")


def _write(atoms, path):
    with open(path, "w") as f:
        for i, (n, e, xyz) in enumerate(atoms, 1):
            f.write(_line(i, n, e, xyz))
        f.write("END\n")


def _rigid(seed):
    rng = np.random.default_rng(seed)
    th = rng.random(3) * 2 * np.pi
    Rx = np.array([[1, 0, 0], [0, np.cos(th[0]), -np.sin(th[0])], [0, np.sin(th[0]), np.cos(th[0])]])
    Ry = np.array([[np.cos(th[1]), 0, np.sin(th[1])], [0, 1, 0], [-np.sin(th[1]), 0, np.cos(th[1])]])
    Rz = np.array([[np.cos(th[2]), -np.sin(th[2]), 0], [np.sin(th[2]), np.cos(th[2]), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx, rng.random(3) * 12


def _reconstruct(atoms, template, R, t):
    """Rigid-displace the heavy atoms, rebuild hydrogens, return name->xyz."""
    heavy = []
    for i, (n, e, xyz) in enumerate(atoms, 1):
        if e == "H":
            continue
        heavy.append(_line(i, n, e, R @ xyz + t))
    return dict(rh.reconstruct_ligand_hydrogens(heavy, template))


tmp = Path("/tmp/claude_h_regress")
tmp.mkdir(exist_ok=True)

# ── Hydroxyl: ethanol with a correct ~108 deg H-O-C in the input ──────────────
C1 = np.array([0.0, 0.0, 0.0]); C2 = np.array([1.512, 0.0, 0.0]); O3 = np.array([2.0, 1.31, 0.0])
ax = -(C2 - O3) / np.linalg.norm(C2 - O3)
th = np.radians(180 - 108)
hdir = ax * np.cos(th) + np.array([0, 0, 1.0]) * np.sin(th)
HO3 = O3 + 0.96 * hdir / np.linalg.norm(hdir)
ethanol = [("C1", "C", C1), ("C2", "C", C2), ("O3", "O", O3), ("HO3", "H", HO3)]
_write(ethanol, tmp / "ethanol.pdb")
et = rh.build_ligand_h_template(tmp / "ethanol.pdb")

print("hydroxyl (ethanol):")
check("O3" in et and et["O3"].get("refs"), "hydroxyl O stored with reference frame (not a bare sp tag)")
check("hybridization" not in et["O3"], "no guessed hybridization written for the ligand")
# measure the rebuilt angle in the displaced frame
R, t = _rigid(1)
reb = _reconstruct(ethanol, et, R, t)
ang = _ang(reb["HO3"], R @ O3 + t, R @ C2 + t)
check(100 <= ang <= 113, f"rebuilt H-O-C is tetrahedral ({ang:.1f} deg), not linear")
check(ang < 150, "rebuilt H-O-C is not the 180 deg regression")

# ── Amide: planar N(-C=O)(-C)-H must stay coplanar after displacement ─────────
Cc = np.array([0.0, 0.0, 0.0]); Oc = np.array([-0.60, 1.05, 0.0])
N = np.array([1.33, 0.0, 0.0]); Cm = np.array([2.10, 1.20, 0.0])
d1 = (Cc - N) / np.linalg.norm(Cc - N); d2 = (Cm - N) / np.linalg.norm(Cm - N)
hd = -(d1 + d2) / np.linalg.norm(d1 + d2)
HN = N + 1.01 * hd                      # in the z=0 plane => planar amide
amide = [("Cc", "C", Cc), ("Oc", "O", Oc), ("N", "N", N), ("Cm", "C", Cm), ("HN", "H", HN)]
_write(amide, tmp / "amide.pdb")
am = rh.build_ligand_h_template(tmp / "amide.pdb")

print("amide (planar N-H):")
R, t = _rigid(3)
reb = _reconstruct(amide, am, R, t)
# out-of-plane distance of HN from the (Cc,N,Cm) plane in the displaced frame
pN, pC1, pC2 = R @ N + t, R @ Cc + t, R @ Cm + t
normal = np.cross(pC1 - pN, pC2 - pN); normal /= np.linalg.norm(normal)
oop = abs(np.dot(reb["HN"] - pN, normal))
check(oop < 0.05, f"amide N-H stays in plane (out-of-plane {oop:.3f} A)")
hnc = _ang(reb["HN"], pN, pC1)
check(110 <= hnc <= 128, f"amide H-N-C is trigonal ({hnc:.1f} deg)")

print()
if FAIL:
    print(f"{len(FAIL)} FAILED")
    sys.exit(1)
print("all tests passed")
