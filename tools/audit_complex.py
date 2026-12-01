#!/usr/bin/env python3
"""
audit_complex.py — post-docking geometry audit for a complex PDB.

`complex_validity.py` answers whether a pose is physically plausible against the
receptor: clashes, ring piercing, core occupancy. This answers a different
question — whether the *ligand itself* survived the pipeline intact. Every defect
this project has shipped was of that second kind and none of them were visible to
a clash check:

  - conformers rebuilt as enantiomers (bond lengths and angles perfect)
  - hydrogens placed where a neighbouring heavy atom now sat
  - hydroxyl H-O-C angles of exactly 180 degrees
  - a near-rigid torsion tree from element-blind bond perception
  - ring bonds driven as torsions, tearing rings open

Each check below exists because one of those reached a result unnoticed.

The reference is the ligand's own source PDB and the library artifacts written
beside it, so the audit is independent of whatever the docking engine reported.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

# Bond lengths to hydrogen, angstroms, by heavy-atom element.
_XH = {"C": 1.09, "N": 1.01, "O": 0.96, "S": 1.34}
_XH_TOL = 0.12

# An H this close to a heavy atom that is not its parent is overlapping it.
_H_OVERLAP = 0.90

# Hydroxyl / thiol H-O-C and H-S-C angles are tetrahedral-ish, never linear.
_OH_ANGLE_MIN = 95.0
_OH_ANGLE_MAX = 120.0


def _unit(v):
    return np.asarray(v, float) / np.linalg.norm(v)


def read_pdb_atoms(path, resname=None, chain=None, resseq=None):
    """
    Read ATOM/HETATM records, optionally restricted to one residue.

    Input:  path    -- PDB file
            resname -- keep only this residue name, or None for all
            chain   -- keep only this chain id, or None
            resseq  -- keep only this residue sequence number (string), or None
    Output: list of dicts with aname, element, resname, chain, resseq, xyz

    Columns are read by fixed PDB positions rather than by splitting, because
    PDB fields run together whenever a coordinate reaches five digits.
    """
    out = []
    for line in Path(path).read_text().splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        rn, ch, rs = line[17:20].strip(), line[21:22], line[22:26].strip()
        if resname is not None and rn != resname:
            continue
        if chain is not None and ch != chain:
            continue
        if resseq is not None and rs != resseq:
            continue
        el = line[76:78].strip() or line[12:16].strip()[:1]
        out.append({
            "aname": line[12:16].strip(), "element": el.upper(),
            "resname": rn, "chain": ch, "resseq": rs,
            "xyz": np.array([float(line[30:38]), float(line[38:46]),
                             float(line[46:54])]),
        })
    return out


def bonds_from_geometry(atoms, tolerance=0.15):
    """
    Perceive bonds with covalent radii, mirroring prep_ligand.build_bonds.

    Input:  atoms     -- records from read_pdb_atoms
            tolerance -- fractional allowance on the sum of covalent radii
    Output: adjacency list of indices

    Deliberately a local copy rather than an import: the audit must be able to
    disagree with the library code, which is the whole point of auditing.
    """
    rcov = {"H": 0.31, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57,
            "SI": 1.11, "P": 1.07, "S": 1.05, "CL": 1.02, "SE": 1.20,
            "BR": 1.20, "I": 1.39}
    n = len(atoms)
    xyz = np.array([a["xyz"] for a in atoms])
    r = np.array([rcov.get(a["element"], 0.77) for a in atoms])
    d = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
    lim = (r[:, None] + r[None, :]) * (1.0 + tolerance)
    close = (d < lim) & (d > 0.1)
    bonds = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if close[i, j]:
                bonds[i].append(j)
                bonds[j].append(i)
    for i in range(n):
        if atoms[i]["element"] == "H" and len(bonds[i]) > 1:
            keep = min(bonds[i], key=lambda j: d[i, j])
            for j in list(bonds[i]):
                if j != keep:
                    bonds[i].remove(j)
                    bonds[j].remove(i)
    return bonds


def check_hydrogens(atoms, bonds):
    """
    Every hydrogen bonded once, at a sane length, not sitting on another atom.

    Input:  atoms, bonds -- ligand records and adjacency
    Output: (list of problem strings, stats dict)

    This is the check that would have caught the original report of "thousands
    of unconnected protons floating around the heavy atoms", and separately the
    hydrogens that landed inside neighbouring oxygens once the scaffold was
    mirrored.
    """
    problems, lengths, nearest = [], [], []
    xyz = np.array([a["xyz"] for a in atoms])
    heavy = [i for i, a in enumerate(atoms) if a["element"] != "H"]
    for i, a in enumerate(atoms):
        if a["element"] != "H":
            continue
        if len(bonds[i]) != 1:
            problems.append(f"{a['aname']}: bonded to {len(bonds[i])} atoms, expected 1")
            continue
        p = bonds[i][0]
        dist = float(np.linalg.norm(xyz[i] - xyz[p]))
        lengths.append(dist)
        want = _XH.get(atoms[p]["element"])
        if want is not None and abs(dist - want) > _XH_TOL:
            problems.append(f"{a['aname']}-{atoms[p]['aname']}: {dist:.3f} A, "
                            f"expected {want:.2f}")
        others = [j for j in heavy if j != p]
        if others:
            dmin = float(min(np.linalg.norm(xyz[i] - xyz[j]) for j in others))
            nearest.append(dmin)
            if dmin < _H_OVERLAP:
                j = min(others, key=lambda k: np.linalg.norm(xyz[i] - xyz[k]))
                problems.append(f"{a['aname']}: {dmin:.3f} A from "
                                f"{atoms[j]['aname']}, which is not its parent")
    stats = {
        "n_hydrogens": len(lengths),
        "bond_len_min": min(lengths) if lengths else None,
        "bond_len_max": max(lengths) if lengths else None,
        "nearest_nonparent": min(nearest) if nearest else None,
    }
    return problems, stats


def check_polar_angles(atoms, bonds):
    """
    Hydroxyl and thiol H-X-C angles must be bent, never linear.

    Input:  atoms, bonds -- ligand records and adjacency
    Output: (list of problem strings, list of measured angles)

    A hybridisation guess that ignored lone pairs once tagged every hydroxyl
    oxygen as sp and placed its hydrogen at exactly 180 degrees from the carbon.
    """
    problems, angles = [], []
    xyz = np.array([a["xyz"] for a in atoms])
    for j, a in enumerate(atoms):
        if a["element"] not in ("O", "S"):
            continue
        hs = [k for k in bonds[j] if atoms[k]["element"] == "H"]
        hv = [k for k in bonds[j] if atoms[k]["element"] != "H"]
        if len(hs) != 1 or len(hv) != 1:
            continue
        v1, v2 = xyz[hs[0]] - xyz[j], xyz[hv[0]] - xyz[j]
        ang = math.degrees(math.acos(
            np.clip(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1, 1)))
        angles.append((a["aname"], ang))
        if not (_OH_ANGLE_MIN <= ang <= _OH_ANGLE_MAX):
            problems.append(f"{a['aname']}: H-{a['element']}-"
                            f"{atoms[hv[0]]['aname']} = {ang:.1f} deg")
    return problems, angles


def check_against_source(lig_atoms, lig_bonds, src_atoms, src_bonds):
    """
    Bond lengths, bond angles and ring geometry must match the source ligand.

    Input:  lig_atoms/lig_bonds -- ligand as found in the complex
            src_atoms/src_bonds -- the same ligand's source PDB
    Output: (list of problem strings, stats dict)

    Docking places and rotates; it does not stretch bonds or deform rings. Any
    drift here means the conformer was built wrong, not that it docked badly.
    Ring-closure bonds matter most: they are not internal coordinates in the
    Z-matrix rebuild, so nothing constrains them if a ring bond gets driven as
    a torsion.
    """
    problems = {}
    si = {a["aname"]: i for i, a in enumerate(src_atoms)}
    li = {a["aname"]: i for i, a in enumerate(lig_atoms)}
    shared = [nm for nm in li if nm in si]
    if not shared:
        return ["no atom names in common with the source ligand"], {}

    sx = np.array([a["xyz"] for a in src_atoms])
    lx = np.array([a["xyz"] for a in lig_atoms])

    worst_bond = worst_angle = 0.0
    for nm in shared:
        i = si[nm]
        for j in src_bonds[i]:
            nm2 = src_atoms[j]["aname"]
            if nm2 not in li:
                continue
            d0 = float(np.linalg.norm(sx[i] - sx[j]))
            d1 = float(np.linalg.norm(lx[li[nm]] - lx[li[nm2]]))
            worst_bond = max(worst_bond, abs(d1 - d0))

    def ang(x, i, j, k):
        v1, v2 = x[i] - x[j], x[k] - x[j]
        return math.acos(np.clip(v1 @ v2 /
                                 (np.linalg.norm(v1) * np.linalg.norm(v2)), -1, 1))

    for j, nmj in ((si[nm], nm) for nm in shared):
        nbs = [k for k in src_bonds[j] if src_atoms[k]["aname"] in li]
        for x in range(len(nbs)):
            for y in range(x + 1, len(nbs)):
                i, k = nbs[x], nbs[y]
                a0 = ang(sx, i, j, k)
                a1 = ang(lx, li[src_atoms[i]["aname"]], li[nmj],
                         li[src_atoms[k]["aname"]])
                worst_angle = max(worst_angle, abs(a1 - a0))

    out = []
    if worst_bond > 0.05:
        out.append(f"bond lengths drift up to {worst_bond:.3f} A from the source")
    if math.degrees(worst_angle) > 3.0:
        out.append(f"bond angles drift up to {math.degrees(worst_angle):.2f} deg "
                   f"from the source")
    stats = {"n_shared_atoms": len(shared),
             "max_bond_drift": worst_bond,
             "max_angle_drift_deg": math.degrees(worst_angle)}
    return out, stats


def check_chirality(lig_atoms, chirality_json):
    """
    Stereocentres must match the signature recorded at prep time.

    Input:  lig_atoms      -- ligand records from the complex
            chirality_json -- path to the ligand's chirality.json, or None
    Output: (list of problem strings, stats dict)
    """
    if chirality_json is None or not Path(chirality_json).exists():
        return [], {"checked": False}
    sig = json.loads(Path(chirality_json).read_text())
    pos = {a["aname"]: a["xyz"] for a in lig_atoms}
    bad, total = [], 0
    for c in sig.get("centres", []):
        names = [c["atom"]] + list(c["refs"])
        if any(nm not in pos for nm in names):
            continue
        total += 1
        cc = pos[c["atom"]]
        a, b, d = (pos[r] - cc for r in c["refs"])
        v = float(np.dot(a, np.cross(b, d)))
        if abs(v) < 0.5:
            continue
        if (1 if v > 0 else -1) != int(c["sign"]):
            bad.append(c["atom"])
    problems = ([f"{len(bad)} of {total} stereocentres inverted: "
                 f"{', '.join(bad[:8])}"] if bad else [])
    return problems, {"checked": True, "n_centres": total, "n_inverted": len(bad)}


def audit(complex_pdb, source_pdb, chirality_json, lig_resname, lig_chain,
          lig_resseq, verbose=True):
    """
    Run every check and return (problem_count, report_lines).

    Input:  complex_pdb    -- the docked complex
            source_pdb     -- the ligand's source PDB (reference geometry)
            chirality_json -- the ligand's prep-time signature, or None
            lig_resname / lig_chain / lig_resseq -- how the ligand is stamped
            verbose        -- include the measured values, not just failures
    Output: (int, list[str])
    """
    rep, nprob = [], 0
    lig = read_pdb_atoms(complex_pdb, lig_resname, lig_chain, lig_resseq)
    if not lig:
        return 1, [f"FAIL  no ligand records ({lig_resname}/{lig_chain}/"
                   f"{lig_resseq}) in {Path(complex_pdb).name}"]
    lb = bonds_from_geometry(lig)
    rep.append(f"ligand: {len(lig)} atoms "
               f"({sum(1 for a in lig if a['element'] != 'H')} heavy) "
               f"as {lig_resname} {lig_chain}{lig_resseq}")

    def section(title, problems, detail=None):
        nonlocal nprob
        nprob += len(problems)
        rep.append(f"  {'FAIL' if problems else 'ok  '}  {title}"
                   + (f"   {detail}" if detail and verbose else ""))
        for p in problems[:8]:
            rep.append(f"          {p}")
        if len(problems) > 8:
            rep.append(f"          ... and {len(problems) - 8} more")

    hp, hs = check_hydrogens(lig, lb)
    detail = ""
    if hs.get("n_hydrogens"):
        detail = (f"{hs['n_hydrogens']} H, lengths "
                  f"{hs['bond_len_min']:.3f}-{hs['bond_len_max']:.3f} A, "
                  f"nearest non-parent {hs['nearest_nonparent']:.3f} A")
    section("hydrogen geometry", hp, detail)

    pp, pa = check_polar_angles(lig, lb)
    detail = (f"{len(pa)} polar H, "
              f"{min(a for _, a in pa):.1f}-{max(a for _, a in pa):.1f} deg"
              if pa else "none present")
    section("hydroxyl / thiol angles", pp, detail)

    cp, cs = check_chirality(lig, chirality_json)
    section("stereochemistry",
            cp, f"{cs['n_centres']} centres" if cs.get("checked")
            else "no chirality.json — not checked")

    if source_pdb and Path(source_pdb).exists():
        src = read_pdb_atoms(source_pdb)
        sb = bonds_from_geometry(src)
        sp, ss = check_against_source(lig, lb, src, sb)
        detail = (f"{ss['n_shared_atoms']} atoms, max bond drift "
                  f"{ss['max_bond_drift']:.4f} A, max angle drift "
                  f"{ss['max_angle_drift_deg']:.3f} deg") if ss else ""
        section("internal geometry vs source", sp, detail)
    else:
        rep.append("  --    internal geometry vs source   (no source PDB given)")

    return nprob, rep


def main():
    ap = argparse.ArgumentParser(
        prog="audit_complex.py",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Audit a docked complex for ligand geometry defects that "
                    "clash checking cannot see.",
        epilog="""\
examples:
  audit_complex.py complex_Ligand_A1.pdb \\
      --source   data/ligands/Ligand_A1.pdb \\
      --chirality data/library/Ligand_A1/chirality.json

  # audit every complex for one receptor, resolving library paths by name
  audit_complex.py data/receptors/Heparanase_v5/results/complexes/*.pdb \\
      --library data/library --ligands data/ligands

exit status:
  0  every check passed on every complex
  1  at least one check failed
""")
    ap.add_argument("complex", nargs="+",
                    help="complex PDB file(s) to audit")
    ap.add_argument("--source", metavar="PDB", default=None,
                    help="ligand source PDB for reference geometry "
                         "(single-complex use)")
    ap.add_argument("--chirality", metavar="JSON", default=None,
                    help="ligand chirality.json from prep (single-complex use)")
    ap.add_argument("--library", metavar="DIR", default=None,
                    help="library root; chirality.json is resolved as "
                         "LIBRARY/<ligand>/chirality.json")
    ap.add_argument("--ligands", metavar="DIR", default=None,
                    help="ligand source root; the source PDB is resolved as "
                         "LIGANDS/<ligand>.pdb")
    ap.add_argument("--resname", default="LIG",
                    help="ligand residue name in the complex (default: LIG)")
    ap.add_argument("--chain", default="A",
                    help="ligand chain id in the complex (default: A)")
    ap.add_argument("--resseq", default="999",
                    help="ligand residue number in the complex (default: 999)")
    ap.add_argument("-q", "--quiet", action="store_true",
                    help="report only failures, omitting measured values")
    args = ap.parse_args()

    total = 0
    for cp in args.complex:
        name = Path(cp).stem
        if name.startswith("complex_"):
            name = name[len("complex_"):]
        src = args.source
        chi = args.chirality
        if src is None and args.ligands:
            cand = Path(args.ligands) / f"{name}.pdb"
            src = str(cand) if cand.exists() else None
        if chi is None and args.library:
            cand = Path(args.library) / name / "chirality.json"
            chi = str(cand) if cand.exists() else None

        n, rep = audit(cp, src, chi, args.resname, args.chain, args.resseq,
                       verbose=not args.quiet)
        total += n
        print(f"\n=== {Path(cp).name} ===")
        for line in rep:
            print(line)

    print()
    print(f"{'FAILED' if total else 'All checks passed'}"
          f"{f' — {total} problem(s) across {len(args.complex)} complex(es)' if total else ''}")
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
