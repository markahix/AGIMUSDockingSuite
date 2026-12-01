#!/usr/bin/env python3
"""
chirality.py
------------
Stereochemistry invariant for ligand geometry.

A reflection preserves every bond length and every bond angle exactly, and
negates every signed volume. Nothing in this pipeline that works on distances or
angles — clash detection, RMSD diversity, bond-length checks, AutoDock's scoring
— can therefore see a mirrored molecule. A conformer generator that rebuilt
molecules from a Z-matrix with one dihedral sign backwards shipped enantiomers
for every conformer past the first, undetected, until reconstructed hydrogens
started landing inside neighbouring oxygens.

Signed volume is the cheap, local quantity that does see it. For an atom with
three heavy neighbours at positions n1, n2, n3:

    V = (n1 - c) . [ (n2 - c) x (n3 - c) ]

Its sign is the handedness at that centre. Reflect the molecule and every V
flips; rotate or translate it, or rotate any torsion, and none of them do —
a centre's three neighbours are all bonded to it, so their relative arrangement
is fixed by bond angles no matter what any dihedral does. An inverted sign
therefore means a bug, never a legitimately sampled geometry.

Centres are keyed by atom name because that is what survives the whole chain:
source PDB -> PDBQT -> conformer -> AutoDock DLG -> complex PDB.

Planar centres (sp2, aromatic) have V near zero and a meaningless sign, so they
are excluded at signature time rather than producing noise.
"""

import numpy as np

# Signed volume below which a centre is treated as planar and its sign ignored.
# Tetrahedral carbon with three heavy neighbours measures ~2.3-2.7 A^3; sp2 and
# aromatic centres measure ~0. The gap is wide, so the exact cut is not delicate.
MIN_VOLUME = 0.5


def signed_volume(c, n1, n2, n3):
    """
    Handedness at one centre.

    Input:  c           - centre position, sequence of 3 floats
            n1, n2, n3  - positions of three neighbours, in a fixed order
    Output: float, the scalar triple product (n1-c) . [(n2-c) x (n3-c)], in A^3
    Behaviour: sign is the handedness, magnitude grows with how far the centre
               is from planar. Rotation and translation leave it unchanged;
               reflection negates it.
    """
    c = np.asarray(c, dtype=float)
    a = np.asarray(n1, dtype=float) - c
    b = np.asarray(n2, dtype=float) - c
    d = np.asarray(n3, dtype=float) - c
    return float(np.dot(a, np.cross(b, d)))


def find_centres(elements, bonds):
    """
    Locate the tetrahedral carbons whose handedness is worth recording.

    Input:  elements - per-atom element symbols, indexed as bonds is
            bonds    - adjacency list: bonds[i] is a list of atom indices
                       bonded to atom i
    Output: list of (centre_index, (i, j, k)) where i, j, k are three heavy
            neighbours of the centre, in ascending index order

    A centre must be a carbon, carry exactly four bonds, and have at least
    three heavy neighbours. That is the sp3 tetrahedral carbon: the only atom
    here whose handedness is both well defined and preserved by every operation
    the pipeline performs. Hydrogens are excluded as reference neighbours
    because they are stripped and reconstructed downstream and are not present
    in every representation, so a carbon may carry at most one of them.

    Three kinds of atom were previously admitted and are now rejected:

      - Non-carbons. Sulfamate sulfur (S bonded to N and three oxygens) was
        counted as a centre, but three equivalent oxygens make it a symmetric
        top rather than a stereocentre: exchanging two of them negates the
        signed volume while leaving the molecule unchanged.
      - Hydrogen. With the old flat-cutoff bond perception a hydrogen could
        acquire three "heavy neighbours" and be recorded as a centre, which is
        impossible for a real structure.
      - Carbons with other than four bonds. An sp2 carbon has three, and its
        signed volume is near zero and its sign meaningless.

    No substituent-distinguishability (CIP) test is applied, so a carbon
    bearing two identical heavy substituents is still admitted. That is
    deliberate: the purpose here is to detect a reflection or a corrupted
    rebuild, not to assign R/S. Any rigid local triple serves that purpose,
    because a reflection negates all of them, and atom names are preserved
    end to end so no relabelling can permute equivalent substituents.
    """
    out = []
    for i, nb in enumerate(bonds):
        if elements[i].upper() != "C" or len(nb) != 4:
            continue
        heavy = sorted(j for j in nb if elements[j].upper() != "H")
        if len(heavy) >= 3:
            out.append((i, tuple(heavy[:3])))
    return out


def signature(anames, elements, coords, bonds, min_volume=MIN_VOLUME):
    """
    Record the reference handedness of a structure.

    Input:  anames      - per-atom names (PDB atom names), indexed as coords
            elements    - per-atom element symbols
            coords      - (n, 3) array-like of atom positions
            bonds       - adjacency list of atom indices
            min_volume  - centres flatter than this are omitted as planar
    Output: JSON-serialisable dict:
            {"centres": [{"atom": name, "refs": [n1, n2, n3], "sign": 1 | -1,
                          "volume": float}, ...]}
    Behaviour: computes the signed volume at every qualifying centre and keeps
               those far enough from planar for the sign to be meaningful. Names
               rather than indices are stored so the signature stays valid across
               file formats that renumber atoms.
    """
    coords = np.asarray(coords, dtype=float)
    centres = []
    for i, refs in find_centres(elements, bonds):
        v = signed_volume(coords[i], coords[refs[0]], coords[refs[1]], coords[refs[2]])
        if abs(v) < min_volume:
            continue
        centres.append({
            "atom":   anames[i],
            "refs":   [anames[r] for r in refs],
            "sign":   1 if v > 0 else -1,
            "volume": round(v, 4),
        })
    return {"centres": centres}


def compile_signature(sig, anames):
    """
    Resolve a signature's atom names to indices for repeated checking.

    Input:  sig    - signature dict from signature()
            anames - per-atom names of the structure to be checked, in index
                     order
    Output: list of (centre_idx, r1_idx, r2_idx, r3_idx, expected_sign)
    Behaviour: done once so that checking many candidate geometries costs only
               arithmetic. Centres naming an atom that is absent are dropped,
               which is what lets a signature taken over all atoms be applied to
               a heavy-atom-only structure.
    """
    idx = {n: i for i, n in enumerate(anames)}
    out = []
    for c in sig.get("centres", []):
        names = [c["atom"]] + list(c["refs"])
        if any(n not in idx for n in names):
            continue
        out.append(tuple(idx[n] for n in names) + (int(c["sign"]),))
    return out


def verify_compiled(compiled, coords, min_volume=MIN_VOLUME):
    """
    Check one geometry against a compiled signature.

    Input:  compiled   - output of compile_signature()
            coords     - (n, 3) array-like of positions, indexed as the anames
                         passed to compile_signature()
            min_volume - centres that have gone planar are skipped rather than
                         reported, since their sign carries no information
    Output: list of centre indices whose handedness disagrees with the signature
    Behaviour: the hot path. Intended to be called per candidate conformer; a
               non-empty result means the geometry is not the molecule it claims
               to be.
    """
    coords = np.asarray(coords, dtype=float)
    bad = []
    for ci, r1, r2, r3, want in compiled:
        v = signed_volume(coords[ci], coords[r1], coords[r2], coords[r3])
        if abs(v) < min_volume:
            continue
        if (1 if v > 0 else -1) != want:
            bad.append(ci)
    return bad


def verify(sig, positions, min_volume=MIN_VOLUME):
    """
    Check a geometry given as a name -> position mapping.

    Input:  sig        - signature dict from signature()
            positions  - mapping of atom name to a sequence of 3 floats
            min_volume - as above
    Output: list of centre atom NAMES whose handedness disagrees
    Behaviour: the convenient form, for stages that hold PDB records rather than
               an indexed array — complex validation, for one. Centres whose
               atoms are not all present are skipped, so a signature recorded
               over the full molecule still applies to a heavy-atom-only pose.
    """
    bad = []
    for c in sig.get("centres", []):
        names = [c["atom"]] + list(c["refs"])
        if any(n not in positions for n in names):
            continue
        p = [positions[n] for n in names]
        v = signed_volume(p[0], p[1], p[2], p[3])
        if abs(v) < min_volume:
            continue
        if (1 if v > 0 else -1) != int(c["sign"]):
            bad.append(c["atom"])
    return bad


def describe(bad, total):
    """
    One-line human summary of a verify() result.

    Input:  bad   - list returned by verify() or verify_compiled()
            total - number of centres in the signature
    Output: str
    Behaviour: calls out the all-inverted case explicitly, because that is a
               whole-molecule reflection rather than a local error and points at
               a coordinate-rebuilding bug.
    """
    if not bad:
        return f"chirality OK ({total} centre(s))"
    if total and len(bad) == total:
        return (f"all {total} centre(s) inverted — the geometry is the mirror "
                f"image of the reference")
    return f"{len(bad)} of {total} centre(s) inverted: {', '.join(map(str, bad[:8]))}"
