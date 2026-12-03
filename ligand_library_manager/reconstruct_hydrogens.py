#!/usr/bin/env python3
"""
reconstruct_hydrogens.py
------------------------
Reconstruct hydrogen positions analytically after docking.

AutoDock-GPU moves heavy atoms during the search but propagates hydrogen
positions rigidly from the input PDBQT's internal coordinates, so hydrogens
in the DLG output frequently have unphysical geometry relative to their
(moved) parent heavy atom. Those hydrogens are stripped and rebuilt here
from the docked heavy-atom positions.

Geometry convention
-------------------
Every placement routine receives absolute coordinates and works with bond
directions pointing FROM the central atom TOWARD each substituent:

    d_i = normalise(neighbour_i - center)

A hydrogen direction h satisfies  dot(h, d_i) = cos(theta)  where theta is
the ideal H-X-neighbour angle (109.47 sp3, 120 sp2, 180 sp). Mixing this
convention with its inverse is what previously placed aromatic hydrogens
inside their own ring and methyl hydrogens at the tetrahedral supplement.
"""

import json
import math
import numpy as np
from pathlib import Path


# ── Standard bond lengths (Angstrom) ─────────────────────────────────────────
_BL = {"C-H": 1.090, "N-H": 1.010, "O-H": 0.960,
       "S-H": 1.340, "P-H": 1.420}

def _bl(elem_parent: str) -> float:
    return _BL.get(f"{elem_parent.upper()}-H", 1.090)


# ── Ideal angles ─────────────────────────────────────────────────────────────
_TET = math.radians(109.4712)   # sp3 X-C-X
_TRI = math.radians(120.0)      # sp2 X-C-X


# ── Vector helpers ───────────────────────────────────────────────────────────

def _norm(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else np.array([1.0, 0.0, 0.0])


def _perp(v):
    """Any unit vector perpendicular to v."""
    v = _norm(v)
    ref = np.array([1.0, 0.0, 0.0]) if abs(v[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    return _norm(np.cross(v, ref))


def _basis(A, R1=None, R2=None):
    """
    Orthonormal frame (rows ex, ey, ez) for a heavy atom at A, built from up to
    two heavy reference positions. ex points A->R1; R2 (a second neighbour, or a
    grandparent) fixes the azimuth, so re-expressing a hydrogen's offset in this
    frame and rebuilding it from the docked references reproduces the real
    H-A-R1 angle and the torsion about A-R1. With only R1 the angle alone is
    reproduced (azimuth arbitrary); with neither, the world axes are used — a
    degenerate case that does not arise for a hydrogen on a bonded heavy atom.
    """
    if R1 is None:
        return np.eye(3)
    ex = _norm(R1 - A)
    if R2 is not None:
        cz = np.cross(ex, R2 - A)
        ez = _perp(ex) if np.linalg.norm(cz) < 1e-6 else _norm(cz)
    else:
        ez = _perp(ex)
    ey = np.cross(ez, ex)
    return np.array([ex, ey, ez])


def _elem_hyb(element, coordination, stored=None):
    """
    Hybridisation for the legacy geometric fallback only (a template that
    predates per-hydrogen local coordinates). O and S bearing a hydrogen are
    bent/sp3 — never sp, which is what splayed hydroxyls to 180 deg; carbon
    follows its bonded-atom count; nitrogen keeps the stored guess or defaults
    to sp3.
    """
    e = (element or "C").upper()
    if e in ("O", "S"):
        return "sp3"
    if e == "C":
        return "sp" if coordination <= 2 else ("sp2" if coordination == 3 else "sp3")
    return stored or "sp3"


def _rotate(v, axis, angle):
    """Rodrigues rotation of v about axis by angle (radians)."""
    axis = _norm(axis)
    return (v * math.cos(angle)
            + np.cross(axis, v) * math.sin(angle)
            + axis * np.dot(axis, v) * (1.0 - math.cos(angle)))


def _cone(axis_away, perp_ref, theta_from_axis, count, start_phi=0.0):
    """
    Unit vectors on a cone of half-angle theta_from_axis about axis_away,
    evenly spaced in azimuth. Used for freely-rotating groups (methyl) and
    for the general multi-hydrogen case.
    """
    axis_away = _norm(axis_away)
    perp_ref  = _norm(perp_ref - np.dot(perp_ref, axis_away) * axis_away)
    out = []
    for i in range(count):
        phi = start_phi + 2.0 * math.pi * i / count
        p   = _rotate(perp_ref, axis_away, phi)
        out.append(_norm(axis_away * math.cos(theta_from_axis)
                         + p * math.sin(theta_from_axis)))
    return out


# ── sp3 (tetrahedral) ────────────────────────────────────────────────────────

def _place_tetrahedral(center, neighbors, bond_len, n_h):
    """
    neighbors: absolute positions of bonded heavy atoms.
    Directions d_i point from center toward each neighbour.
    """
    d = [_norm(np.asarray(nb, dtype=float) - center) for nb in neighbors]

    if len(d) >= 3 and n_h == 1:
        # Fourth vertex: opposite the sum of the three existing bonds.
        return [center + _norm(-(d[0] + d[1] + d[2])) * bond_len]

    if len(d) == 2 and n_h == 2:
        # The two H lie in the plane bisecting, and perpendicular to, the
        # X-C-Y plane, at half the tetrahedral angle from the bisector.
        bisect = _norm(-(d[0] + d[1]))
        normal = np.cross(d[0], d[1])
        normal = _perp(d[0]) if np.linalg.norm(normal) < 1e-9 else _norm(normal)
        half   = _TET / 2.0
        return [center + _norm(bisect * math.cos(half) + normal * math.sin(half)) * bond_len,
                center + _norm(bisect * math.cos(half) - normal * math.sin(half)) * bond_len]

    if len(d) == 1 and n_h >= 1:
        # Cone about the direction AWAY from the single substituent. The
        # H-C-X angle is _TET, so the angle from the away-axis is pi - _TET.
        axis  = -d[0]
        theta = math.pi - _TET
        dirs  = _cone(axis, _perp(axis), theta, max(n_h, 3))[:n_h]
        return [center + v * bond_len for v in dirs]

    if len(d) == 0:
        base = [np.array([1.,1.,1.]), np.array([-1.,-1.,1.]),
                np.array([-1.,1.,-1.]), np.array([1.,-1.,-1.])]
        return [center + _norm(b) * bond_len for b in base[:n_h]]

    # Fallback: spread remaining vertices away from the mean bond direction.
    axis = -_norm(sum(d))
    return [center + v * bond_len
            for v in _cone(axis, _perp(axis), math.pi - _TET, n_h)]


# ── sp2 (trigonal planar) ────────────────────────────────────────────────────

def _place_trigonal(center, neighbors, bond_len, n_h):
    d = [_norm(np.asarray(nb, dtype=float) - center) for nb in neighbors]

    if len(d) >= 2 and n_h == 1:
        # Third vertex: in-plane, opposite the sum of the two existing bonds.
        return [center + _norm(-(d[0] + d[1])) * bond_len]

    if len(d) == 1 and n_h == 2:
        # Two H at 120 deg from the single substituent, coplanar with it.
        normal = _perp(d[0])
        return [center + _norm(d[0] * math.cos(_TRI) + p * math.sin(_TRI)) * bond_len
                for p in (normal, -normal)]

    if len(d) == 1 and n_h == 1:
        # Angle is fixed at 120 deg; the rotation about d is unconstrained
        # without a second reference atom (see C_prev handling for amides).
        normal = _perp(d[0])
        return [center + _norm(d[0] * math.cos(_TRI) + normal * math.sin(_TRI)) * bond_len]

    if len(d) == 0:
        return [center + _norm(v) * bond_len
                for v in _cone(np.array([0.,0.,1.]), np.array([1.,0.,0.]),
                               math.pi / 2, n_h)]

    axis = -_norm(sum(d))
    return [center + v * bond_len
            for v in _cone(axis, _perp(axis), math.pi - _TRI, n_h)]


# ── sp (linear) ──────────────────────────────────────────────────────────────

def _place_linear(center, neighbors, bond_len, n_h):
    if neighbors:
        d = _norm(np.asarray(neighbors[0], dtype=float) - center)
        return [center - d * bond_len]
    return [center + np.array([bond_len, 0.0, 0.0])]


def _place_hydrogens(center, heavy_neighbors, hybridization, bond_len, n_h):
    """Dispatch on hybridisation. center and neighbours are absolute coords."""
    if n_h <= 0:
        return []
    center = np.asarray(center, dtype=float)
    if hybridization == "sp2":
        return _place_trigonal(center, heavy_neighbors, bond_len, n_h)
    if hybridization == "sp":
        return _place_linear(center, heavy_neighbors, bond_len, n_h)
    return _place_tetrahedral(center, heavy_neighbors, bond_len, n_h)


# ══════════════════════════════════════════════════════════════════════════════
# Ligand hydrogen template
# ══════════════════════════════════════════════════════════════════════════════

def build_ligand_h_template(pdb_path: Path) -> dict:
    """
    Record, from the ORIGINAL ligand PDB, each hydrogen's position in the local
    frame of its parent heavy atom (defined by recorded reference atoms). At
    dock time the frame is rebuilt from the docked heavy atoms and the hydrogen
    reapplied, carrying its true bond length, angle and — where two references
    exist — torsion, without inferring hybridisation.
    """
    atoms = {}
    with open(pdb_path) as f:
        for line in f:
            if not line.startswith(("ATOM", "HETATM")):
                continue
            try:
                aname = line[12:16].strip()
                elem  = line[76:78].strip() if len(line) > 76 else ""
                if not elem:
                    raw  = "".join(c for c in aname if c.isalpha())
                    elem = raw[0].upper() if raw else "C"
                xyz = np.array([float(line[30:38]), float(line[38:46]),
                                float(line[46:54])])
            except (ValueError, IndexError):
                continue
            atoms[aname] = {"pos": xyz, "element": elem.upper(), "aname": aname}

    if not atoms:
        return {}

    names  = list(atoms)
    coords = np.array([atoms[n]["pos"] for n in names])
    bonds  = {n: [] for n in names}
    for i, ni in enumerate(names):
        for j in range(i + 1, len(names)):
            nj = names[j]
            ei, ej = atoms[ni]["element"], atoms[nj]["element"]
            cutoff = 1.35 if ("H" in (ei, ej)) else 2.0
            if float(np.linalg.norm(coords[i] - coords[j])) < cutoff:
                bonds[ni].append(nj)
                bonds[nj].append(ni)

    template = {}
    for aname, atom in atoms.items():
        if atom["element"] == "H":
            continue
        hs = [n for n in bonds[aname] if atoms[n]["element"] == "H"]
        if not hs:
            continue
        heavy = [n for n in bonds[aname] if atoms[n]["element"] != "H"]

        # Reference atoms that define the local frame: a bonded heavy atom, then
        # a second heavy neighbour if one exists, otherwise a heavy neighbour of
        # the first (a grandparent). Two references pin the torsion; one pins
        # only the bond angle; none (a hydrogen on an atom with no heavy
        # neighbour) falls back to world axes.
        refs = []
        if heavy:
            refs.append(heavy[0])
            if len(heavy) >= 2:
                refs.append(heavy[1])
            else:
                gp = next((n for n in bonds[heavy[0]]
                           if atoms[n]["element"] != "H" and n != aname), None)
                if gp:
                    refs.append(gp)

        A  = atom["pos"]
        R1 = atoms[refs[0]]["pos"] if len(refs) >= 1 else None
        R2 = atoms[refs[1]]["pos"] if len(refs) >= 2 else None
        basis = _basis(A, R1, R2)

        # Each hydrogen is stored as its offset from the parent heavy atom
        # expressed in that frame, so its true geometry is carried to the docked
        # pose without inferring hybridisation from the bonded-atom count.
        template[aname] = {
            "element": atom["element"],
            "refs":    refs,
            "hydrogens": [{"aname": h,
                           "local": [round(float(x), 4)
                                     for x in basis @ (atoms[h]["pos"] - A)]}
                          for h in hs],
        }
    return template


def save_ligand_h_template(pdb_path: Path, template_path: Path):
    template = build_ligand_h_template(pdb_path)
    template_path.write_text(json.dumps(template, indent=2))
    return template


# ══════════════════════════════════════════════════════════════════════════════
# Standard amino acid hydrogen geometry
# ══════════════════════════════════════════════════════════════════════════════

# Per-residue: {aname_heavy: (hybridization, [h_aname, ...], heavy_neighbor_names)}
# H names follow AMBER/PDB convention.
_AA_H_TEMPLATE = {
    # Backbone (common to all residues)
    "__backbone__": {
        "N":  ("sp3", ["H"],         ["CA", "C_prev"]),  # amide N
        "CA": ("sp3", ["HA"],        ["N", "C", "CB"]),
        "C":  ("sp2", [],            ["CA", "O", "N_next"]),  # no H on carbonyl C
    },
    "ALA": {
        "CB": ("sp3", ["HB1","HB2","HB3"], ["CA"]),
    },
    "ARG": {
        "CB": ("sp3", ["HB2","HB3"],       ["CA","CG"]),
        "CG": ("sp3", ["HG2","HG3"],       ["CB","CD"]),
        "CD": ("sp3", ["HD2","HD3"],       ["CG","NE"]),
        "NE": ("sp2", ["HE"],              ["CD","CZ"]),
        "NH1":("sp2", ["HH11","HH12"],     ["CZ"]),
        "NH2":("sp2", ["HH21","HH22"],     ["CZ"]),
    },
    "ASN": {
        "CB":  ("sp3", ["HB2","HB3"],   ["CA","CG"]),
        "ND2": ("sp2", ["HD21","HD22"], ["CG"]),
    },
    "ASP": {
        "CB": ("sp3", ["HB2","HB3"], ["CA","CG"]),
    },
    "CYS": {
        "CB": ("sp3", ["HB2","HB3"], ["CA","SG"]),
        "SG": ("sp3", ["HG"],        ["CB"]),
    },
    "GLN": {
        "CB":  ("sp3", ["HB2","HB3"],   ["CA","CG"]),
        "CG":  ("sp3", ["HG2","HG3"],   ["CB","CD"]),
        "NE2": ("sp2", ["HE21","HE22"], ["CD"]),
    },
    "GLU": {
        "CB": ("sp3", ["HB2","HB3"], ["CA","CG"]),
        "CG": ("sp3", ["HG2","HG3"], ["CB","CD"]),
    },
    "GLY": {
        "CA": ("sp3", ["HA2","HA3"], ["N","C"]),  # override backbone HA
    },
    "HIS": {
        "CB":  ("sp3", ["HB2","HB3"], ["CA","CG"]),
        "ND1": ("sp2", ["HD1"],       ["CG","CE1"]),
        "CD2": ("sp2", ["HD2"],       ["CG","NE2"]),
        "CE1": ("sp2", ["HE1"],       ["ND1","NE2"]),
    },
    "ILE": {
        "CB":  ("sp3", ["HB"],           ["CA","CG1","CG2"]),
        "CG1": ("sp3", ["HG12","HG13"],  ["CB","CD1"]),
        "CG2": ("sp3", ["HG21","HG22","HG23"], ["CB"]),
        "CD1": ("sp3", ["HD11","HD12","HD13"], ["CG1"]),
    },
    "LEU": {
        "CB":  ("sp3", ["HB2","HB3"],          ["CA","CG"]),
        "CG":  ("sp3", ["HG"],                 ["CB","CD1","CD2"]),
        "CD1": ("sp3", ["HD11","HD12","HD13"], ["CG"]),
        "CD2": ("sp3", ["HD21","HD22","HD23"], ["CG"]),
    },
    "LYS": {
        "CB": ("sp3", ["HB2","HB3"],           ["CA","CG"]),
        "CG": ("sp3", ["HG2","HG3"],           ["CB","CD"]),
        "CD": ("sp3", ["HD2","HD3"],           ["CG","CE"]),
        "CE": ("sp3", ["HE2","HE3"],           ["CD","NZ"]),
        "NZ": ("sp3", ["HZ1","HZ2","HZ3"],     ["CE"]),
    },
    "MET": {
        "CB": ("sp3", ["HB2","HB3"],           ["CA","CG"]),
        "CG": ("sp3", ["HG2","HG3"],           ["CB","SD"]),
        "CE": ("sp3", ["HE1","HE2","HE3"],     ["SD"]),
    },
    "PHE": {
        "CB":  ("sp3", ["HB2","HB3"], ["CA","CG"]),
        "CD1": ("sp2", ["HD1"],       ["CG","CE1"]),
        "CD2": ("sp2", ["HD2"],       ["CG","CE2"]),
        "CE1": ("sp2", ["HE1"],       ["CD1","CZ"]),
        "CE2": ("sp2", ["HE2"],       ["CD2","CZ"]),
        "CZ":  ("sp2", ["HZ"],        ["CE1","CE2"]),
    },
    "PRO": {
        "CB": ("sp3", ["HB2","HB3"], ["CA","CG"]),
        "CG": ("sp3", ["HG2","HG3"], ["CB","CD"]),
        "CD": ("sp3", ["HD2","HD3"], ["CG","N"]),
        # PRO N has no H
    },
    "SER": {
        "CB": ("sp3", ["HB2","HB3"], ["CA","OG"]),
        "OG": ("sp3", ["HG"],        ["CB"]),
    },
    "THR": {
        "CB":  ("sp3", ["HB"],                  ["CA","OG1","CG2"]),
        "OG1": ("sp3", ["HG1"],                 ["CB"]),
        "CG2": ("sp3", ["HG21","HG22","HG23"],  ["CB"]),
    },
    "TRP": {
        "CB":  ("sp3", ["HB2","HB3"], ["CA","CG"]),
        "CD1": ("sp2", ["HD1"],       ["CG","NE1"]),
        "NE1": ("sp2", ["HE1"],       ["CD1","CE2"]),
        "CE3": ("sp2", ["HE3"],       ["CD2","CZ3"]),
        "CZ2": ("sp2", ["HZ2"],       ["CE2","CH2"]),
        "CZ3": ("sp2", ["HZ3"],       ["CE3","CH2"]),
        "CH2": ("sp2", ["HH2"],       ["CZ2","CZ3"]),
    },
    "TYR": {
        "CB":  ("sp3", ["HB2","HB3"], ["CA","CG"]),
        "CD1": ("sp2", ["HD1"],       ["CG","CE1"]),
        "CD2": ("sp2", ["HD2"],       ["CG","CE2"]),
        "CE1": ("sp2", ["HE1"],       ["CD1","CZ"]),
        "CE2": ("sp2", ["HE2"],       ["CD2","CZ"]),
        "OH":  ("sp3", ["HH"],        ["CZ"]),
    },
    "VAL": {
        "CB":  ("sp3", ["HB"],                  ["CA","CG1","CG2"]),
        "CG1": ("sp3", ["HG11","HG12","HG13"],  ["CB"]),
        "CG2": ("sp3", ["HG21","HG22","HG23"],  ["CB"]),
    },
}

# Aliases for common variant names
_AA_ALIASES = {
    "HSD": "HIS", "HSE": "HIS", "HSP": "HIS",
    "HIE": "HIS", "HID": "HIS", "HIP": "HIS",
    "CYX": "CYS", "CYM": "CYS",
    "GLH": "GLU", "ASH": "ASP",
    "LYN": "LYS", "ARN": "ARG",
    "MSE": "MET",
}



# Backbone amide N is sp2, not sp3 — it is conjugated with the preceding
# carbonyl. Placing it as sp3 without a second reference atom was what
# produced ~47 deg CA-N-H angles.
_AA_H_TEMPLATE["__backbone__"]["N"]  = ("sp2", ["H"],  ["CA", "C_prev"])
_AA_H_TEMPLATE["__backbone__"]["CA"] = ("sp3", ["HA"], ["N", "C", "CB"])


# ══════════════════════════════════════════════════════════════════════════════
# PDB record formatting
# ══════════════════════════════════════════════════════════════════════════════

def _fmt_atom(record, serial, aname, resname, chain, resseq, xyz, element="H"):
    """
    Emit a PDB ATOM/HETATM line with correct column placement.
    Atom names of three characters or fewer are indented one column so the
    element symbol occupies columns 13-14, per PDB convention.
    """
    name = aname if len(aname) >= 4 else f" {aname:<3s}"
    return (f"{record:<6s}{serial:5d} {name:<4s} "
            f"{resname:>3s} {chain:1s}{resseq:>4s}    "
            f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}"
            f"  1.00  0.00          {element:>2s}\n")


def _element_of(aname: str) -> str:
    a = aname.strip()
    if a[:1].isdigit():
        a = a[1:]
    if a[:2].upper() in ("CL", "BR", "MG", "ZN", "FE", "MN", "NA", "CA"):
        return a[:2].capitalize()
    return a[:1].upper() if a else "C"


# ══════════════════════════════════════════════════════════════════════════════
# Residue hydrogen reconstruction
# ══════════════════════════════════════════════════════════════════════════════

def reconstruct_residue_hydrogens(residue_lines, resname, prev_c=None):
    """
    Build hydrogen positions for one residue from its heavy atoms.

    residue_lines: ATOM lines for this residue, heavy atoms only.
    prev_c:        position of the preceding residue's carbonyl carbon, used
                   to define the peptide plane for the backbone amide H.
                   Without it the amide H angle is still correct but its
                   rotation about N-CA is arbitrary.

    Returns a list of (aname, position) pairs.
    """
    canonical = _AA_ALIASES.get(resname, resname)
    res_tmpl  = _AA_H_TEMPLATE.get(canonical, {})
    backbone  = _AA_H_TEMPLATE.get("__backbone__", {})

    pos = {}
    for line in residue_lines:
        if not line.startswith(("ATOM", "HETATM")):
            continue
        try:
            pos[line[12:16].strip()] = np.array(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])])
        except (ValueError, IndexError):
            continue
    if not pos:
        return []

    placed = []

    def run(aname, entry):
        hyb, h_names, nb_names = entry
        if aname not in pos or not h_names:
            return
        neighbors = []
        for n in nb_names:
            if n == "C_prev":
                if prev_c is not None:
                    neighbors.append(prev_c)
            elif n == "N_next":
                continue
            elif n in pos:
                neighbors.append(pos[n])
        bond = _bl(_element_of(aname))
        for h_name, p in zip(h_names,
                             _place_hydrogens(pos[aname], neighbors,
                                              hyb, bond, len(h_names))):
            placed.append((h_name, p))

    # The backbone templates apply only to a real amino-acid residue. Without
    # this guard any residue carrying an atom named CA — a calcium ion, for
    # one — picks up a spurious HA from the backbone template.
    if {"N", "CA", "C"}.issubset(pos):
        # CA first (GLY has two HA), then the amide NH (absent on PRO).
        if canonical == "GLY" and "CA" in res_tmpl:
            run("CA", res_tmpl["CA"])
        elif "CA" in backbone:
            run("CA", backbone["CA"])

        if canonical != "PRO" and "N" in backbone:
            run("N", backbone["N"])

    # Side chain
    for aname, entry in res_tmpl.items():
        if canonical == "GLY" and aname == "CA":
            continue
        run(aname, entry)

    return placed


def reconstruct_ligand_hydrogens(heavy_lines, template):
    """
    Returns a list of (aname, position) pairs for the ligand.

    Each hydrogen is transferred from the prepared ligand's known-good geometry:
    its offset in the local frame of its parent heavy atom (from the recorded
    reference atoms) is reapplied to the docked heavy atoms, reproducing the real
    bond angle and, where two references exist, the torsion. A legacy template
    without per-hydrogen local coordinates falls back to geometric placement.
    """
    pos = {}
    for line in heavy_lines:
        if not line.startswith(("ATOM", "HETATM")):
            continue
        try:
            pos[line[12:16].strip()] = np.array(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])])
        except (ValueError, IndexError):
            continue

    placed = []
    for heavy, entry in (template or {}).items():
        if heavy not in pos:
            continue
        h_defs = entry.get("hydrogens") or []
        if not h_defs:
            continue

        if all("local" in h for h in h_defs):
            refs = entry.get("refs", [])
            R1 = pos[refs[0]] if len(refs) >= 1 and refs[0] in pos else None
            R2 = pos[refs[1]] if len(refs) >= 2 and refs[1] in pos else None
            A  = pos[heavy]
            frame = _basis(A, R1, R2)          # rows ex, ey, ez
            for h in h_defs:
                H = A + frame.T @ np.asarray(h["local"], dtype=float)
                placed.append((h["aname"], H))
        else:
            # Legacy template: place from hybridisation/bond length, element-
            # corrected so O/S hydroxyls and thiols are never treated as sp.
            neighbors = [pos[n] for n in entry.get("heavy_neighbors", []) if n in pos]
            bond = sum(h.get("bond_len", 0.97) for h in h_defs) / len(h_defs)
            hyb  = _elem_hyb(entry.get("element", "C"),
                             len(entry.get("heavy_neighbors", [])) + len(h_defs),
                             entry.get("hybridization"))
            for h_def, p in zip(h_defs, _place_hydrogens(pos[heavy], neighbors,
                                                         hyb, bond, len(h_defs))):
                placed.append((h_def["aname"], p))
    return placed


# ══════════════════════════════════════════════════════════════════════════════
# Whole-complex reconstruction
# ══════════════════════════════════════════════════════════════════════════════

def reconstruct_complex_hydrogens(complex_pdb: Path,
                                   ligand_template: dict | None = None,
                                   ligand_key: tuple | None = None) -> None:
    """
    Rewrite a hydrogen-stripped complex PDB with hydrogens rebuilt in place.

    Input:  complex_pdb     - complex written by build_complex: protein as ATOM,
                              cofactors and the docked ligand as HETATM
            ligand_template - per-hydrogen local-frame template for the ligand,
                              or None to leave the ligand unprotonated
            ligand_key      - (resname, chain, resSeq) stamped on the ligand by
                              build_complex. Without it every HETATM record is
                              taken to be ligand, which is correct only for a
                              receptor that carries no cofactors.
    Output: none - complex_pdb is rewritten in place.
    Behaviour: records are sorted into protein residues, cofactor residues and
               the ligand. Each protein residue's hydrogens are rebuilt from the
               amino-acid table and emitted immediately after that residue's own
               heavy atoms, so every hydrogen is contiguous with its residue; a
               trailing block leaves viewers unable to bond them. Cofactor
               records pass through untouched, keeping their input geometry and
               whatever hydrogens the input structure carried: docking does not
               move them, and inventing hydrogens on a metal or an
               unparameterised cofactor would be a guess. The ligand's hydrogens
               are rebuilt from the template and emitted after its heavy atoms.
               Serials are renumbered sequentially across everything written.
    """
    def _key(l):
        return (l[17:20].strip(), l[21], l[22:26].strip())

    want = tuple(ligand_key) if ligand_key is not None else None

    order, groups, lig_lines, header = [], {}, [], []
    seen_atom = False
    for line in Path(complex_pdb).read_text().splitlines(keepends=True):
        if not line.startswith(("ATOM", "HETATM")):
            # Header records are carried through rather than dropped. This
            # rewriter emits a whole new file from the records it recognises,
            # so anything it does not recognise used to disappear silently --
            # which would have deleted the clash REMARKs build_complex writes,
            # with nothing to show that it had happened.
            if not seen_atom and line.startswith(("REMARK", "HEADER", "TITLE",
                                                  "COMPND", "CRYST1")):
                header.append(line)
            continue
        seen_atom = True
        key = _key(line)
        if (want is not None and key == want) or \
           (want is None and line.startswith("HETATM")):
            lig_lines.append(line)
            continue
        gk = ("protein" if line.startswith("ATOM") else "cofactor", key)
        if gk not in groups:
            groups[gk] = []
            order.append(gk)
        groups[gk].append(line)

    # Carbonyl C of a residue, for the next residue's amide H.
    def carbonyl_c(lines):
        for l in lines:
            if l[12:16].strip() == "C":
                try:
                    return np.array([float(l[30:38]), float(l[38:46]),
                                     float(l[46:54])])
                except (ValueError, IndexError):
                    return None
        return None

    out, serial = [], 0
    prev_key, prev_c = None, None

    for gk in order:
        kind, (resname, chain, resseq) = gk
        lines = groups[gk]

        if kind == "cofactor":
            for l in lines:
                serial += 1
                out.append(l[:6] + f"{serial:5d}" + l[11:])
            prev_key, prev_c = None, None   # a cofactor breaks the chain
            continue

        # Only treat as a peptide neighbour if same chain and consecutive.
        use_prev = None
        if prev_key is not None and prev_key[1] == chain:
            try:
                if int(resseq) - int(prev_key[2]) == 1:
                    use_prev = prev_c
            except ValueError:
                pass

        for l in lines:
            serial += 1
            out.append(l[:6] + f"{serial:5d}" + l[11:])

        for aname, p in reconstruct_residue_hydrogens(lines, resname, use_prev):
            serial += 1
            out.append(_fmt_atom("ATOM", serial, aname, resname,
                                 chain, resseq, p, "H"))

        prev_key, prev_c = (resname, chain, resseq), carbonyl_c(lines)

    out.append("TER\n")

    # Ligand: heavy atoms then its reconstructed hydrogens.
    for l in lig_lines:
        serial += 1
        out.append(l[:6] + f"{serial:5d}" + l[11:])

    if ligand_template and lig_lines:
        lig_res, lig_chain, lig_seq = _key(lig_lines[0])
        for aname, p in reconstruct_ligand_hydrogens(lig_lines, ligand_template):
            serial += 1
            out.append(_fmt_atom("HETATM", serial, aname, lig_res,
                                 lig_chain, lig_seq, p, "H"))

    out.append("END\n")
    Path(complex_pdb).write_text("".join(header) + "".join(out))
