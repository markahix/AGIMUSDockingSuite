#!/usr/bin/env python3
"""
test_complex_remarks.py - the clash/validity REMARK header on a complex PDB.

Three things are guarded here:

  * clash_pairs() agrees with count_clashes() by construction, because the
    pair detail is worthless the moment it can disagree with the number the
    `validation` column reports.
  * _remark_block() names the atoms involved, not just a count.
  * reconstruct_complex_hydrogens() carries the header through. It rewrites
    the whole file from the records it recognises, so before this guard it
    deleted every REMARK silently -- the header would have been written,
    then removed, with nothing in the log to say so.
"""

import sys
import tempfile
import importlib.util
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import complex_validity as cv                                    # noqa: E402

spec = importlib.util.spec_from_file_location("dock_batch",
                                              HERE.parent / "dock_batch.py")
db = importlib.util.module_from_spec(spec)
sys.modules["dock_batch"] = db
spec.loader.exec_module(db)

import reconstruct_hydrogens as rh                               # noqa: E402

FAILURES = []


def check(cond, msg):
    print(f"  {'PASS' if cond else 'FAIL'}  {msg}")
    if not cond:
        FAILURES.append(msg)


def atom(xyz, name="C1", ad4="C", resname="ALA", chain="A", resid="10"):
    elem = cv._ad4_to_element(ad4, name)
    return {"xyz": np.array(xyz, float), "ad4": ad4, "elem": elem,
            "name": name, "resname": resname, "resid": resid,
            "chain": chain, "is_h": elem in ("H", "D")}


def pdb_line(rec_type, serial, name, resname, chain, resseq, xyz, elem):
    return (f"{rec_type:<6s}{serial:5d} {name:<4s}{resname:>4s} {chain}"
            f"{resseq:>4d}    {xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}"
            f"  1.00  0.00          {elem:>2s}\n")


def test_pairs_and_count_cannot_disagree():
    rec = [atom((0, 0, 0), "OH", "OA", "TYR", "A", "233"),
           atom((9, 9, 9), "CB", "C", "LEU", "A", "40")]
    lig = [atom((2.18, 0, 0), "O11", "OA", "LIG", "A", "999"),
           atom((0, 2.20, 0), "O12", "OA", "LIG", "A", "999"),
           atom((40, 40, 40), "C9", "C", "LIG", "A", "999")]

    n = cv.count_clashes(lig, rec)
    pairs = cv.clash_pairs(lig, rec)
    check(len(pairs) == n, f"pair count equals the clash count ({len(pairs)}/{n})")
    check(n == 2, f"both near oxygens are counted ({n})")

    for scale in (0.5, 0.75, 0.9, 1.1):
        check(len(cv.clash_pairs(lig, rec, scale)) ==
              cv.count_clashes(lig, rec, scale),
              f"they still agree at scale {scale}")

    check(pairs == sorted(pairs, key=lambda p: -p["overlap"]),
          "pairs come back worst overlap first")
    worst = pairs[0]
    check(worst["overlap"] > 0, "overlap is positive for a clashing pair")
    check(abs(worst["threshold"] - worst["distance"] - worst["overlap"]) < 1e-9,
          "overlap equals threshold minus distance")


def test_pair_detail_identifies_both_atoms():
    """A count says 'something clashes'; the point of this is to say what."""
    rec = [atom((0, 0, 0), "OH", "OA", "TYR", "A", "233")]
    lig = [atom((2.18, 0, 0), "O11", "OA", "LIG", "A", "999")]
    p = cv.clash_pairs(lig, rec)[0]
    for field, want in (("lig_name", "O11"), ("rec_name", "OH"),
                        ("rec_resname", "TYR"), ("rec_chain", "A"),
                        ("rec_resid", "233")):
        check(p[field] == want, f"{field} is {want!r} (got {p[field]!r})")
    check(abs(p["distance"] - 2.18) < 1e-6,
          f"distance is measured, not rounded away ({p['distance']:.3f})")


def test_hydrogens_are_not_reported_as_clashes():
    rec = [atom((0, 0, 0), "H", "HD", "TYR", "A", "233")]
    lig = [atom((0.5, 0, 0), "H1", "HD", "LIG", "A", "999")]
    check(cv.clash_pairs(lig, rec) == [],
          "an overlapping hydrogen pair is not reported")
    check(cv.clash_pairs([], rec) == [] and cv.clash_pairs(lig, []) == [],
          "empty input returns no pairs rather than raising")


def test_remark_block_names_the_clash():
    rec = [atom((0, 0, 0), "OH", "OA", "TYR", "A", "233")]
    lig = [atom((2.18, 0, 0), "O11", "OA", "LIG", "A", "999")]
    v = cv.validate(lig, rec, clash_max=0, core_mask=None)
    block = db._remark_block("Ligand_A1", -18.78, 0, 20, v, [], (rec, lig))
    text = "".join(block)

    check(all(l.startswith("REMARK") for l in block),
          "every line is a REMARK record")
    check(all(l.endswith("\n") for l in block), "every line is terminated")
    check("Ligand_A1" in text, "the ligand is named")
    check("-18.780" in text, "the energy is recorded")
    check("O11" in text and "TYR" in text and "233" in text and "OH" in text,
          "both sides of the clash are named")
    check("2.18" in text, "the measured distance is present")

    clean = cv.validate([atom((40, 40, 40), "C9", "C", "LIG", "A", "999")],
                        rec, clash_max=0, core_mask=None)
    t2 = "".join(db._remark_block("Ligand_A1", -1.0, 3, 20, clean, [],
                                  (rec, [atom((40, 40, 40), "C9", "C",
                                              "LIG", "A", "999")])))
    check("no clashing heavy-atom pairs" in t2,
          "a clean pose says so explicitly rather than omitting the section")
    check("GA run 4 of 20" in t2, "the rank of the pose kept is recorded")


def test_remark_block_truncates_instead_of_flooding():
    rec = [atom((i * 0.01, 0, 0), "OH", "OA", "TYR", "A", str(i))
           for i in range(60)]
    lig = [atom((0, 0, 0), "O11", "OA", "LIG", "A", "999")]
    v = cv.validate(lig, rec, clash_max=0, core_mask=None)
    block = db._remark_block("L", -1.0, 0, 1, v, [], (rec, lig), max_clashes=10)
    text = "".join(block)
    check(sum(1 for l in block if " -- " in l or l.count(".") >= 3) <= 20,
          "the listing is bounded")
    check("and" in text and "more" in text,
          "truncation is stated rather than silent")
    check(f"{v['clashes']} clashing" in text,
          "the full count is still reported above the truncated list")


def test_header_survives_hydrogen_reconstruction():
    """
    The trap this guards: reconstruct_complex_hydrogens() builds a new file
    from ATOM/HETATM records only. Without the header carry-through it
    returned a complex with every REMARK stripped and no error anywhere.
    """
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "cx.pdb"
        body = [
            pdb_line("ATOM", 1, "N", "ALA", "A", 1, (0.0, 0.0, 0.0), "N"),
            pdb_line("ATOM", 2, "CA", "ALA", "A", 1, (1.458, 0.0, 0.0), "C"),
            pdb_line("ATOM", 3, "C", "ALA", "A", 1, (2.0, 1.4, 0.0), "C"),
            pdb_line("ATOM", 4, "O", "ALA", "A", 1, (1.3, 2.4, 0.0), "O"),
            "TER\n",
            pdb_line("HETATM", 5, "O11", "LIG", "A", 999, (8.0, 0.0, 0.0), "O"),
            "END\n",
        ]
        header = ["REMARK   DockingSuite complex: Ligand_A1\n",
                  "REMARK   1 clashing heavy-atom pair(s)\n",
                  "REMARK     O11  O    TYR A233   OH     2.18\n"]
        p.write_text("".join(header + body))

        rh.reconstruct_complex_hydrogens(
            p, ligand_template=None, ligand_key=("LIG", "A", "999"))
        out = p.read_text()

        for line in header:
            check(line in out, f"kept: {line.strip()[:48]}")
        kept = [l for l in out.splitlines() if l.startswith("REMARK")]
        check(len(kept) == 3, f"exactly the three REMARKs survive ({len(kept)})")

        lines = out.splitlines()
        first_atom = next(i for i, l in enumerate(lines)
                          if l.startswith(("ATOM", "HETATM")))
        check(all(lines[i].startswith("REMARK") for i in range(first_atom)),
              "the header still precedes every atom record")
        check(any(l.startswith("HETATM") and "O11" in l for l in lines),
              "the ligand record is still there")


def test_both_copies_of_the_rewriter_agree():
    """
    reconstruct_hydrogens.py is duplicated into ligand_library_manager/.
    The header fix had to land in both; a one-sided edit is exactly the drift
    test_shared_modules.py exists to catch, asserted here too so this file
    fails for its own reason.
    """
    a = HERE.parent / "reconstruct_hydrogens.py"
    b = HERE.parent.parent / "ligand_library_manager" / "reconstruct_hydrogens.py"
    if not b.exists():
        check(False, f"second copy not found at {b}")
        return
    check(a.read_bytes() == b.read_bytes(),
          "both copies of reconstruct_hydrogens.py are identical")
    check("header" in a.read_text(),
          "the copy under test carries the header-preserving change")


def main():
    print("Complex REMARK header guard")
    for fn in (test_pairs_and_count_cannot_disagree,
               test_pair_detail_identifies_both_atoms,
               test_hydrogens_are_not_reported_as_clashes,
               test_remark_block_names_the_clash,
               test_remark_block_truncates_instead_of_flooding,
               test_header_survives_hydrogen_reconstruction,
               test_both_copies_of_the_rewriter_agree):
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
