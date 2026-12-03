#!/usr/bin/env python3
"""
Guard: the burial engagement term.

core_occupancy asks whether a pose sits inside a measured enclosed volume.
That is the wrong question for a surface groove: on Heparanase the measured
core is ~55 A^3 and lies ~5.5 A from where the ligand actually binds, so a
62-heavy-atom ligand reported 3-8% occupancy against a 30% threshold that
would have needed ~360 A^3 of core. Unsatisfiable by a factor of six, and
measured against a void that is not the site.

burial_engagement instead counts contacts and calibrates them against the
receptor's own atoms, so it needs no mask, no seed and no per-site tuning.
These tests pin down the three properties the pipeline relies on:

  1. it separates a buried pose from a solvent-exposed one;
  2. the cell-list implementation equals brute force exactly;
  3. supplying a cached receptor cut changes nothing but the runtime;

plus the contract that adding the term cannot alter an existing verdict
until a caller sets min_engaged.

Run: python3 -I test_burial.py   (numpy only)
"""

import math
import sys
import importlib.util
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
spec = importlib.util.spec_from_file_location("complex_validity",
                                              HERE.parent / "complex_validity.py")
cv = importlib.util.module_from_spec(spec)
sys.modules["complex_validity"] = cv
spec.loader.exec_module(cv)

FAILURES = []


def check(cond, msg):
    print(f"  {'PASS' if cond else 'FAIL'}  {msg}")
    if not cond:
        FAILURES.append(msg)


def atom(xyz, elem="C", name="C", resname="ALA", resid="1"):
    return {"xyz": np.asarray(xyz, dtype=float), "ad4": elem, "elem": elem,
            "name": name, "resname": resname, "resid": resid,
            "is_h": elem == "H"}


def ball(n_shell=9, spacing=2.4):
    """A solid cube of atoms standing in for a protein, centred on the origin."""
    rng = range(-n_shell // 2, n_shell // 2 + 1)
    return [atom((i * spacing, j * spacing, k * spacing))
            for i in rng for j in rng for k in rng]


def cluster(centre, n=8, spread=1.5, resname="LIG"):
    rng = np.random.default_rng(7)
    return [atom(np.asarray(centre, float) + rng.normal(scale=spread, size=3),
                 name=f"C{i}", resname=resname, resid="999")
            for i in range(n)]


def brute_counts(L, R, radius):
    r2 = radius * radius
    return np.array([int((((R - q) ** 2).sum(axis=1) < r2).sum()) for q in L])


def test_buried_and_exposed_are_separated():
    rec = ball()
    span = max(abs(a["xyz"]).max() for a in rec)
    buried = cluster((0.0, 0.0, 0.0))
    exposed = cluster((span + 40.0, 0.0, 0.0))
    b = cv.burial_engagement(buried, rec)
    e = cv.burial_engagement(exposed, rec)
    check(b["engaged_fraction"] > 0.9,
          f"a pose at the centre is engaged ({b['engaged_fraction']:.2f})")
    check(e["engaged_fraction"] == 0.0,
          f"a pose far out in solvent is not ({e['engaged_fraction']:.2f})")
    check(b["ligand_median"] > e["ligand_median"],
          f"buried has more contacts ({b['ligand_median']:.0f} vs "
          f"{e['ligand_median']:.0f})")


def test_cell_list_equals_brute_force():
    rec = ball()
    lig = cluster((1.0, -1.0, 0.5))
    R = np.array([a["xyz"] for a in rec])
    L = np.array([a["xyz"] for a in lig])
    want = np.median(brute_counts(L, R, cv._BURIAL_RADIUS))
    got = cv.burial_engagement(lig, rec)["ligand_median"]
    check(want == got, f"cell list matches brute force ({got:.0f} vs {want:.0f})")


def test_cell_list_handles_atoms_outside_the_receptor_box():
    """A ligand beyond the grid extent must not index out of bounds."""
    rec = ball()
    for offset in ((100.0, 0, 0), (-100.0, 0, 0), (0, 0, 250.0)):
        lig = cluster(offset, n=4)
        b = cv.burial_engagement(lig, rec)
        check(b["engaged_fraction"] == 0.0,
              f"ligand at {offset} is handled and scores 0")


def test_cached_receptor_cut_changes_nothing():
    rec = ball()
    lig = cluster((0.5, 0.5, 0.5))
    full = cv.burial_engagement(lig, rec)
    cut = cv.receptor_burial_cut(rec)
    cached = cv.burial_engagement(lig, rec, receptor_cut=cut)
    check(cut == full["receptor_cut"],
          f"receptor_burial_cut agrees with the inline cut ({cut:.0f})")
    check(cached["engaged_fraction"] == full["engaged_fraction"],
          "engaged fraction is identical with a cached cut")


def test_reported_median_is_never_a_junk_number():
    """
    receptor_median used to come back nan whenever a cut was supplied, which
    reads as a measurement that failed rather than one that was never taken.
    A bare cut carries no median, so the honest answer is None; the stats
    mapping carries one, so the honest answer is the number.
    """
    rec = ball()
    lig = cluster((0.5, 0.5, 0.5))
    full = cv.burial_engagement(lig, rec)

    bare = cv.burial_engagement(lig, rec,
                                receptor_cut=cv.receptor_burial_cut(rec))
    check(bare["receptor_median"] is None,
          "a bare cut reports receptor_median None, not nan")

    stats = cv.receptor_burial_stats(rec)
    check(stats["receptor_cut"] == full["receptor_cut"],
          f"stats cut matches the inline cut ({stats['receptor_cut']:.0f})")
    check(stats["receptor_median"] == full["receptor_median"],
          f"stats median matches the inline median "
          f"({stats['receptor_median']:.0f})")

    cached = cv.burial_engagement(lig, rec, receptor_cut=stats)
    check(cached["receptor_median"] == full["receptor_median"],
          "a cached stats mapping reports the real median")
    check(cached["engaged_fraction"] == full["engaged_fraction"],
          "and gives the same engaged fraction as the uncached call")

    for label, d in (("uncached", full), ("bare cut", bare),
                     ("cached stats", cached)):
        m = d["receptor_median"]
        check(m is None or m == m,     # nan is the only value unequal to itself
              f"{label} does not report nan for receptor_median")


def test_validate_accepts_cached_stats():
    """validate() must take the stats mapping, not only a bare float."""
    rec = ball()
    lig = cluster((0.5, 0.5, 0.5))
    stats = cv.receptor_burial_stats(rec)
    plain = cv.validate(lig, rec, core_mask=None)
    cached = cv.validate(lig, rec, core_mask=None, receptor_cut=stats)
    check(cached["engaged_fraction"] == plain["engaged_fraction"],
          "validate gives the same engaged fraction with cached stats")
    check(cached["burial"]["receptor_median"] ==
          plain["burial"]["receptor_median"],
          "and still reports the receptor median")


def test_scale_invariance():
    """
    Calibrating against the receptor means a bigger protein alone must not
    change the verdict for an equivalently buried pose.
    """
    small = cv.burial_engagement(cluster((0, 0, 0)), ball(n_shell=7))
    large = cv.burial_engagement(cluster((0, 0, 0)), ball(n_shell=13))
    check(small["engaged_fraction"] > 0.9 and large["engaged_fraction"] > 0.9,
          f"both score engaged ({small['engaged_fraction']:.2f}, "
          f"{large['engaged_fraction']:.2f}) despite different receptor sizes")


def test_empty_inputs_do_not_raise():
    rec = ball()
    check(cv.burial_engagement([], rec)["engaged_fraction"] == 0.0,
          "an empty ligand returns 0 rather than raising")
    check(cv.burial_engagement(cluster((0, 0, 0)), [])["engaged_fraction"] == 0.0,
          "an empty receptor returns 0 rather than raising")
    check(cv.receptor_burial_cut([]) == 0.0, "an empty receptor has cut 0")


def test_hydrogens_are_ignored():
    rec = ball()
    lig = cluster((0.0, 0.0, 0.0))
    noisy = lig + [atom((80.0, 0, 0), elem="H", name="H1", resname="LIG")]
    check(cv.burial_engagement(lig, rec)["engaged_fraction"] ==
          cv.burial_engagement(noisy, rec)["engaged_fraction"],
          "a stray hydrogen does not change the engaged fraction")


def test_term_is_opt_in():
    """Adding burial must not alter any verdict until min_engaged is set."""
    rec = ball()
    exposed = cluster((60.0, 0.0, 0.0))        # engaged fraction 0
    v = cv.validate(exposed, rec, core_mask=None)
    check(v["engaged_ok"] is True,
          "engaged_ok is True when min_engaged is unset, however exposed")
    check(v["valid"] is True,
          "an otherwise-clean pose stays valid when min_engaged is unset")
    strict = cv.validate(exposed, rec, core_mask=None, min_engaged=0.5)
    check(strict["engaged_ok"] is False and strict["valid"] is False,
          "setting min_engaged does reject it")
    check("engaged_fraction" in v and "burial" in v,
          "burial is reported even when not enforced")


def main():
    print("Burial engagement guard")
    for fn in (test_buried_and_exposed_are_separated,
               test_cell_list_equals_brute_force,
               test_cell_list_handles_atoms_outside_the_receptor_box,
               test_cached_receptor_cut_changes_nothing,
               test_reported_median_is_never_a_junk_number,
               test_validate_accepts_cached_stats,
               test_scale_invariance,
               test_empty_inputs_do_not_raise,
               test_hydrogens_are_ignored,
               test_term_is_opt_in):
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
