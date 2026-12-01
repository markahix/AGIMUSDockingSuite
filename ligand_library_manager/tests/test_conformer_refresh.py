#!/usr/bin/env python3
"""
Guard: a re-prep must not inherit conformers from the run before it.

prep_ligand.generate_conformers only mkdir()s the conformers directory and
writes conf_0001.. over whatever is already there; prune_conformers then globs
conf_*.pdbqt to choose a diverse subset. Without an explicit clear, a re-prep
that produces fewer conformers than the previous run leaves the tail of the old
set on disk and the pruner can keep those stale files -- mixing geometries from
two different code versions in one library entry.
"""

import os
import sys
import tempfile
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODULE = HERE.parent / "prep_ligand.py"

sys.path.insert(0, str(HERE.parent))   # prep_ligand imports library_state

spec = importlib.util.spec_from_file_location("prep_ligand", MODULE)
prep_ligand = importlib.util.module_from_spec(spec)
sys.modules["prep_ligand"] = prep_ligand
spec.loader.exec_module(prep_ligand)

clear_conformers = prep_ligand.clear_conformers

FAILURES = []


def check(cond, msg):
    if cond:
        print(f"  PASS  {msg}")
    else:
        print(f"  FAIL  {msg}")
        FAILURES.append(msg)


def make(conf_dir, n):
    """Create conf_0001..conf_000n.pdbqt with identifiable content."""
    conf_dir.mkdir(parents=True, exist_ok=True)
    for i in range(1, n + 1):
        (conf_dir / f"conf_{i:04d}.pdbqt").write_text(f"stale conformer {i}\n")


def test_removes_all_conformers():
    with tempfile.TemporaryDirectory() as td:
        cd = Path(td) / "conformers"
        make(cd, 100)
        failures = clear_conformers(cd)
        left = sorted(cd.glob("conf_*.pdbqt"))
        check(failures == [], "no failures reported on a clean removal")
        check(left == [], f"all 100 stale conformers removed (found {len(left)})")
        check(cd.is_dir(), "the conformers directory itself survives")


def test_shrinking_reprep_leaves_no_tail():
    """The real scenario: old run wrote 100, new run writes 40."""
    with tempfile.TemporaryDirectory() as td:
        cd = Path(td) / "conformers"
        make(cd, 100)
        clear_conformers(cd)
        for i in range(1, 41):
            (cd / f"conf_{i:04d}.pdbqt").write_text(f"fresh conformer {i}\n")
        left = sorted(p.name for p in cd.glob("conf_*.pdbqt"))
        stale = [p for p in cd.glob("conf_*.pdbqt")
                 if "stale" in p.read_text()]
        check(len(left) == 40, f"exactly the 40 fresh conformers remain (got {len(left)})")
        check(stale == [], f"no stale conformer survived (found {len(stale)})")
        check("conf_0041.pdbqt" not in left, "the old tail conf_0041 is gone")


def test_leaves_other_files_alone():
    with tempfile.TemporaryDirectory() as td:
        cd = Path(td) / "conformers"
        make(cd, 3)
        (cd / "notes.txt").write_text("keep me\n")
        (cd / "conformers.json").write_text("{}\n")
        clear_conformers(cd)
        names = sorted(p.name for p in cd.iterdir())
        check(names == ["conformers.json", "notes.txt"],
              f"non-conformer files untouched (left {names})")


def test_missing_directory_is_not_an_error():
    with tempfile.TemporaryDirectory() as td:
        cd = Path(td) / "never_existed"
        failures = clear_conformers(cd)
        check(failures == [], "absent directory returns no failures")
        check(not cd.exists(), "absent directory is not created")


def test_unremovable_file_is_reported_not_raised():
    """A read-only directory makes unlink fail; the helper must report, not raise."""
    if os.geteuid() == 0:
        print("  SKIP  running as root — permission check not meaningful")
        return
    with tempfile.TemporaryDirectory() as td:
        cd = Path(td) / "conformers"
        make(cd, 2)
        os.chmod(cd, 0o500)          # r-x: can list, cannot unlink
        try:
            failures = clear_conformers(cd)
            names = sorted(n for n, _ in failures)
            check(names == ["conf_0001.pdbqt", "conf_0002.pdbqt"],
                  f"both unremovable files reported (got {names})")
            check(all(isinstance(e, str) and e for _, e in failures),
                  "each failure carries an error message")
        finally:
            os.chmod(cd, 0o700)


def test_process_ligand_calls_the_helper():
    """
    The helper is only useful if the prep flow actually calls it, and it must
    be called before generate_conformers rather than after.
    """
    import inspect
    src = inspect.getsource(prep_ligand.process_ligand)
    check("clear_conformers(" in src,
          "process_ligand calls clear_conformers")
    i_clear = src.find("clear_conformers(")
    i_gen   = src.find("generate_conformers(")
    check(i_clear != -1 and i_gen != -1 and i_clear < i_gen,
          "the clear happens before generate_conformers")


def main():
    print("Conformer refresh guard")
    for fn in (test_removes_all_conformers,
               test_shrinking_reprep_leaves_no_tail,
               test_leaves_other_files_alone,
               test_missing_directory_is_not_an_error,
               test_unremovable_file_is_reported_not_raised,
               test_process_ligand_calls_the_helper):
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
