#!/usr/bin/env python3
"""
Guard: the per-ligand docking attempt log.

dock_batch used to resolve a re-dock with "keep the better score": the losing
row was dropped and never recorded anywhere, while build_complex had already
overwritten complexes/complex_<ligand>.pdb with the new pose. Two consequences,
both bad. Replicates became impossible -- AutoDock-GPU seeds its GA from the
clock, so the spread across runs *is* the measurement, and only the best was
kept. And results.csv ended up describing a pose that was no longer on disk.

Now every attempt is appended to results/attempts/<ligand>.jsonl, every pose is
kept under complexes/attempts/, and when an earlier attempt wins its complex is
restored so the CSV row and the file agree.

Run: python3 -I test_attempt_log.py   (numpy + stdlib)
"""

import json
import sys
import inspect
import tempfile
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
spec = importlib.util.spec_from_file_location("dock_batch",
                                              HERE.parent / "dock_batch.py")
db = importlib.util.module_from_spec(spec)
sys.modules["dock_batch"] = db
spec.loader.exec_module(db)

FAILURES = []


def check(cond, msg):
    print(f"  {'PASS' if cond else 'FAIL'}  {msg}")
    if not cond:
        FAILURES.append(msg)


def write_complex(path, lig_xyz, resname="LIG"):
    """A complex with one receptor residue and a ligand at chain A / 999."""
    lines = [f"ATOM      1  CA  ALA A   1    "
             f"{10.0:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00           C"]
    for i, (x, y, z) in enumerate(lig_xyz, start=2):
        lines.append(f"HETATM{i:>5}  C{i-1:<2} {resname} A 999    "
                     f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C")
    Path(path).write_text("\n".join(lines) + "\nEND\n")


def results_tree(tmp):
    d = Path(tmp) / "results"
    (d / "complexes").mkdir(parents=True)
    return d


def row(score, name="Ligand_A1", validation="OK"):
    return {"name": name, "score": score, "status": "OK",
            "validation": validation, "n_receptor_models": 1,
            "n_ligand_conformers": 98,
            "docked_at": "2026-12-01T20:45:32"}


def test_pose_rmsd_measures_displacement():
    with tempfile.TemporaryDirectory() as tmp:
        a = Path(tmp) / "a.pdb"
        b = Path(tmp) / "b.pdb"
        write_complex(a, [(0, 0, 0), (1, 0, 0), (2, 0, 0)])
        write_complex(b, [(0, 0, 0), (1, 0, 0), (2, 0, 0)])
        check(db.pose_rmsd(a, b) == 0.0, "identical poses give RMSD 0")
        write_complex(b, [(3, 0, 0), (4, 0, 0), (5, 0, 0)])
        check(db.pose_rmsd(a, b) == 3.0,
              f"a uniform 3 A shift gives RMSD 3 ({db.pose_rmsd(a, b)})")
        check(db.pose_rmsd(a, Path(tmp) / "missing.pdb") is None,
              "a missing file gives None rather than raising")


def test_ligand_is_found_by_chain_and_resseq_not_name():
    """build_complex derives the residue name from the ligand, so it varies."""
    with tempfile.TemporaryDirectory() as tmp:
        a = Path(tmp) / "a.pdb"
        b = Path(tmp) / "b.pdb"
        write_complex(a, [(0, 0, 0), (1, 0, 0)], resname="LIG")
        write_complex(b, [(0, 0, 0), (1, 0, 0)], resname="DS9")
        check(db.pose_rmsd(a, b) == 0.0,
              "poses match across different ligand residue names")


def test_every_attempt_is_recorded():
    with tempfile.TemporaryDirectory() as tmp:
        d = results_tree(tmp)
        live = d / "complexes" / "complex_Ligand_A1.pdb"
        write_complex(live, [(0, 0, 0), (1, 0, 0)])
        db.record_attempt(d, row("-17.320"), None)
        write_complex(live, [(2, 0, 0), (3, 0, 0)])
        db.record_attempt(d, row("-17.380"), None)
        got = db.load_attempts(d, "Ligand_A1")
        check(len(got) == 2, f"both attempts are in the log ({len(got)})")
        check([a["score"] for a in got] == ["-17.320", "-17.380"],
              "the log keeps the losing score too, in order")
        poses = sorted((d / "complexes" / "attempts").glob("complex_Ligand_A1_*.pdb"))
        check(len(poses) == 2, f"both poses are kept ({len(poses)})")


def test_rmsd_to_previous_is_recorded():
    with tempfile.TemporaryDirectory() as tmp:
        d = results_tree(tmp)
        live = d / "complexes" / "complex_Ligand_A1.pdb"
        write_complex(live, [(0, 0, 0), (1, 0, 0)])
        prev = db.archive_result(d, "Ligand_A1")
        check(prev is not None and Path(prev).exists(),
              "archive_result returns the path it archived")
        write_complex(live, [(5, 0, 0), (6, 0, 0)])
        rec = db.record_attempt(d, row("-16.900"), prev)
        check(rec["rmsd_to_previous"] == 5.0,
              f"displacement from the previous pose is recorded "
              f"({rec['rmsd_to_previous']})")


def test_first_attempt_has_no_previous():
    with tempfile.TemporaryDirectory() as tmp:
        d = results_tree(tmp)
        write_complex(d / "complexes" / "complex_Ligand_A1.pdb", [(0, 0, 0)])
        rec = db.record_attempt(d, row("-17.000"), None)
        check(rec["rmsd_to_previous"] is None,
              "a first attempt reports no displacement")


def test_archive_returns_none_when_nothing_to_archive():
    with tempfile.TemporaryDirectory() as tmp:
        d = results_tree(tmp)
        check(db.archive_result(d, "Ligand_Absent") is None,
              "archiving a ligand with no complex returns None")


def test_malformed_line_is_skipped():
    with tempfile.TemporaryDirectory() as tmp:
        d = results_tree(tmp)
        write_complex(d / "complexes" / "complex_Ligand_A1.pdb", [(0, 0, 0)])
        db.record_attempt(d, row("-17.000"), None)
        with open(d / "attempts" / "Ligand_A1.jsonl", "a") as f:
            f.write('{"name": "Ligand_A1", "score"\n')
        check(len(db.load_attempts(d, "Ligand_A1")) == 1,
              "a torn tail does not lose the good records")


def test_main_restores_the_complex_when_an_earlier_run_wins():
    """
    The CSV/complex mismatch is the defect this must not regress. Checked at
    source level because exercising it for real needs a GPU and a full tree.
    """
    src = inspect.getsource(db.main)
    check("record_attempt(" in src, "main records every attempt")
    i_rec = src.find("record_attempt(")
    i_keep = src.find("was better")
    check(i_rec != -1 and i_keep != -1 and i_rec < i_keep,
          "the attempt is recorded before the keep-better-score decision")
    tail = src[i_keep:]
    check("shutil.copy2(previous_complex" in tail,
          "the previous complex is restored when the earlier score wins")
    check("different poses" in tail,
          "a warning is printed if there is no archived complex to restore")


def test_provenance_names_the_machine_and_the_image():
    """
    host used to be socket.gethostname(), which inside the container is the
    container ID -- it named no machine, and the shared queue makes "which
    host, on which image" the question these two fields exist to answer.
    image read an environment variable the runner never set, so it was
    always "". Both now come from the runner's environment.
    """
    import os
    with tempfile.TemporaryDirectory() as tmp:
        d = results_tree(tmp)
        live = d / "complexes" / "complex_Ligand_A1.pdb"
        write_complex(live, [(0, 0, 0), (1, 0, 0)])

        keep = {k: os.environ.get(k)
                for k in ("AUTODOCK_HOST", "AUTODOCK_DOCKING_IMAGE")}
        try:
            os.environ["AUTODOCK_HOST"] = "Agimus"
            os.environ["AUTODOCK_DOCKING_IMAGE"] = "markahix/docking-engine:0.10"
            rec = db.record_attempt(d, row("-17.320"), None)
            check(rec["host"] == "Agimus",
                  f"host is the machine the runner named ({rec['host']})")
            check(rec["image"] == "markahix/docking-engine:0.10",
                  f"image is the tag that ran ({rec['image']})")

            # Run directly on a host, outside the runner: gethostname() is
            # then the right answer, so the fallback must still produce one.
            del os.environ["AUTODOCK_HOST"]
            bare = db._attempt_host()
            check(bool(bare), f"falls back to the real hostname ({bare})")

            # An empty variable is as useless as an unset one.
            os.environ["AUTODOCK_HOST"] = ""
            check(db._attempt_host() == bare,
                  "an empty AUTODOCK_HOST falls back rather than recording ''")
        finally:
            for k, v in keep.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


def test_runner_passes_provenance_into_the_container():
    """
    The two fields are only as good as the runner that supplies them, and
    that is a shell script no python test imports. Check the source.
    """
    runner = HERE.parent.parent / "systemd" / "job_runner.sh"
    if not runner.exists():
        check(False, f"runner script not found at {runner}")
        return
    src = runner.read_text()
    i = src.find("dock_batch.py")
    check(i > 0, "the runner invokes dock_batch.py")
    launch = src[max(0, i - 1200):i]
    check("-e AUTODOCK_HOST=" in launch,
          "the dock container is given AUTODOCK_HOST")
    check("-e AUTODOCK_DOCKING_IMAGE=" in launch,
          "the dock container is given AUTODOCK_DOCKING_IMAGE")
    check('AUTODOCK_DOCKING_IMAGE="$DOCKING_IMAGE"' in launch,
          "the image passed in is the tag the runner actually launches")


def main():
    print("Attempt log guard")
    for fn in (test_pose_rmsd_measures_displacement,
               test_ligand_is_found_by_chain_and_resseq_not_name,
               test_every_attempt_is_recorded,
               test_rmsd_to_previous_is_recorded,
               test_first_attempt_has_no_previous,
               test_archive_returns_none_when_nothing_to_archive,
               test_malformed_line_is_skipped,
               test_main_restores_the_complex_when_an_earlier_run_wins,
               test_provenance_names_the_machine_and_the_image,
               test_runner_passes_provenance_into_the_container):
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
