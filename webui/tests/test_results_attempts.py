#!/usr/bin/env python3
"""
Guard: nested docking attempts on the results page.

AutoDock-GPU seeds its GA from the clock, so re-docking identical inputs gives
different scores. dock_batch used to keep only the better score and discard the
rest, which made replicates useless -- the spread is the measurement. Attempts
are now appended to results/attempts/<ligand>.jsonl, results.csv still holds
one best row per ligand, and the results page nests the runs beneath it.

These tests pin down the reader and the template:

  1. attempts are parsed, ordered newest first, and summarised (spread, best);
  2. a receptor with no attempt log renders exactly as before;
  3. a torn or malformed line does not destroy the rest of the history;
  4. the template renders the nested rows and the column counts line up.

Run: python3 -I test_results_attempts.py   (jinja2 + stdlib)
"""

import json
import sys
import tempfile
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
spec = importlib.util.spec_from_file_location("state_reader",
                                              HERE.parent / "state_reader.py")
sr = importlib.util.module_from_spec(spec)
sys.modules["state_reader"] = sr
spec.loader.exec_module(sr)

FAILURES = []


def check(cond, msg):
    print(f"  {'PASS' if cond else 'FAIL'}  {msg}")
    if not cond:
        FAILURES.append(msg)


CSV_HEADER = ("name,formula,smiles,score,status,validation,complex,"
              "n_receptor_models,n_ligand_conformers,docked_at\n")


def build(tmp, rows, attempts=None, raw_lines=None):
    """Lay out a receptor results tree and return its directory."""
    rec = Path(tmp) / "Receptor_X"
    (rec / "results" / "attempts").mkdir(parents=True)
    with open(rec / "results" / "results.csv", "w") as f:
        f.write(CSV_HEADER)
        for r in rows:
            f.write(",".join(str(r.get(k, "")) for k in
                             ("name", "formula", "smiles", "score", "status",
                              "validation", "complex", "n_receptor_models",
                              "n_ligand_conformers", "docked_at")) + "\n")
    for name, recs in (attempts or {}).items():
        with open(rec / "results" / "attempts" / f"{name}.jsonl", "w") as f:
            for a in recs:
                f.write(json.dumps(a) + "\n")
    for name, lines in (raw_lines or {}).items():
        with open(rec / "results" / "attempts" / f"{name}.jsonl", "a") as f:
            f.write(lines)
    return rec


def attempt(score, when, rmsd=None, validation="OK", host="adenosine"):
    return {"name": "Ligand_A1", "score": str(score), "status": "OK",
            "validation": validation, "attempted_at": when,
            "n_receptor_models": "1", "n_ligand_conformers": "98",
            "complex": "/tmp/x.pdb", "host": host, "image": "",
            "rmsd_to_previous": rmsd}


def test_attempts_are_read_and_summarised():
    with tempfile.TemporaryDirectory() as tmp:
        rec = build(tmp,
                    [{"name": "Ligand_A1", "score": "-17.380",
                      "validation": "OK", "docked_at": "2026-12-01T20:45:32"}],
                    {"Ligand_A1": [attempt(-17.320, "2026-12-01T19:45:16"),
                                   attempt(-17.380, "2026-12-01T20:45:32", 4.37),
                                   attempt(-16.900, "2026-12-01T21:45:10", 2.10)]})
        rows = sr.get_receptor_results(rec)
        r = rows[0]
        check(r["n_attempts"] == 3, f"all three attempts read ({r['n_attempts']})")
        check(r["attempts"][0]["attempted_at"].startswith("2026-12-01T21"),
              "attempts are newest first")
        check(r["score_best"] == -17.38, f"best is the lowest ({r['score_best']})")
        check(r["score_worst"] == -16.9, f"worst is the highest ({r['score_worst']})")
        check(abs(r["score_spread"] - 0.48) < 1e-9,
              f"spread is worst minus best ({r['score_spread']})")


def test_no_attempt_log_renders_as_before():
    with tempfile.TemporaryDirectory() as tmp:
        rec = build(tmp, [{"name": "Ligand_B2", "score": "-9.100",
                           "validation": "OK", "docked_at": "2026-11-10T00:00:00"}])
        rows = sr.get_receptor_results(rec)
        r = rows[0]
        check(r["n_attempts"] == 0, "a receptor with no log reports 0 attempts")
        check(r["attempts"] == [], "attempts is an empty list, not missing")
        check(r["score_spread"] is None, "no spread is reported for no attempts")
        check(r["score"] == "-9.100", "the CSV row is untouched")


def test_single_attempt_has_no_spread():
    with tempfile.TemporaryDirectory() as tmp:
        rec = build(tmp, [{"name": "Ligand_A1", "score": "-17.380"}],
                    {"Ligand_A1": [attempt(-17.380, "2026-12-01T20:45:32")]})
        r = sr.get_receptor_results(rec)[0]
        check(r["n_attempts"] == 1, "one attempt is recorded")
        check(r["score_spread"] is None, "a single run has no spread")


def test_malformed_line_does_not_lose_the_history():
    with tempfile.TemporaryDirectory() as tmp:
        rec = build(tmp, [{"name": "Ligand_A1", "score": "-17.380"}],
                    {"Ligand_A1": [attempt(-17.320, "2026-12-01T19:45:16"),
                                   attempt(-17.380, "2026-12-01T20:45:32")]},
                    {"Ligand_A1": '{"name": "Ligand_A1", "score": "-17.0"\n'})
        r = sr.get_receptor_results(rec)[0]
        check(r["n_attempts"] == 2,
              f"the two good records survive a torn tail ({r['n_attempts']})")


def test_unscored_attempt_is_tolerated():
    with tempfile.TemporaryDirectory() as tmp:
        bad = attempt("", "2026-12-01T22:00:00", validation="no_complex")
        rec = build(tmp, [{"name": "Ligand_A1", "score": "-17.380"}],
                    {"Ligand_A1": [attempt(-17.380, "2026-12-01T20:45:32"), bad]})
        r = sr.get_receptor_results(rec)[0]
        check(r["n_attempts"] == 2, "a failed attempt is still recorded")
        check(r["score_best"] == -17.38,
              f"an unscored attempt does not corrupt the summary ({r['score_best']})")


def test_template_renders_nested_rows():
    from jinja2 import Environment, FileSystemLoader
    tpl_dir = HERE.parent / "templates"
    env = Environment(loader=FileSystemLoader(str(tpl_dir)))
    src = (tpl_dir / "results.html").read_text()
    # render the content block alone, without the site chrome
    body = src.split("{% block content %}", 1)[1].split("{% endblock %}", 1)[0]
    rows = [{"name": "Ligand_A1", "score": "-17.380", "validation": "OK",
             "complex": "/tmp/c.pdb", "n_receptor_models": "1",
             "n_ligand_conformers": "98", "docked_at": "2026-12-01T20:45:32",
             "n_attempts": 3, "score_spread": 0.48, "score_best": -17.38,
             "score_worst": -16.9,
             "attempts": [attempt(-16.900, "2026-12-01T21:45:10", 2.10),
                          attempt(-17.380, "2026-12-01T20:45:32", 4.37),
                          attempt(-17.320, "2026-12-01T19:45:16")]}]
    html = env.from_string(body).render(receptor_name="Receptor_X", results=rows)
    check("attempt-block" in html, "the nested block is emitted")
    check("attempt-toggle" in html, "the expander button is emitted")
    check("-16.900" in html and "-17.320" in html,
          "every attempt's score appears, not just the best")
    check("4.37" in html, "the pose RMSD is shown")
    check(html.count("badge-green") >= 1, "the winning run is marked best")

    # the sub-row must span the full header, or the table shears
    headers = body.split("<thead>")[1].split("</thead>")[0].count("<th")
    span = int(html.split('colspan="')[1].split('"')[0])
    check(span == headers,
          f"colspan {span} matches the {headers} header columns")


def test_template_omits_block_for_single_run():
    from jinja2 import Environment, FileSystemLoader
    tpl_dir = HERE.parent / "templates"
    env = Environment(loader=FileSystemLoader(str(tpl_dir)))
    src = (tpl_dir / "results.html").read_text()
    body = src.split("{% block content %}", 1)[1].split("{% endblock %}", 1)[0]
    rows = [{"name": "Ligand_A1", "score": "-17.380", "validation": "OK",
             "complex": "", "n_receptor_models": "1", "n_ligand_conformers": "98",
             "docked_at": "2026-12-01T20:45:32", "n_attempts": 1,
             "score_spread": None, "attempts": [attempt(-17.380, "2026-12-01T20:45:32")]}]
    html = env.from_string(body).render(receptor_name="Receptor_X", results=rows)
    check("attempt-block" not in html,
          "no expander is rendered when there is only one run")


def main():
    print("Results attempts guard")
    for fn in (test_attempts_are_read_and_summarised,
               test_no_attempt_log_renders_as_before,
               test_single_attempt_has_no_spread,
               test_malformed_line_does_not_lose_the_history,
               test_unscored_attempt_is_tolerated,
               test_template_renders_nested_rows,
               test_template_omits_block_for_single_run):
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
