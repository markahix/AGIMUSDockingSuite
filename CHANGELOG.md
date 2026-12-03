# Changelog

## 1.0 — 2026-12-02

First release in which every stage of the pipeline has been verified against
its own inputs rather than trusted to exit cleanly. All four images move to
`1.0` together and are tagged `latest`.

| image | 1.0 replaces |
|---|---|
| `markahix/ligand-library-manager` | 0.9 |
| `markahix/docking-engine` | 0.10 |
| `markahix/autodock-webui` | 0.7 |
| `markahix/receptor-library-manager` | 0.4 (no code change; version aligned for the release) |

### Why this is 1.0

Every docking result produced before this cycle was invalid, and the reason was
not a scoring problem — it was that the pipeline was building the wrong
molecule and had no check capable of noticing. Bond perception joined atoms on
a flat 2.0 Å cutoff regardless of element, which fused hydrogen bonds and
geminal H···H contacts into the molecular graph; the false bonds closed false
rings; ring bonds are excluded from rotation. Ligand A1 was perceived as having
**3 rotatable bonds when it has 19**, so every run ever performed, conformer
and flex mode alike, sampled a near-rigid ligand.

1.0 is the point at which that class of defect is guarded rather than absent by
luck. The stereochemistry invariant fails a ligand at prep time and flags a
docked pose; bond perception and the torsion driver each carry their own test;
`setup.sh` runs the full suite before the first `docker build`.

### Added

- **Clash and validity REMARK header on every complex PDB.** `CLASH(1 pairs)`
  said a pose was imperfect without saying whether it was one hydroxyl brushing
  a backbone carbonyl or the scaffold driven through a sidechain. Complexes now
  open with the energy, the GA run kept, the validity verdict, and every
  clashing heavy-atom pair — both atom names, residue, distance, threshold and
  overlap, worst first — plus ring piercings and inverted stereocentres.
  `clash_pairs()` and `count_clashes()` share one scan, so the detail cannot
  drift from the count.
- **Per-attempt docking log.** `results/attempts/<ligand>.jsonl` records every
  attempt rather than only the winner, with the pose archived under
  `complexes/attempts/` and RMSD to the previous pose. `results.csv` still
  carries one row per ligand. The results page nests attempts under each
  ligand's best score.
- **Burial engagement** (`burial_engagement`, `receptor_burial_stats`), a pose
  acceptance measure calibrated against the receptor's own interior, for sites
  where core occupancy cannot work. Measured on every pose; enforced only when
  `min_engaged` is set.
- **`tools/audit_complex.py`** — post-docking counterpart to the build gate:
  hydrogen geometry, hydroxyl angles, stereochemistry against the prep-time
  signature, and internal geometry against the source PDB. `--strict` refuses
  to pass a run in which any check did not execute.
- `clear_conformers()`, so a re-prep cannot inherit the previous run's files.

### Fixed

- **Bond perception was element-blind.** Replaced the flat 2.0 Å cutoff with
  Cordero covalent radii at a 15% tolerance, chosen by measuring the library:
  the perceived bond set is identical from 0.08 to 0.40, and at the 3% a
  "principled" choice would suggest, 22 genuine bonds are lost.
- **The torsion driver turned the wrong bond.** The Z-matrix dihedral
  `ggp-gp-p-idx` rotates about `gp-p`, but rotatability was tested on
  `(idx, p)`. On A1, 9 of 17 driven torsions turned a ring bond, tearing rings
  open. Torsions are now keyed on the axis and driven as one delta per bond.
- **Conformers were mirror images of the ligand.** One sign in `_nerf`;
  conformer 1 escaped because it writes the input coordinates, which is why
  spot-checking it always looked right.
- **Chirality centres were too permissive** — sulfamate sulfur, sp2 carbon and
  even hydrogen could be recorded as stereocentres. Now carbon, exactly four
  bonds, at least three heavy neighbours.
- **Cofactors were swept in with the ligand** by splitting on record type, so
  they escaped clash and ring-piercing checks and stamped their residue name on
  reconstructed ligand hydrogens. The ligand is now identified explicitly.
- **Hydrogen reconstruction discarded non-atom records**, which would have
  deleted the new REMARK header silently. Header records are carried through.
- **`results.csv` and the complex on disk could describe different poses** when
  a re-run scored worse. The archived complex is restored with the row.
- Ligand hydroxyl H–O–C came out 180°; queue elapsed time inflated by ~5 h;
  three prep-submit buttons on the receptor page did three different things.

Full detail for each: `claude/HISTORY-fixes.md` in the project.

### Known limitations

- **Conformer-mode search does not converge on large flexible ligands.** Four
  replicate runs of identical inputs land 6.5–11.2 Å apart in ligand RMSD, with
  a score spread up to 4.8 kcal/mol. This is a sampling limit, not a scoring
  one, and it is what anchor-and-grow is intended to address.
- **Core occupancy is the wrong acceptance gate on a surface groove.** Measured
  poses reach 3–16% against a 30% default. The threshold is demanding rather
  than unreachable — the core is a 5.2 × 9.8 × 13.5 Å channel, not a compact
  pocket.
- **The clash metric does not distinguish polar contacts.** Every clash
  observed in the A1 replicate series is a single O···O pair 0.02–0.10 Å inside
  the cutoff, between atoms that can hydrogen-bond.
- Conformers are written `TORSDOF 0`, so scores carry no torsional penalty.
  Harmless when ranking poses of one ligand; biases cross-ligand screens toward
  flexible ligands.
- Reorientation is computed but never applied, and the core mask is stored in
  the oriented frame. Inert for every receptor prepped so far, because all have
  declined reorientation.
- `core_mask["shape"]` is stored `(nz, ny, nx)`. Decoding it in the natural
  order produces a plausible but wrong mask.
