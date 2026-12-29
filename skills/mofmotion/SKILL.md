---
name: mofmotion
description: Analyze how a flexible MOF moves between two or more crystal states — which structural units move, by how much, and what that does to pores and local environments. Use for breathing/swelling/gate-opening questions on CIF pairs, comparing activated vs loaded structures, or auditing a CIF before structural analysis.
---

Choose the smallest analysis that answers the question. Use `audit`, `clean`, `bonds`,
`units` or `pores` for a single CIF. For two states use `mofmotion compare a.cif b.cif
--html report.html` or `c = mofmotion.compare(a, b)`. Paths are audited on loading.
Python also accepts pymatgen structures. Chain ordered states with `compare_states`.
Write `html_report(c)` when an evidence report is useful. Install via `pip install mofmotion`.

## Establish the pairing

Use `audit_cif(path).summary()` to resolve composition, cell or site errors before
interpreting motion. Keep input files intact. Check `m = c.motion.match`, the supercell
matrices and expanded structures `m.a`, `m.b`. Report ambiguous assignments as provisional
when `m.reliable` is false (paired heavy framework coverage below 0.95 or margin to a
distinct pairing below 0.05 Å per atom). Treat unmatched atoms as pairing residue and
NaN unit motion as unpaired. Preserve the bonded heavy framework and coordinated solvent.

## Follow the evidence

Lead with the relevant `c.findings` label, triggering values, confidence and audit flags.
Select the supporting fields that distinguish the mechanisms in question.

- For each `u` in `c.motion.units`, identify `c.motion.units_a.units[u.unit]` by kind and
  formula. Give translation, maximum displacement and residual RMSD in Å, mode and angle
  in degrees. Use strain volume, principal values and axes for cell change, nets for slip.
- Use `c.motion.internals.top("torsion", 5, junction=True)` or angle/bond metrics for
  hinges. Check bonds (formed, broken, released, captured) and coordination before/after.
- Compare `c.pores_a`, `c.pores_b` for LCD, PLD, dimension, void, accessible fraction,
  wall exposure and removed free guests. Read `c.events` and `c.gate` for connectivity,
  opening state and involved units. Record probe radius and grid spacing (defaults 1.65
  and 0.2 Å). Resolve near-threshold changes at finer spacing.
- For attribution use `c.attribution.effects` in both directions and the interaction
  term. For motion alone, use `attribute=False` or `--no-attribution`. Describe changes
  between measured states. Reserve pressure, barrier and path claims for direct evidence.
