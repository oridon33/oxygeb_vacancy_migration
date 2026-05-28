---
name: neb-agent
description: Build and manage oxygen-vacancy NEB campaigns for VASP from a POSCAR and defect relaxation outputs. Use when Codex must generate oxygen hopping pairs, create hop_* folders, build NEB images, fix close-contact overlaps, submit Slurm jobs with sbatch, and monitor or auto-resubmit incomplete hops.
---

# NEB Agent

Use this skill to run a repeatable NEB workflow for oxygen migration in rocksalt-like structures.

## Inputs

Require these files in a base directory:
- `POSCAR`
- `INCAR`, `KPOINTS`, `POTCAR`
- `vasp_cpu` (Slurm script)
- `nebmake.pl`, `nebresults.pl`

Require a defect directory with relaxed atom-vacancy states:
- `<defect_dir>/atomN/relax/CONTCAR`
- `<defect_dir>/atomN/relax/OUTCAR`

## Primary Script

Use `scripts/neb_agent.py` as the source of truth. Prefer running it directly instead of re-implementing steps.

Example command:
```bash
python3 scripts/neb_agent.py \
  --base-dir /path/to/NEB2 \
  --defect-dir /path/to/defect \
  --neighbors 6 \
  --num-images 3 \
  --overlap-threshold 1.0 \
  --check-sec 120 \
  --max-resubmit 5
```

For setup-only workflows, skip submission:
```bash
python3 scripts/neb_agent.py --base-dir /path/to/NEB2 --defect-dir /path/to/defect --no-submit
```

## Workflow

1. Generate `oxygen_migration_hopping.csv` from oxygen nearest-neighbor hops in `POSCAR`.
2. Build `hop_*` folders by pairing defect relaxations (`atomi`/`atomj`) for each hop.
3. Copy common NEB inputs into each hop directory.
4. Create image directories (`00..N+1`), interpolate images, and reorder final-state atoms by Hungarian matching.
5. Run overlap correction for close contacts in each image.
6. Optionally submit `sbatch vasp_cpu` for every hop and monitor convergence.
7. Auto-resubmit failed/incomplete hops until `--max-resubmit` is reached.

## Convergence Rule

Treat a hop as converged only when every image OUTCAR (`00` through final) contains:
- `reached required accuracy`

## Slurm and Safety Guidance

- Use modest resource requests in `vasp_cpu` unless the user requests otherwise.
- Confirm paths before deleting or recreating hop roots. The script rebuilds `hop_root` from CSV.
- Do not modify shared software/module stacks; run in user-owned environments.
- If asked to submit, cancel, or mass-resubmit jobs, ask for user confirmation first.

## Troubleshooting

- Missing oxygen species: confirm POSCAR species includes `O`.
- Missing defect outputs: verify each required `atomN/relax/{CONTCAR,OUTCAR}` exists.
- Species/count mismatch between endpoints: check defect structures belong to the same composition/order.
- Persistent overlaps: raise `--overlap-threshold` carefully or inspect problematic `hop_*` manually.
