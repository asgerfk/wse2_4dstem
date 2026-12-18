# Project conventions

## Working mode
- Claude writes the code, the user reviews it. New features start as a **skeleton**
  (signatures, docstrings, `TODO(<step>)` markers, configs, test stubs); the user reviews it
  before anything is implemented.
- Commit only when the user asks. Never commit data, papers or outputs.

## Code organisation
- Library code lives in `src/wse2_4dstem/`; drivers in `scripts/` stay thin (parse args → load
  config → `start_run` → call library → `run.finish()`). Shared CLI lives in `wse2_4dstem.cli`.
- Every parameter lives in YAML under `configs/` and maps onto a dataclass owned by the module
  that uses it. Unknown keys must raise. Use `extends:` instead of copying configs.
- Registries are files: `configs/materials/`, `configs/forcefields/`, `configs/sites/`.
  Adding a material, force field or machine should not need code changes.
- Data passed between steps follows `docs/data_contracts.md`. Bump the relevant
  `schema_version` when a contract changes incompatibly.
- abTEM is imported inside functions (or under `TYPE_CHECKING`) so `import wse2_4dstem.*` stays fast.

## Physics conventions
- Units: Å, eV; twist and specimen tilt in degrees; beam angles in mrad.
- Hexagonal basis a1 = (a, 0), a2 = (a/2, a·√3/2) (same as the BSc hBN code); reciprocal
  vectors in 1/Å without 2π (abTEM convention).
- Per-atom tags: `layer` (0 = bottom), `block` (0 bottom, 1 top), `sublayer`
  (0 chalcogen below metal, 1 metal, 2 chalcogen above), `atom_uid`. For other materials
  (task 5) sublayer 1 is the atom on the lattice point, 2 the other one, 3 the H caps of
  diamond's outer surfaces; a diamond "layer" is a (111) bilayer.
- `interface` = relative orientation of the two layers that touch at the twisted interface:
  `parallel` ≈ θ (R-type), `antiparallel` ≈ 180° + θ (H-type). Each block is internally 2H
  (graphite: Bernal, diamond: ABC; `materials.Material.stacking`).
- Tilt series: tilt about x; excitation error s_z = g_y·tan θ + |g|²/(2·k0).
- Tilt is applied by shearing the atoms (`tilt.mode: shear_atoms`), not with abTEM's tilted
  propagator — the propagator's in-slice projection error depends strongly on slicing.
  Both are shears, so both are short by 1/cos θ − 1 in path length vs a real rotation.
- The 2H layer-parity effect on {1,0} is only ~0.03 % for WSe₂; don't build anything on it.
  The zero-tilt thickness signal is the ratio between rings (I{1,0}/I{1,1}: 0.68 at 1 layer,
  1.10 at 8), which comes from Ewald curvature costing the higher ring more.

## abTEM 1.0.9 notes
- `FrozenPhonons(ensemble_mean=True)` does not average raw `DiffractionPatterns`; take `.mean(0)`.
- Don't use an already built potential with several frozen-phonon configurations. `Potential.build(lazy=False)`
  writes every configuration to index 0 (the rest stay empty), and `multislice` doesn't reset the waves
  between a built potential's configurations. Neither raises. Pass the unbuilt potential (tilt series,
  4a and 4c do; checked on the CPU 2026-11-30), or build lazily and run one configuration at a time
  (`pacbed.plane_wave_intensities`).
- Always set `max_angle` on detectors/patterns — the default `"valid"` keeps ~5× more data.
- `abtem.Potential(slice_thickness=...)` accepts a tuple → used for per-atomic-plane slicing.
- `LobatoParametrization().scattering_factor(symbol)` returns f(k²) with k² in 1/Å².

## Tests
- `pytest -m "not lammps and not gpu"` must pass on the laptop (~16 s).
- Prefer tests that pin physics to an independent result (analytic limit, known input
  recovered, two methods agreeing) over tests that just re-run the code.
- Mark anything needing LAMMPS, a GPU, or more than a few seconds accordingly.

## Related code
- BSc hBN pipeline (source of the ported tilt/diffraction helpers):
  `C:\Users\Asger\Documents\Bachelorkurser\Bachelorprojekt\scripts_2\scripts\`
  (`abtem/common.py`, `abtem/pristine_thickness.py`, `abtem/convergence.py`, `submission/`).
