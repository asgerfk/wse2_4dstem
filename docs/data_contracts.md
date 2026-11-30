# Data contracts

The files passed between pipeline steps. Any new builder or analysis that reads/writes these
formats works with everything else. Each contract has a `schema_version`; bump it when a change
would break existing readers, and keep readers for old versions where cheap.

## 1. Structure file (`*.extxyz`) — `structure_schema_version = 1`

Written by `wse2_4dstem.structures.io.write_structure`, validated by `validate_structure`.
Produced by step 2a (builder), rewritten by 2b (relaxation), read by 2c, 1b and 3a.

**Per-atom arrays**

| Array | Type | Meaning |
|---|---|---|
| `layer` | int | Layer index, 0 = bottom layer of the whole stack |
| `block` | int | 0 = bottom block, 1 = top (twisted) block; single-orientation stacks are all 0 |
| `sublayer` | int | MX₂: 0 = chalcogen below the metal plane, 1 = metal, 2 = chalcogen above. In general (the material's `basis`): 1 = the atom on the layer's lattice point, 0/2 the other basis atoms below/above it (graphite: 1 = A, 2 = B; diamond (111) bilayer: 1 = lower, 2 = upper atom), and 3 = a terminating atom (H) on an outer surface, one per site, only in the bottom and top layer. Every layer holds exactly its material's basis sublayers, in equal numbers |
| `atom_uid` | int | Stable id assigned by the builder; survives relaxation and re-ordering |
| `positions_rigid` | float (3) | Position in the unrelaxed (rigid) structure — reference for displacement fields. If the relaxation changed the in-plane cell (`fix_inplane_cell: false`), it is mapped into the final cell, so displacements hold no uniform strain; that part is `info["inplane_area_strain"]` |

**`atoms.info`**

| Key | Meaning |
|---|---|
| `schema_version` | Structure contract version |
| `material` | Material registry name, e.g. `wse2` |
| `n_bottom`, `n_top` | Layers in each block (`n_top = 0` for single-orientation stacks) |
| `interface` | `parallel`, `antiparallel`, or `none` |
| `theta_requested`, `theta_actual` | Twist in degrees (requested vs nearest commensurate) |
| `m`, `r` | Commensurate-cell indices (0 for untwisted stacks) |
| `a_used` | In-plane lattice constant used to build the structure (Å) |
| `forcefield` | Force-field name after relaxation; absent for rigid structures |
| `relaxed` | `True` after step 2b |

Cell: hexagonal (60°) supercell for twisted stacks — LAMMPS handles it directly;
`structures.io.to_abtem()` orthogonalises it (twice the atoms) for abTEM.

## 2. Simulation output — abTEM zarr + `run.json`

- Measurements are written with `measurement.to_zarr(path)` and read with `abtem.from_zarr(path)`.
- Every run directory contains `run.json` (`wse2_4dstem.runs`): resolved config, git commit and
  dirty flag, package versions, site, seed, start/end time, status, `run_schema_version`.
- Small derived results (Bragg intensities, fits, virtual images) go next to it as JSON/npz.

## 3. Ground-truth maps (`*.npz`) — `groundtruth_schema_version = 1`

Written by `wse2_4dstem.groundtruth.fields.save_maps`.

| Key | Meaning |
|---|---|
| `x`, `y` | 1D grid coordinates (Å) |
| `field__<name>` | 2D (or stacked 3D: layer/interface × y × x) arrays, e.g. `field__interlayer_spacing` |
| `units__<name>` | Unit string for each field |
| `meta` | JSON string: source structure, layers/interfaces covered, grid spacing, in-plane cell (`cell_xy_A`), schema version, and `summary` (incl. `depth_profile`: spreads per layer/interface vs position from the twisted interface). Since task 5c also `layer_heights_A` (optional; older maps lack it): the mean height of each layer's reference-sublattice atoms, in the order of `layers` |

## 4. Bragg-interferometry fit (`bragg_fit.npz`) — `bragg_schema_version = 1`

Written by `wse2_4dstem.analysis.bragg_interferometry.save_fit` (task 4b) from a 4a run, read
back with `load_fit`. Scan axes are i (x) and j (y) of the 4a scan; vectors are in the 4a frame
unless the key says `structure` (`to_structure`: mirror y if flipped, then rotate — the map of
`moire.to_structure_frame`). U is the registry of the top block relative to the bottom one,
U = (R − 1) r + u_top − R u_bottom; the model phase of each disk is 2π g_top·U.

| Key | Meaning |
|---|---|
| `x`, `y` | Scan positions (Å), 4a frame (from the zarr scan axes) |
| `xy_structure` | (nx, ny, 2) scan positions in the structure frame of the 2c maps |
| `family` | Disk family per disk, `"10"` / `"11"` |
| `g_bottom`, `g_top` | (n, 2) disk centres of the bottom / top block (1/Å, no 2π), 4a frame |
| `intensity` | (n, nx, ny) integrated disk intensity (background-subtracted if configured) |
| `background` | (n, nx, ny) the subtracted background; zeros if none |
| `params` | (n, 3) A, B, C of I/⟨I⟩ = A + B cos 2πg_top·U + C sin 2πg_top·U |
| `u` | (2, nx, ny) fitted U (Å), 4a frame, gauge as fitted |
| `u_structure` | (2, nx, ny) the same in the structure frame |
| `u_rigid_structure` | (2, nx, ny) rigid twist (R − 1) r at the scan positions, structure frame |
| `u_groundtruth__<ref>` | (2, nx, ny) U from the 2c displacement fields, structure frame; `<ref>` = `interface` (the two layers at the twisted interface) or `block_mean` (mean over each block's layers); absent without 2c |
| `u_aligned__<ref>` | (2, nx, ny) the fit with its gauge (sign, shift, top-lattice vectors) fitted to that reference |
| `residual` | (nx, ny) rms model − data over disks, relative to each disk's mean intensity |
| `meta` | JSON string: the run's summary — schema version, source 4a run and 2c file, config, a, θ, disk table, fit info, per-reference comparison numbers and gauge |

With model `library` (task 4c), U is fitted in the structure frame from the absolute rigid
start, `u` is its 4a-frame copy, and `meta` also names the library and holds the absolute
comparison (lattice translations only) next to the gauge-aligned one; with a depth library it
also holds the depth profile and the fraction of positions whose d left the d box. For every
model, each reference's comparison has `residual_at_reference` and `residual_at_rigid`: the
model's residual at that U with only the per-disk linear parameters refitted.

With `origin.mode: search` (only for depth libraries whose weights fade) the file also holds
`origin_A`, (2,) Å, structure frame: the constant U₀ added to the rigid registry, chosen by the
fit residual alone. `u` and `u_structure` include U₀ (`u` after the usual frame change),
`u_rigid_structure` does not, so in the structure frame d = U − U_rigid − U₀. If only the origin
is unknown, d is the reconstruction. If the tilt differs from the library's, d also has a
constant part that cancels most of U₀, so remove its mean. `meta` gets `fit.origin`: U₀, the
residuals at U₀ and at U₀ = 0, `runner_up_ratio` (lowest over second-lowest residual of the full
fits at the starts, near 1 = ambiguous) and the number of fits. The absolute comparison uses the
full U (with U₀ and d) and tests the interface registry; the aligned one removes a constant
shift and tests the reconstruction map. The two `residual_at_*` values are taken at the
reference or rigid U + U₀. That is right for a moved origin, but too high if the tilt differs
from the library's. Files with a fixed origin do not change, so the schema version stays 1.

## 5. Bragg-beam library (`library.npz`) — `library_schema_version = 2`

Written by `wse2_4dstem.analysis.bragg_library.save_library` (task 4c), read by `load_library`
and by 4b's model `library`. Beam intensities of an untwisted N+N stack (the twisted builder's
layers at θ = 0) whose top block is shifted by U, plane-wave illumination, matching one 4a run.

| Key | Meaning |
|---|---|
| `hk` | (n, 2) int, bottom-lattice indices of each beam (g = h b1 + k b2) |
| `family` | Beam family per beam, `"10"` / `"11"` |
| `g_structure` | (n, 2) beam vectors (1/Å, no 2π), structure frame, unflipped |
| `shifts_fractional` | (s, s, 2) shift grid in lattice coordinates (U = f₁ a1 + f₂ a2) |
| `intensity` | (n, s, s) Bragg intensity per beam and shift, fraction of the incident beam; with depth axes (n, s, s, m, m) over (V, d_x, d_y); NaN where a resumed build has not reached yet |
| `d_nodes_A` | Only with a depth profile: (m,) Chebyshev nodes of each reconstruction axis d (Å, library frame), ascending |
| `a_A` | Lattice constant used (Å) |
| `meta` | JSON string: schema version, source 4a run, structure info, `flipped`, energy, α, potential settings, repeats, aperture tilts, frozen phonons, git state; with depth axes also `depth`: profile, weights `bottom`/`top` (interface layer first), `top_share` τ, `d_max_A`, `d_points`, and for a 2c-measured profile its source, θ and diagnostics; with relaxed plane heights also `vertical`: `source`, `structure`, `theta_deg`, `gaps_A` (L − 1 metal-to-metal), `below_A` and `above_A` (L metal-to-chalcogen), bottom layer first |

Version 2 added the optional depth axes (`depth.profile` ≠ `none`, see the `bragg_library` module
docstring: the top layer at depth j is shifted by V + τ w_t[j] d, the bottom one by
−(1 − τ) w_b[j] d). Version-1 files (no depth axes) are still read. The optional `meta.vertical`
needs no version bump: arrays and readers are unchanged, and a library without it used the
material heights.

## 6. Bragg-disk maps (`disk_maps.npz`) — `disk_maps_schema_version = 1`

Written by `wse2_4dstem.analysis.disk_maps.save_disk_maps` (task 4d), read by `load_disk_maps`.
The disk intensities of one 4a run, measured as in 4b but without fitting a displacement, for
twisted runs and the untwisted references (θ = 0, where the two disks of a beam coincide).

| Key | Meaning |
|---|---|
| `x`, `y` | Scan positions (Å, 4a frame) |
| `family` | Beam family per disk, `"10"` / `"11"`, in 4b's disk order |
| `g_bottom` | (n, 2) disk centres (1/Å, no 2π, 4a frame) |
| `intensity` | (n, nx, ny) integrated disk intensity, with the background removed if the config asks for it |
| `meta` | JSON string: schema version, source 4a run, config, `a_A`, `theta_deg`, `semiangle_mrad`, structure info, disk/background ratio per disk |

`summary.json` adds `contrast`: per family, each disk's std/mean over the scan and their mean,
minimum and maximum. Untwisted 4a summaries record `a_used` and `stacking` in `structure_info`.

## 7. PACBED library (`pacbed_library.npz`) — `pacbed_library_schema_version = 1`

Written by `wse2_4dstem.analysis.pacbed.save_library` (task 6a), read by `load_library`, which refuses
an incomplete library. Position-averaged patterns of the flake alone (untwisted stack, top block
shifted by the registry, as in §5), for stacking maps where the disks overlap. Angles are in mrad,
in the template frame: the structure frame, mirrored like the 4c stack if the flake is turned over,
then rotated to halfway between the two blocks.

| Key | Meaning |
|---|---|
| `intensity` | (s, s, T, T, n) fraction of the incident beam per detector bin, for each registry (as `shifts_fractional`) and tilt node (τ_x, τ_y). NaN = not built yet |
| `shifts_fractional` | (s, s, 2) registries in lattice coordinates, as in §5 |
| `tilt_nodes_mrad` | (T,) Chebyshev nodes of each tilt axis |
| `bin_centres_mrad`, `bin_size_mrad` | (n, 2) and scalar: the square detector bins |
| `bare_membrane`, `probe_disk` | (n,) bare SiNx (a different random slab than the scan's) and the probe without a sample, at the same α. Both use the same abTEM probe and cell, so their difference is only the SiNx. The templates' own aperture has a sharp edge |
| `a_A` | lattice constant (Å) |
| `meta` | JSON string: schema version, source 4a run, structure info, `theta_deg`, energy, α, flipped, potential settings (with the templates' phonon seed), plane heights (`vertical`), config. A build only resumes if all of it matches |

## 8. Stacking map (`stacking_map.npz`) — `stacking_map_schema_version = 1`

Written by `run_stacking_map` (task 6b) from one 4a scan and a §7
library. One entry per noise seed (S; one entry if noise-free). Windows are the (wx, wy) whole
n × n groups of neighbouring positions.

| Key | Meaning |
|---|---|
| `xy_structure` | (wx, wy, 2) mean position of each window, structure frame |
| `u` | (S, 2, wx, wy) fitted registry U (Å), structure frame, in the cell around 0; metal over metal = 0 |
| `tilt_mrad` | (S, 2) one tilt per map, 4a frame |
| `log_likelihood`, `runner_up_gap` | (S, wx, wy) per electron: the best value, and its lead over the second-best local maximum (after refining both; infinite if there is only one) |
| `seeds` | (S,) noise seeds; −1 = noise-free |
| `u_groundtruth` | (2, wx, wy) 2c registry averaged over each window's positions; absent without 2c. Never used in the fit |
| `meta` | JSON string: schema version, inputs, config, the membrane kernel, `scan` (with SiNx, tilted, approved settings), the scores per seed, and the verdict per rule: true, false or "not decidable"; null where a rule doesn't apply, and everywhere unless all settings are the approved ones. The same as `summary.json`. No scores or verdict without 2c |
