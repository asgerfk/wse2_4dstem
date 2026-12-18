# Project overview: what we did and what we found

Status 2026-11-29; the 10 mrad result on SiNx (section 4b) was added on 2026-12-07. Everything here is **simulation**: no experiment has been done. Numbers come
from the stored runs and the project notes. "2c" is the known structure (the relaxed atoms),
which the 4D-STEM analysis tries to recover.

**How to read the error numbers.** *Error/reconstruction* is the rms error of the fitted
interface displacement divided by the rms of the displacement caused by relaxation. 0 is perfect.
At 1, the error is as large as the thing we want to measure, so the fit is no better than
assuming a rigid twist. *Absolute* means nothing was shifted to match 2c. *Aligned* means a
constant shift (and a sign) was removed first.

## Terms

- **Decay length:** the depth over which the in-plane movement falls to 1/e (37 %), if the decay is
  exponential. *One step* uses only the interface layer and the next one, −1/ln(w₁), where w₁ is
  the movement of the next layer relative to the interface layer. *Log fit* fits a line to ln(w)
  for the first layers with w ≥ 0.01. They differ when the decay isn't exactly exponential (WSe₂
  at 1°: 9.3 and 10.9 Å). Both describe the **in-plane** movement only.
- **RPA** (random phase approximation): a quantum-mechanical calculation that includes van der
  Waals forces. Here it is the reference for stacking energies (He et al. 2014). It is a
  calculation, not a measurement.
- **Relaxation (reconstruction) map:** the in-plane displacement of the two interface layers
  relative to each other at each scan point, minus that of a rigid twist (and, for the aligned
  error, a constant shift). *Tolerates a tilt error* means that a library with that tilt error
  adds little to the aligned error. It does not mean that the map is accurate.
- **α and tilt** are both in mrad but are different things. α is the half-angle of the beam's cone.
  Tilt is how far the sample is from facing the beam squarely (1 mrad = 0.057°).
- **n × n window (10 mrad test):** n × n neighbouring scan points whose diffraction patterns are
  added up to find one stacking.
- **SiNx** is modelled in two ways. *Relaxation:* a smooth wall (LAMMPS 9-3) that acts on the
  bottom Se plane only (0.2 J/m² by default), without atoms. *Diffraction:* a 20 nm slab of
  randomly placed Si and N atoms (3:4, 3.0 g/cm³, at least 1.6 Å apart, about 18 atoms per Å² of
  area), 3 Å from the bottom Se plane, after the flake in the beam (except in the 80 kV
  entrance-side runs). It is periodic in the plane. The Si and N atoms are not bonded or relaxed, so
  the short-range order of real SiNx is missing, and so are roughness, contamination and
  charging. All scans use one random seed. The 3 Å gap, the density and the thermal vibration
  (0.08 Å) still need references.

## Short version

1. **Twisted WSe₂ relaxes, and the in-plane part fades quickly with depth.** For parallel 6+6, the
   one-step decay length (from the interface layer to the next one) is 1.41, 0.77 and 0.57 layers
   at 1°, 2° and 3°. A simple elastic model predicts the depth profile without fitting it.
2. **With separate diffraction disks (small α), simulated 4D-STEM can recover the relaxation at
   the buried interface**, even in 6+6 on 20 nm SiNx. The errors are still large on SiNx (about
   half the signal at 200 kV), and thick stacks need a model in which the relaxation fades with
   depth. Those 6+6 results are a **best case**: the depth profile came from the same relaxation.
   With another profile, the map's shape changes little, but its **size** does, and the fit can't
   tell which profile is right (section 3).
3. **At 200 kV on SiNx, α ≈ 1 mrad is a good choice** (1–2 mrad is similar for 6+6). The planned
   10 mrad makes the disks overlap (from 4.4 mrad), so this analysis cannot be used there.
4. **Tilt matters for 6+6, but an unknown scan origin can be fitted.** The free-origin search
   handles both an unknown origin and a small tilt error (map: ~2 mrad, or ~5 mrad on SiNx).
5. **Depth depends strongly on the bonding** (side project): the *in-plane* relaxation fades
   within about one layer in graphite at 1° and above, over one or two layers in WSe₂, and over
   several bilayers in diamond. The *vertical* movement fades more slowly in all three. In the
   simulated slabs, graphite clearly keeps the most of it at 1–3°, but WSe₂ and diamond have no
   clear order. The elastic model explains the in-plane order. For vertical movement, it predicts
   the opposite order (graphite, WSe₂, diamond) only for **thick blocks** (section 5).
6. **10 mrad can map which stacking is where, but not measure the relaxation.** Adding the patterns
   of 3×3 neighbouring scan points and fitting them to a library of templates found AA and both
   domains in 97–98 % of clear windows in parallel 6+6 at 2° on 20 nm SiNx, also with an unknown
   5 mrad tilt fitted (rules R0, R1, R3 pass). Inside the domains it was worse than assuming a rigid
   twist, and even without SiNx and noise only as good (R2 fails; section 4b). The first look's
   5 mrad tilt numbers (section 4) aren't reliable.

## What we built

| Step | What it does |
|---|---|
| 01a, 01b | Multislice convergence (80, 200 and 300 kV); basic 4D-STEM of single-orientation stacks |
| 02, 02a–c | Force-field check; twisted and untwisted stacks; LAMMPS relaxation, optionally on a SiNx wall; 2c maps of spacing, twist, stacking and the displacement of each layer |
| 03a, 03b | Tilt-series diffraction and a kinematic layer-count fit |
| 04a | 4D-STEM of relaxed moiré cells, with 20 nm SiNx and specimen tilt |
| 04b | Bragg interferometry: interface displacement from the overlap of the two blocks' disks; shot noise; free origin |
| 04c | Library of beam intensities against interlayer shift, optionally with depth-dependent relaxation and relaxed plane heights |
| 04d | Disk maps, used for the untwisted references |
| 05b, 05c, 05d | Elastic constants; depth comparison of graphite, diamond and WSe₂; depth prediction with C14 for diamond |
| 05e, 05f | Vertical (z) movement against depth, measured and predicted; bending stiffness of one layer, as an optional part of that prediction |

Every run stores its settings, code version and status in `run.json`. File formats are in
[data_contracts.md](data_contracts.md), conventions in `CLAUDE.md`. The test suite checks the
physics against independent results. Its last full run (301 passed, 1 skipped, no LAMMPS or GPU
tests) was after the free-origin change. Before the later 5b/5d commit (27775ff), only the fast
tests were run (296 passed, 1 skipped), plus the LAMMPS tests in `test_carbon` a little earlier.
05e and 05f were added after that (a5126c0); their test runs are not recorded here. After the 10 mrad
fits (2026-12-06), the full laptop suite, including the 8 slow 10 mrad tests, passed: 385 passed,
1 skipped, 41:48 (`data/tenmrad_20261206/pytest_full.txt`).

## Findings

### 1. Structure: relaxation in twisted WSe₂

- **Onset (1+1).** Domains form between 2° and 1°. At 0.5°, the domains are 96 % (antiparallel)
  and 82 % (parallel) untwisted. Parallel stacks have triangular domains, antiparallel ones
  hexagonal 2H domains.
- **Depth (parallel 6+6).** Movement of each layer relative to the interface layer:

  | Angle | Layer 2 | Layer 3 | Layer 4 | Decay: one step (layers) | Decay: log fit (Å) | Structure |
  |---|---|---|---|---|---|---|
  | 1° | 0.492 | 0.251 | 0.131 | 1.41 | 10.9 | free-standing |
  | 2° | 0.272 | 0.075 | 0.021 | 0.77 | 5.1 | on the SiNx wall |
  | 3° | 0.174 | 0.030 | 0.005 | 0.57 | 3.8 | on the SiNx wall |

  Both blocks behave the same. The elastic model predicts layer 2 as 0.506, 0.276 and 0.175, using
  the interface layer of each relaxation and elastic constants from the same force field
  (nothing fitted to the depth profile).
- **SiNx support (1+1 at 0.5° and 1°).** A free-standing antiparallel bilayer buckles at these
  angles. The support removes the buckling. For every adhesion strength we tried (0.1–0.4 J/m²), it changes
  the spread of the local twist (in-plane relaxation) by at most 2.2 %. The spread of the gap changes
  by up to 9 % (antiparallel, 0.5°), and by at most 2 % in the other cases.
- **Layer spacing (parallel 6+6, 2°).** The W–W spacing is 6.78 Å at the twisted interface and
  6.62 Å elsewhere. Untwisted references give 6.62 Å, so the increase comes from the twist.

**Confidence:** the trends are clear *within this force field*. Its 2H spacing is 6.68 Å (6.49 Å
in experiments). Its stacking energies differ from RPA (next table), so the amount of relaxation in
real WSe₂ could differ. We haven't compared our onset angles with the literature.

**The force field and RPA.** Within the layers we use Stillinger–Weber (`tmd.sw.mod`, J.-W. Jiang
2019), and between them the ILP potential (`TMD.ILP`, Ouyang et al. 2021 and W. Jiang et al.,
J. Phys. Chem. A 127, 9820 (2023)). Both files come with LAMMPS; we fitted nothing. The ILP was fitted to
**HSE + MBD-NL** (another quantum-mechanical method), not to RPA. Energies in meV per WSe₂ unit, relative
to 2H. The paper's columns come from its rounded Table 1, so their differences are uncertain by
about ±0.3:

| Stacking | RPA (He et al. 2014) | HSE + MBD-NL (the ILP's reference) | Published ILP | Ours |
|---|---|---|---|---|
| AB (3R: the parallel domains) | 3.6 | 3.3 | 0.0 | −0.1 |
| AB′ (antiparallel) | 14.2 | 11.4 | 6.0 | 6.3 |
| A′B (antiparallel) | 39.6 | 27.0 | 22.2 | 24.0 |
| AA (parallel, metal over metal) | 38.0 | 28.2 | 24.9 | 26.8 |
| **AA − AB: what drives parallel relaxation** | **34.4** | **24.9** | **24.9** | **26.8** |

- **For parallel interfaces, the difference that matters is AA − AB. Ours is 78 % of RPA**, not
  45–70 % (that range compares the antiparallel stackings and parallel AA with 2H). It agrees
  with the ILP's reference. Other methods in He et al. give 14.7 (PBEsol), 34.6 (optB88-vdW) and
  46.4 (D2), so RPA is not an exact target either.
- **Two causes.** (1) The reference gives smaller differences than RPA. Using the RPA binding
  energies in the same table, AB, AB′, A′B and AA are 0.50–0.67 of RPA, and AA − AB is 0.70. (Those
  RPA differences are 3–4 meV larger than the He et al. values above.) (2) The ILP's fit isn't
  exact. Compared with its reference: AB′ 0.53, A′B 0.82, AA 0.88, but AA − AB 1.00. It also makes AB
  and 2H equal, where the reference has 3.3 meV. The paper gives fit errors of up to 1.9 meV per
  atom (5.7 per WSe₂ unit) for the binding energies, larger than that difference.
- **The larger layer spacing is not the reason.** With rigid layers at the RPA distances, our
  differences to 2H get *smaller* (0.34–0.64 of RPA for AB′, A′B and AA).
- We use the ILP as published: the energies agree within ~2 meV. Our calculation uses a slightly
  different lattice constant (3.289 instead of 3.27 Å) and layer geometry.
  Scripts: `data/z_relaxation_20261129/ilp_table1.py` and `ff_vs_rpa.py`.

### 2. 80 kV: can 4D-STEM see the buried interface?

- **The signal is there.** At 80 kV and 1–2 mrad, the intensities of **whole disks** vary by 37–73 %
  (std/mean) over a moiré cell, in 1+1 and 6+6. (The overview notebook only uses the area where the two
  blocks' disks overlap, as the fits do. At 2 mrad without SiNx, that gives family averages of 64–88 %.)
- **1+1:** Bragg interferometry works. Without SiNx at 2°, the error is 0.11–0.31 and the
  correlation with 2c 0.96–1.00. On SiNx, the error is 0.39–0.47.
- **6+6:** the simple model fails, and so does a library that moves each block as one piece (0.78
  on SiNx at α = 2 mrad, 2°). Letting the relaxation fade with depth brings the error to 0.43,
  and relaxed plane heights to 0.41 (0.31 without SiNx). The heights also fix the ~10 %
  overestimate of the amplitude.
- **SiNx hurts thin samples most.** At α = 2 mrad, we compared each disk's map (overlap area) with
  and without SiNx. The share of the variance in the SiNx map that a straight-line fit to the
  SiNx-free map doesn't explain (1 − r²) is 33–42 % for {1,0} and 14–28 % for {1,1} in 1+1. In 6+6, it is
  2–3 % and about 1 %, and the maps correlate at ≥ 0.98. (The earlier "about half of the contrast"
  wasn't a well-defined share: contrast is a std, and SiNx also changes the mean intensity.)
- **Open:** in the depth-library fits, the 6+6 error is concentrated where the metal atoms sit on
  top of each other (U ≈ 0). With relaxed heights and no SiNx, these 8.5 % of positions hold
  50–57 % of the squared error. Weak sensitivity there and the varying gap are possible causes;
  neither was tested.

Figures: `data/figures/findings_20261128-092517/` (gitignored; mostly 80 kV):
`01_reconstruction_depth`, `02_disk_signal`, `03_membrane_effect`, `04_bilayer_recovery`,
`05_model_ladder`, `06_thick_stack_maps`, `07_plane_heights` and `08_disk_contrast`. They don't
include the 200 kV, free-origin, carbon or 10 mrad results.

### 3. 200 kV: planning the experiment (parallel, 2°)

**Convergence angle.** Absolute error/reconstruction, no noise (lower is better):

| α (mrad) | 0.7 | 1 | 1.5 | 2 | 3 | 4 |
|---|---|---|---|---|---|---|
| 1+1, SiNx | 0.363 | 0.386 | 0.534 | 0.699 | 0.882 | 1.045 |
| **6+6, SiNx** | 0.632 | **0.505** | **0.475** | **0.514** | 0.623 | 0.719 |
| 1+1, no SiNx | 0.246 | 0.150 | 0.108 | 0.098 | 0.111 | 0.131 |
| 6+6, no SiNx | 0.610 | 0.430 | 0.313 | 0.269 | 0.288 | 0.338 |

- Differences of ~0.03 are ties. For 6+6 on SiNx, treat 1–2 mrad as similar; 0.7 is clearly
  worse. 1+1 is probably not reachable experimentally and is kept here as a reference.
- **Dose.** At least 1e4 electrons per position for 6+6: at α = 1 mrad on SiNx, the error is 0.540
  at 1e4, 0.510 at 1e5 and 0.505 without noise. 1e3 is too few (0.81).
- **Tilt (α = 2 mrad).** With a library at the right tilt, 6+6 on SiNx gives 0.53–0.61 at 2–10 mrad
  (0.51 untilted). With an untilted library and a fixed origin, even 2 mrad gives 1.17. Much of
  that came from our model, which fixed the origin of the rigid twist.
- **Free origin.** 4b can now search for the origin using the fit residual alone. On stored 6+6
  scans it recovered two imposed shifts of about 1.4 Å within 0.012 Å (one at 1e3 electrons). One
  cluster run, from the raw patterns, matched the laptop. With the untilted library, the aligned
  errors on SiNx are 0.545, 0.584 and 0.728 at 2, 5 and 10 mrad (0.744, 1.351 and 1.651 with a
  fixed origin).
- **What U₀ means.** A moved origin goes almost entirely into U₀. With a wrong tilt, the mean of d
  cancels most of U₀: the mean interface registry stays within 0.04 Å of 2c up to 5 mrad and is
  0.08 Å off at 10 mrad. This corrects our earlier claim that absolute registry is lost.
- **Two diagnostics not to trust.** (1) The disk/background ratio at 200 kV, for {1,0} at α ≥ 3 mrad
  and {1,1} at α ≥ 2 mrad: its background regions overlap real disks. (2) In free-origin fits with
  the wrong tilt, `residual_at_reference` and `residual_at_rigid` are too high. Neither affects the
  fitted displacements or the errors against 2c.

**Confidence:** the trends with α and dose are clear for this one cell. All of these runs use
2°, **one** simulated SiNx membrane and one noise seed. The 6+6 fits also use the depth profile
*and* plane heights of the same relaxation, so real data will be harder.

**Depth-profile test for 6+6: done. Two of the three checks failed, and one passed.** We fitted
the same scans with decay lengths of 0.4, 0.57, 0.77 (correct), 1.0 and 1.41 layers. The rules were
fixed before any result, and all controls passed.
1. **The size of the reconstruction depends on the assumed decay length** (*sensitive*). At 0.57 and
   1.0 layers (the real 3° value and a moderately long one), the slope changes by +0.15 and −0.13
   (limit 0.05). Over the whole range, it goes from 1.32 to 0.75 on SiNx (1.04 at 0.77), and from
   1.24 to 0.72 without it (0.99). At 0.57, the aligned and absolute errors rise by 0.04–0.07
   (limit 0.03). At 1.0, they *fall* by up to 0.03. A lower error therefore doesn't mean that the
   profile is right: on SiNx, a profile that is too long partly cancels another error.
2. **The fit residual doesn't find the right decay length** (*not picked*). At 1e4 electrons on
   SiNx, its minimum is at 1.04–1.11 layers for α = 1 mrad and 0.90–0.91 for 1.5 mrad, against the true
   0.77. The noise-free minima, with and without SiNx, are all too long as well (0.81–1.08), so this
   is a model bias, not just SiNx or noise. At 1.5 mrad, all five noise seeds are inside the allowed
   range (0.62–0.92), but the patch test is not (95 % range 0.60–1.07 or 0.70–1.07, depending on
   patch size; allowed 0.57–1.0).
3. **The shape of the map is much less sensitive than its size.** Noise-free, the correlation with
   2c stays at 0.85–0.93 on SiNx (0.87–0.98 without it) over the whole range. This wasn't one of the
   fixed rules.

4. **The mean of d stays usable as a sign of tilt (passed; free origin, on the HPC).** In the untilted
   SiNx scans at 1e4 electrons (α = 1 and 1.5 mrad), it is 0.017–0.023 Å for every decay length (limit
   0.06 Å, judged at 0.57–1.0). In the noise-free SiNx scan with a 2 mrad tilt (α = 2 mrad), it is
   0.093–0.143 Å. A wrong decay length doesn't make an untilted scan look tilted. U₀ moves by at most
   0.018 Å (flag limit 0.03 Å), so it is also robust. But the *size* of the tilt signal does depend on
   the profile, so it can't measure the tilt by itself. Only one tilt (2 mrad, one direction) was
   tested, and other causes of a nonzero mean of d, such as wrong plane heights, were not. A free
   origin doesn't fix the amplitude: the slope still goes from 1.32 to 0.74–0.76 on SiNx.

**What this means:** in 6+6, we can't give a reliable *amplitude* unless the depth profile comes from
elsewhere, such as relaxation simulations, and its uncertainty has to be included. This fit can't
measure how deep the relaxation goes. The mean of d can warn of a tilt, but not measure it.

### 4. 10 mrad at 200 kV: a first look (no SiNx)

**What the planned settings allow.** At 10 mrad, an ideal 200 kV probe is about 1.3 Å wide, but
the scan step is 5 Å. Focused spots don't overlap, so focused-probe ptychography won't work, and
each pattern depends on where the probe lands between the atoms. The disks overlap too, so the
Bragg interferometry above can't be used. But averaging the patterns of neighbouring scan points
(position-averaged CBED, PACBED) removes much of the probe-position effect.

**A shorter step helps, at the cost of field of view.** The limits above are for a 5 Å step. If the
microscope can use shorter steps, the five-stacking test (below) gives, for a 3×3 window at 1e4
electrons per point:

| Step | Window span | Correct (worst stacking) | Field of view, 256 × 256 points | Dose (e/Å²) |
|---|---|---|---|---|
| 1 Å | 2 Å | 100 % (100 %) | 26 nm | 10,000 |
| 2 Å | 4 Å | 100 % (100 %) | 51 nm | 2,500 |
| 3 Å | 6 Å | 96 % (89 %) | 77 nm | 1,100 |
| 5 Å | 10 Å | 100 % (99 %) | 128 nm | 400 |

- A 1–2 Å step works as well as 5 Å, and its window is smaller, so the map would be less blurred.
  At the dose per area of the 5 Å scan (400 e/Å²), 3×3 gives 99 % at 1 Å (worst stacking 95 %)
  and 100 % at 2 Å.
- **3 Å is worse than 2 Å and 5 Å**, probably because it is close to the lattice constant (3.29 Å):
  neighbouring points land in nearly the same place in the unit cell. Larger windows help (99 % at
  6×6). A real scan should avoid steps close to a multiple of a lattice spacing.
- Probe positions in this test were rounded to the simulated 0.55 Å grid, so steps below about 1 Å
  were not tested. These numbers are for an ideal probe with no drift and no SiNx. A larger real
  probe would average over more of the cell, which could help single points but blurs the probe's
  own detail.
- **Focused-probe ptychography** would need neighbouring probes to overlap clearly: roughly 0.5 Å
  steps or less (a rule of thumb, not simulated). 256 × 256 points would then cover about 13 nm,
  a bit more than one moiré period at 2° (9.4 nm). At 10 mrad, the depth of focus is several tens
  of nm, more than the ~8 nm of 6+6, so focusing at different depths can't separate the
  layers. Whether multislice ptychography can was not tested.

**What we simulated (2026-11-29, laptop).** 6+6 at five registries along the line from metal over
metal, through one domain stacking (1/3) and the bridge (1/2), to the other domain stacking
(2/3). Neighbouring registries on the line are 0.95 Å apart. Setup: rigid blocks, relaxed plane heights,
a focused probe with no aberrations, and 4 frozen phonons. Each test window used n × n points
on a real 5 Å grid, with random offset and rotation, and Poisson noise. It was assigned to the
best-matching averaged pattern. The templates and test patterns used different phonon seeds.

| Task | 1×1 | 2×2 | 3×3 | 5×5 |
|---|---|---|---|---|
| All 5 registries, 1e4 e per point (chance 20 %) | 62 % | 96 % | 100 % | 100 % |
| All 5 registries, 1e3 e per point | 62 % | 94 % | 99 % | 100 % |
| The two domain stackings, 1e4 e (chance 50 %) | 81 % | 98 % | 100 % | 100 % |

- **Averaging matters more than dose.** At one point, where the probe lands limits the result, so
  more electrons barely help. A 3×3 window (the points span 10 Å) is enough here. Swapping the
  phonon seeds gives the same picture (99 % for 3×3).
- **The full pattern is needed to tell the two domains apart.** Ring intensities alone (five
  virtual annular detectors) get 55–66 % for windows up to 9×9, close to chance. They do show
  the larger changes: the 20–40 mrad ring holds 8.6 % of the beam for metal over metal,
  15.2–15.4 % for the domains and 21–22 % at 1/6 and the bridge.
- **Phonon noise.** The two domains' averaged patterns are 0.116 apart, against 0.079 for the
  same stacking with another phonon seed. Taking that noise out leaves 0.085, so an ideal 5σ
  separation needs about 3,500 electrons (230 for metal over metal against a domain).
- **Tilt is a serious problem, but the 5 mrad numbers below aren't reliable** (see the warning
  after the table). Using the untilted templates:

  | Tilt (along one direction) | 3×3: correct | 5×5: correct | What goes wrong |
  |---|---|---|---|
  | 2 mrad | 98 % | 100 % | 4 % of the 1/3 domain is called 2/3 (3×3) |
  | 5 mrad | 63 % | 66 % | 94–99 % of the 1/3 domain is called 2/3; 3–16 % of metal over metal too |

  So the tilt must be known, or fitted together with the stacking. These numbers can't show how
  accurately. The table uses one tilt direction (90° in the crystal frame). Fitting the tilt was not
  tried.

  **Warning (added 2026-11-30): the 5 mrad numbers and how they depend on direction aren't reliable.**
  - **A symmetry is broken.** AA and both domains have an exact 3-fold axis and an x → −x mirror (checked
    for every atomic plane). So tilts along 0° and 60° must give the same result in an accurate calculation
    with full position averaging and a detector with the same symmetry. In a later check with the same
    setup (5 mrad, 5×5 windows), domain 1/3 is called 2/3 in 12 % of windows at 0°, but in 100 % at
    60° and 90°. With templates averaged over their symmetric copies and new random trials, it is
    0, 93 and 95 %. The control matched the stored 90° pattern to 8·10⁻⁶.
  - **The cause wasn't tested.** It could be the coarse rectangular grid (1.9 × 2.2 mrad pixels, also used
    for the incident angles) or having only four phonon configurations in the test patterns.
  - **Symmetry doesn't make 0° or 60° low-risk.** For a noise-free score, with the averaging and detector
    above, there is no first-order effect in any direction. The second-order effect is the same in every
    direction, and can favour one domain. The first term that depends on direction is third order
    (∝ τ³ sin 3φ): zero at 0° and 60°, with opposite signs at 30° and 90°. It doesn't show how large these effects are at
    5 mrad. An earlier claim that 60° is low-risk was wrong.
  - **What still holds:** tilt can mix up the domains. Scan S3 of the realistic test only has one tilt
    (5 mrad along 60.0°), and R3 fits it, so these error rates don't apply to R3. Neither a pass nor a
    fail of R3 tells us about other directions. The rules haven't changed.
  - Scripts and output: `tilt_direction`, `tilt_symmetry` and `tilt_invariants` in
    `data/notebook_checks_20261130/` (gitignored).

**What this doesn't show.** It tells stackings 0.95 Å apart from each other. It does not show
that 10 mrad can measure the relaxation at 2° (0.26 Å rms). In the worst case, the phonon noise
alone could look like a registry change of 0.13–0.25 Å. It is most promising at **1° and below**,
where the domains are large: a map of which stacking is where then shows the relaxation itself.
That is a suggestion, not something we simulated. A 64–128 nm field would cover several moiré
periods (19 nm at 1°, 38 nm at 0.5°).

**Also missing:** SiNx, the real moiré (the registry changes inside a window: U changes by 0.17 Å
per 5 Å step at 2°) and relaxation, source size and aberrations. The small simulation cell gives
coarse detector pixels (about 2 mrad) and 75 incident angles, and the sampling (0.08 Å) is
coarser than our converged 0.05 Å. The classifier also knows the crystal orientation and
thickness, and has only the correct stackings to choose from. SiNx mattered most; the realistic
test in 4b includes it and the moiré.

**A possible way to use this.** A deliberately defocused probe covers more atoms at each scan
point. At about 100 nm defocus and 10 mrad, it is roughly 2 nm wide. That could do some of the
averaging, and neighbouring spots overlap, which defocused-probe ptychography needs. Neither has
been tested. Interference in the overlapping disks means one defocused pattern is not the same
as a PACBED pattern, and for ptychography the defocus must be known or fitted.

**Follow-up (decided 2026-11-29, done 2026-12-06):** one realistic 10 mrad scan with SiNx, a 2 Å
step and the tilt fitted, judged by rules fixed in advance. See 4b.

Scripts and output: `data/tenmrad_20261129/` (gitignored): `simulate.py`, `analyse.py/.txt` and
`checks.py/.txt` and `steps.py/.txt`.

### 4b. 10 mrad on SiNx: the realistic test (parallel 6+6, 2°)

**Setup** (approved 2026-11-29; rules fixed before any result).
- **Structure:** parallel 6+6 at 2.0046°, relaxed on the SiNx wall
  (`relax/par_6p6_2deg_sub0p2_20261121-195436`). Truth: 2c `par_6p6_2deg_sub0p2_20261121-234916`.
- **Scans (04a):** full multislice, 200 kV, α = 10 mrad, 2 Å step over one moiré period
  (48 × 41 positions), 2 phonons, ideal probe focused at the entrance surface, detector to 60 mrad.
  S1 with 20 nm SiNx, S2 without SiNx, S3 with SiNx and a 5 mrad tilt (60° in the library frame).
- **Templates (06a):** position-averaged patterns of rigid untwisted 6+6 with the relaxed plane
  heights, 12 × 12 registries, 5 × 5 tilts in a ±6 mrad box, 4 other phonon configurations, 2 mrad bins
  to 56 mrad (`pacbed_library/tenmrad_6p6_2deg_20261201-035541`, 1.4 h on one A100). SiNx enters
  as a radial blur fitted to a bare-SiNx simulation with another membrane seed.
- **Fit (06b):** one registry per 3 × 3 window (4 Å across), one tilt per scan, 10⁴ e per position,
  5 noise seeds; every seed must pass. 4–7 min per fit on 4 cluster cores.

**Rules and verdicts.** "Clear" windows have a true registry within 0.6 Å of AA or a domain stacking
(57 AA, 374 domain 1 and 424 domain 2, out of 1794 windows).

| Rule | Scan | Result (5 seeds) | Limit | Verdict |
|---|---|---|---|---|
| R0: median registry error | S2 | 0.181–0.183 Å | ≤ 0.5 Å | pass |
| R1: clear windows right (overall / worst kind) | S1 | 97.4–98.4 % / 97.2 % | ≥ 90 % / ≥ 80 % | pass |
| R2: aligned error against a rigid twist (0.256 Å) | S1 | 0.380–0.409 Å (ratio 1.49–1.60), correlation 0.20–0.24 | < 0.256 Å; to claim relaxation, ratio ≤ 0.5 and correlation ≥ 0.8 | **fail** |
| R3: R1 with the tilt fitted, tilt within 1 mrad | S3 | 98.2–98.7 % / 96.5 %; tilt (−0.11, 4.70) against (0, 5), error 0.32 mrad | as R1; 1 mrad | pass |

Fit runs: `stacking_map/tenmrad_s2_nomem_20261206-142607`, `tenmrad_s1_sinx_20261206-152158` and
`tenmrad_s3_sinx_t5_20261206-152147`.

**Extra information (not rules).**

| Fit | Right (worst kind) | Median error (Å) | Aligned error (ratio) | Correlation |
|---|---|---|---|---|
| S2 noise-free | 100 % (100 %) | 0.181 | 0.239 (0.93) | 0.42 |
| S1 noise-free | 98.2 % (97.4 %) | 0.186 | 0.403 (1.58) | 0.21 |
| S3 noise-free | 98.7 % (97.9 %) | 0.189 | 0.335 (1.31) | 0.29 |
| S1, 10³ e | 95.8–97.2 % (95.0 %) | 0.19 | 0.45–0.49 (1.78–1.90) | 0.15–0.20 |
| S1, 1 × 1 window | 45–46 % (42.6 %) | 1.27 | 1.38 (5.4) | ~0 |
| S1, 5 × 5 windows | 99.4–99.7 % (93.8 %, AA) | 0.177 | 0.37–0.41 (1.46–1.64) | 0.22–0.26 |
| S3, tilt fixed at 0 | 75.7–77.3 % (71.4 %) | 0.27 | 0.77–0.78 (3.0) | 0.21 |

- **The errors are systematic, not noise:** the noise-free fits equal the 10⁴ e fits. Even without SiNx
  and noise, the map is only as good as assuming a rigid twist (ratio 0.93), so R2 fails because of the
  method at these settings, not the dose. SiNx adds systematic error, most likely because its blur
  model is smooth and has no speckle (not tested).
- **The mistakes are jumps to AA.** In S1 without noise, 15 domain windows whose true registry is
  0.39–0.54 Å from the domain centre are fitted about 0.6 Å from AA (error 1.7–1.8 Å, about the 1.9 Å
  distance between a domain and AA). The two domains are rarely swapped (at most 1 window per seed
  in S1 at 10⁴ e, none in S3, up to 10 at 10³ e).
- **Between the stackings** (939 windows, 52 %, left out of the rules), the fitted registry is still
  close (median error 0.23 Å, against 0.14 Å in clear windows; S1, seed 0), but leans towards AA: 38 %
  are labelled AA, while AA is the nearest stacking for only 17 %.
- **The tilt must be fitted:** with S3's 5 mrad tilt ignored, about 190 domain windows go to AA, and at
  most 7 are swapped. The first look's domain swap is not seen.
- **A small unexplained tilt:** untilted scans fit to (−0.16, −0.09) mrad with and without noise, and
  S3's fitted tilt is 6 % short (4.70 against 5.00 mrad).

**Tilt-direction check** (a diagnosis after R3: library only, noise-free, 5 mrad, all 12 directions,
`data/tenmrad_20261206/direction_check.py/.txt`).
- With templates at the right tilt, the log-likelihood margin between the two domains is the same in
  all 12 directions to about 2 % (5.8·10⁻³ per electron; 4.1·10⁻³ with the SiNx blur), 1.8 times the
  margin at zero tilt.
- With untilted templates, the right domain still wins in all 12 directions (at least 1.3·10⁻³ per
  electron, ≥ 80 nats per 3 × 3 window at 10⁴ e). How this depends on direction can't be resolved: the
  spread within a symmetry group (1.0–1.8·10⁻³) is as large as the differences between groups. The
  library breaks the kx → −kx mirror by 0.6–0.8 % already at zero tilt, most likely through its 4
  phonon configurations (not tested).
- Data and templates come from the same library, so shared errors cancel. The check did not predict
  the domain → AA failure of S3 without a tilt fit, and it doesn't cover the tilt fit itself.

**What this means:** 10 mrad PACBED with a template library maps the stacking (AA and both domains) in
about 98 % of clear windows through 20 nm SiNx, also with a fitted 5 mrad tilt. It doesn't measure the
relaxation inside the domains at 2°, even without noise or SiNx.

**Limits:** parallel stacking only (the samples will be antiparallel); one structure (6+6 at 2°), one
SiNx membrane and an ideal probe (no aberrations, source size or drift); plane heights from the same
relaxation (not blind); one tilt size and direction tested on a real scan.

Scripts and output: `data/tenmrad_20261206/` (gitignored): `tenmrad_results.md`, `direction_check`
and `pytest_full.txt`. Fit runs are in `..\wse2_data\stacking_map\tenmrad_*`.

### 5. Side project: how deep does the relaxation go?

Parallel interfaces. *Layer 2* is the movement of the second layer (for diamond: bilayer)
relative to the interface layer, in the bottom block. The decay length is the log fit over the
depth.

| Material | Angle | Interface movement, rms (Å) | Layer 2 | Decay length (Å) |
|---|---|---|---|---|
| Graphite 6+6 | 0.5 / 1 / 2 / 3 / 5° | 0.200 / 0.131 / 0.054 / 0.029 / 0.010 | 0.431 / 0.229 / 0.084 / 0.044 / 0.014 | 4.6 / 2.3 / 1.3 / 1.1 / 0.8 |
| WSe₂ 6+6 | 1 / 2 / 3° | 0.244 / 0.128 / 0.075 | 0.492 / 0.272 / 0.174 | 10.9 / 5.1 / 3.8 |
| Diamond (111) 24+24 | 1 / 2 / 3 / 5° | 0.388 / 0.324 / 0.279 / 0.189 | 0.856 / 0.762 / 0.693 / 0.544 | 20.8* / 10.0 / 6.5 / 3.8 |

The actual angles are 0.50°, 0.99°, 2.00°, 2.88° and 5.09°. From 1° up, graphite's decay length is
shorter than its 3.33 Å layer spacing, so it comes from interpolating between layers.
*Diamond 24+24 at 1° is not thick enough to behave like bulk. In the thicker 48+48 slab, the fit gives
18.7 Å (layer 2: 0.855), so use that value.

- **This table is about in-plane movement only.** The vertical (z) movement fades more slowly, in all
  three materials. The table shows rms values over the moiré in the bottom block, with each
  layer's mean removed. **All averages here are over exactly one moiré cell** (recalculated
  2026-11-30; checked with evenly spaced points, `data/notebook_checks_20261130/one_cell_sampling.py`). The 2c maps cover about 1.5 cells, so the whole-map averages used before
  (`data/tenmrad_20261129/vertical_decay.txt` and `data/z_relaxation_20261129/z_modes.txt`)
  counted some areas twice. The differences are small:

  | Structure | In-plane / vertical rms at the interface (Å) | Depth where it falls to 1/e, in-plane / vertical | Outermost layer, vertical (interface = 1) |
  |---|---|---|---|
  | Graphite 6+6, 1° | 0.132 / 0.022 | 2.3 Å / not reached | 0.98 |
  | Graphite 6+6, 2° | 0.054 / 0.027 | 1.3 Å / not reached | 0.88 |
  | WSe₂ 6+6, 1° (free-standing) | 0.244 / 0.049 | 9.6 Å / not reached | 0.80 |
  | WSe₂ 6+6, 2° (on the SiNx wall) | 0.128 / 0.057 | 5.1 Å / 18.0 Å | 0.08 (held by the wall) |
  | Diamond 48+48, 2° | 0.324 / 0.030 | 8.4 Å / 26.9 Å | 0.01 |
  | Diamond 24+24, 5° | 0.189 / 0.042 | 3.5 Å / 8.8 Å | 0.002 |

  **Over comparable depths, graphite clearly keeps the most, but WSe₂ and diamond have no clear
  order** (corrected 2026-11-30). This is the rms height variation left 16.6 Å from the interface
  layer (interface = 100 %), from `data/depth_comparison/vertical_ref0_20261130-112615`:

  | Structure (block) | 1° | 2° | 3° |
  |---|---|---|---|
  | Graphite 6+6 (bottom) | 98 % | 88 % | 70 % |
  | WSe₂ 6+6 (top; free-standing at 1°, on the wall at 2° and 3°) | 86 % | 52 % | 30 % |
  | Diamond (bottom / top; 48+48 at 1° and 2°, 24+24 at 3°) | 82 / 55 % | 58 / 45 % | 40 / 34 % |

  At 3°, WSe₂ keeps *less* than either diamond block, even though its moiré period is longer.
  Graphite also keeps more than diamond at 5° (22 against 12 % in both blocks). "Slowest in diamond" is
  true for the in-plane movement only. The slabs and supports differ, so this is not a
  like-for-like comparison. (These values are interpolated between layers. For example, diamond's bottom
  block at 2° has 0.585 left at layer 8, 16.48 Å deep, and 0.583 at 16.6 Å. In-plane 1/e depths can
  differ slightly from the decay lengths above, which are fits.)

  **What "vertical movement" means.** It is how much a layer's height varies across the moiré (its
  mean height removed). It is *not* the average change in layer spacing. That is separate: the
  average gap at the twisted WSe₂ interface is 0.08, 0.16 and 0.20 Å larger than in the blocks at
  1°, 2° and 3°.

  **What happens in WSe₂ and graphite: the gap opens at AA, and the blocks bend around it.**
  - *The gap depends on the stacking* (WSe₂ 1–3°: correlation −0.99 with the distance from AA). But the
    distance isn't enough: at the bridge distance (1.64 Å), the gap varies by 0.05–0.07 Å. At 2° it
    is 7.14 Å near AA and 6.65 Å in the domains. An isolated rigid bilayer in this force
    field prefers 7.31 Å at AA and 6.67 Å in the domains, so the AA gap doesn't open all the way.
  - *The two blocks mostly move apart like a mirror image*: the heights of the facing
    layers correlate at −0.98 to −1.00. The exception is graphite at 1° (−0.56), where part of the whole
    stack also bends together.
  - *Inside a block, the spacing changes little, but the changes add up.* For WSe₂ at 2°, the gap varies by 0.122 Å
    (std) at the interface, but by 0.017 Å between the next two layers. For graphite at 2°, it
    is 0.054 and 0.001 Å. Above AA, the WSe₂ gaps inside the top block are slightly *smaller* than above
    the domains. From AA to the domains, the outermost layer keeps 61, 34 and 14 % of the interface layer's
    height difference at 1 (free-standing), 2 and 3° (on the wall). So the layers mostly bend together at 1°, but not at 3°.
    They stay close to 2H: neighbouring layers shift sideways by at most 0.22 Å. Each layer has nearly the same height pattern as the interface
    layer (correlation 0.93–1.00), but it gets weaker with depth, especially at larger angles.
  - *Diamond can't be split this way near the interface.* 2c follows one atom per bilayer, and that
    atom is not in the same place in the two blocks (same issue as below).

  **The elastic model predicts this decay.** The model from 05d (all three components, with C33, C13
  and C11 from the same force field) uses only the interface layer's measured movement. Nothing is
  fitted to the deeper layers. Vertical movement left in the outermost layer (interface = 1):

  | Structure (block) | Simulated | Elastic model | + calculated bending stiffness |
  |---|---|---|---|
  | Graphite 6+6 1 / 2 / 3 / 5° (bottom) | 0.97 / 0.87 / 0.70 / 0.22 | 0.92 / 0.85 / 0.73 / **0.44** | 0.91 / 0.81 / 0.64 / **0.21** |
  | WSe₂ 6+6 1° free, 2° and 3° on the wall (top) | 0.74 / 0.37 / 0.14 | **0.65** / 0.37 / 0.19 | **0.63** / 0.32 / 0.13 |

  This projects each layer's height pattern onto the interface layer's, so it can differ slightly
  from the rms values above. For WSe₂ it uses the top block, because the wall holds the bottom
  one. The bulk constants are C33 = 33.2, 30.8 and 1402 GPa, and C44 = 3.12, 10.99 and 554 GPa
  (graphite, WSe₂, diamond).

  - **For thick blocks, the model predicts the opposite vertical order, because C44 works in opposite
    ways.** In the simplest limit, the
    in-plane decay length is √(C44/C66)/q and the vertical one √(C33/C44)/q, with
    q = 4π/(√3 L). Easy sliding (a small C44) makes the in-plane movement fade faster but the vertical
    movement reach deeper. From the full equations without C14: in-plane 0.11, 0.37 and 0.93/q,
    vertical (slow mode) 3.26, 1.65 and 1.44/q for graphite, WSe₂ and diamond. At 2°, the
    vertical length is about 32, 21 and 14 Å. Graphite's is longer than its 6-layer block (the
    outermost layer is 17 Å deep), so the movement hardly fades within the block at small angles.
    **These lengths only describe the slowest part of the pattern in thick blocks.** The finite slabs
    don't show the full order (table above). That doesn't disprove the model: they are thin, the
    supports differ, and in diamond the in-plane movement also matters.
  - **In graphite and WSe₂, nearly all of the predicted deep vertical movement comes from the
    interface's own vertical movement**: leaving out the in-plane input changes the prediction by
    at most 0.01. **In diamond, the in-plane input matters.** At layer 16 (48+48, 2°), the
    simulation gives 0.088, the full model 0.094, and vertical input alone 0.032.
  - **Bending stiffness of one layer, from our force fields** (2026-11-29; nothing is fitted to the
    twisted stacks). Two independent methods, each in two directions, agree within 0.001 eV:
    tiny ripples in a flat layer (long-wavelength limit) and rolled-up tubes (large-radius limit).
    **Graphene (REBO): κ = 1.402 eV. WSe₂ (Stillinger–Weber): κ = 13.31 eV.** The ripples show
    no significant tension (below 2·10⁻⁵ N/m) and a small drop with shorter wavelength: −0.51 and
    −26 eV Å² times q² (bending along zigzag). Graphene's value agrees with a secondary-source value
    of 1.4 eV for REBO-2 (the original paper was not read). These replace the rough values we used before
    (1 and 11 eV).
  - **Bending explains the large-angle errors, but not everything.** The rms error over layers 1–5
    falls from 0.194 to 0.012 for graphite at 5°, and from 0.055 to 0.006 for WSe₂ at 3°. At smaller
    angles, adding it makes the match worse: 0.046 → 0.055, 0.025 → 0.051 and 0.025 → 0.047 for graphite
    at 1, 2 and 3°, and 0.077 → 0.094 and 0.008 → 0.034 for WSe₂ at 1 and 2°. With bending, the
    model is too low on average in every case, so something else is missing that lets the vertical
    movement reach deeper.
  - **Where the rest is missing (checked after seeing the result, so it is a diagnosis, not an
    independent test).** Predicting layers 2–5 from layer 1 instead of the interface layer, with
    bending, gives rms errors of 0.010, 0.018, 0.024 and 0.005 for graphite at 1, 2, 3 and 5°, and
    0.040, 0.031 and 0.010 for WSe₂ at 1, 2 and 3°. So in graphite at 1° and 2°, most of the error
    is between the interface layer and layer 1. In graphite at 1°, layer 1 even moves more than
    the interface layer (1.02), which the model can't do. Driving it from layer 1 helps only partly for graphite at 3° and
    WSe₂ at 1°, and hardly at all for WSe₂ at 2°. The untwisted tests below explain
    part of this in graphite. Still untested: different stiffness near the interface and surfaces.
  - **Diamond near the interface.** In diamond, the model is far off just below
    the interface (layer 1: 0.33 simulated, 0.70 predicted) but close at layers 12–23. The choice of
    atom in each bilayer may explain part of the difference near the interface (not tested).
  - **Can 4D-STEM see it?** That hasn't been tested. The beam runs along z, so it is far less
    sensitive to height changes than to in-plane ones. Tilting by 10 mrad turns a 0.5 Å height
    change into an in-plane shift of only 0.005 Å. The 4c libraries use one average gap. Since the gap
    depends on the stacking, a library with a gap that depends on the full stacking (not only on the
    distance from AA) would add no free parameter. That is a cheap test of whether the varying gap explains the 6+6 error
    near U ≈ 0 (section 2).
  - The carbon session repeated the vertical analysis with its own scripts. Its vertical fading and
    model predictions without bending agree with ours for the cases both calculated. For graphite,
    its test with a published 1.4 eV leads to the same conclusion about bending.
  - Scripts and output: `data/z_relaxation_20261129/` (gitignored): `z_modes`, `gap_vs_stacking`,
    `z_predict` (the latest output, with the calculated stiffness, is `z_predict_own_bending.txt`;
    `z_predict.txt` still has the assumed values), `bending` and `z_from_layer1`.
- **Why the in-plane depths differ:** the ratio of in-plane to interlayer shear stiffness (C66/C44, from each
  force field) is 87.5 for graphite, 7.2 for WSe₂ and 1.15 for diamond. The larger it is, the
  faster the in-plane relaxation fades. It also fades faster at larger angles, because the moiré period is
  shorter.
- **Elastic model:** it predicts layer 2 well. In 6+6 graphite the error is at most 3 %, after we
  fixed a bug in the bulk cell used for the elastic constants. Deeper graphite layers are off by
  up to about 9 %.
- **Diamond tail at 2–5°:** the simple model misses the deep tail, where the movement is small.
  Adding the elastic constant C14 explains most of it. At 1° the effect is smaller but visible in 48+48. Both
  models are still up to a few percent too high near the interface, for unknown reasons.

**Confidence:** this checks the elastic model against structures relaxed with the **same** force
field. For real diamond, the tail should be much weaker: the REBO force field gives C14 ≈ 118 GPa,
and experiment ≈ 47 GPa. Graphite's simulated stiffnesses are also lower than most measured
values. The WSe₂ structure at 1° is free-standing, and those at 2° and 3° sit on the SiNx wall.

**What is missing at small angles? Tests on untwisted stacks (2026-11-29).** Ripples in stacks
without a moiré, at the moiré wavelengths, with nothing fitted. The pass rules were set first: rms
error over layers 1–5 of at most 0.01 for A and B, and C44 and κ within 5 % for C. All 12 cluster
cases reached the force tolerance, and the two controls matched the laptop within 1·10⁻⁶.
- **C, bulk (every layer rippled the same way).** Graphite passes (C44 +1.6 %, κ −1.0 %). WSe₂ fails:
  C44 +1.2 %, but κ = 12.2 eV, 8.3 % below a free layer's value (cause unknown). Using the values from
  C does not improve the fit to test A for either material, so this is not the missing effect.
- **A, one block (its outermost layer rippled).** With bending, the model passes for graphite at 1°
  (0.004) and WSe₂ at 3° (0.009). It fails by a small amount for graphite at 2, 3 and 5° (0.012, 0.013,
  0.017) and WSe₂ at 2° (0.016), and by more for WSe₂ at 1° (0.021). So the model
  isn't exact even without a moiré, but the errors are mostly smaller than in the twisted stacks.
- **B, two blocks (the two middle layers rippled in opposite directions, like the interface gap
  opening).** The rule uses the top block. With bending, the model passes only for graphite at 5°
  (0.003) and WSe₂ at 3° (0.009). Without bending, it passes only for graphite at 2° (0.006), where two
  errors probably cancel.
- **In graphite, the opposite block matters.** Compared with A, it raises layer 1's movement by
  0.025–0.033 (mean of both blocks). Our model has no force between layer 1 and the opposite
  block. That force isn't the only change in B: the held layer 0 also has a neighbour on its other
  side, so its free atoms can relax differently. We haven't separated the two. The two blocks differ
  by up to 0.024. Using all of a layer's atoms, instead of the one sublattice we follow, halves this
  to 0.012, and the increase is then 0.033–0.037.
- **In WSe₂ it doesn't matter:** layer 1 changes by only 0.002, and both blocks are the same. The larger
  distance between layers probably explains this (6.6 instead of 3.3 Å; the force cutoff is 16 Å in both).
- **How much of the twisted mismatch does this explain?** This was checked after seeing the results, so
  it is a diagnosis. We added (untwisted B, mean of both blocks, minus the model with bending) to the
  twisted prediction with bending. Nothing was fitted. Rms errors over layers 1–5:

  | | 1° | 2° | 3° | 5° |
  |---|---|---|---|---|
  | Graphite | 0.055 → 0.024 | 0.051 → 0.013 | 0.047 → 0.011 | 0.013 → 0.007 |
  | WSe₂ | 0.094 → 0.073 | 0.034 → 0.020 | 0.006 → 0.010 | – |

  This corrects one wavelength (the closest whole number of cells to the first moiré harmonic)
  and applies it to the whole signal, so it is approximate. (Graphite at 5° is 0.012 from the
  unrounded values and 0.013 from the rounded ones used here.)
- **Conclusion.** In graphite, a better model needs the effect of the opposite block (probably the
  interlayer force beyond the nearest layer), and bending. Together they explain most of the
  mismatch. In WSe₂, bending explains the 3° result, but at 1° **most of the mismatch is still
  unexplained**. Neither the opposite block nor the bulk κ explains it.
  Not tested: the larger interface gap, local stacking, and several wavelengths at once.
- Scripts: `untwisted.py`, `untwisted_hpc.py/.txt` and `untwisted_meaning.py/.txt` in
  `data/z_relaxation_20261129/`. Cluster output: `data/hpc_results_20261129/`.

### 6. Tilt series (older work)

The kinematic layer-count fit recovered 1–3 layers at 80 kV but not 5, and its fit residual
grows as the model fails. These numbers are from an early run and should be recomputed before
they go in a report.

## What we can claim, and what we can't

**Supported by the simulations:**
- In this force field, the in-plane relaxation in twisted WSe₂ fades with depth as elasticity
  predicts, and faster at larger angles.
- At small α, the interface displacement affects the diffraction patterns even in 6+6 on SiNx.
  Recovering it needs a model in which the relaxation fades with depth.
- On SiNx at 200 kV, small α (about 1–2 mrad for 6+6) works better than 3–4 mrad. An unknown
  origin can be fitted, and it hardly depends on the assumed depth profile (U₀ moves by at most
  0.018 Å).
- At 10 mrad through 20 nm SiNx, 3 × 3 windows map which stacking is where (AA and both domains,
  97–98 % of clear windows), also with an unknown 5 mrad tilt fitted (section 4b; parallel 6+6 at 2°).

**Not shown:**
- That it works on real data. Our data and models share the same simulation method and force
  field, and the 6+6 fits use part of the known answer.
- That 4D-STEM can *measure* the depth profile. With this fit it can't: the fixed-origin fit residual
  prefers a decay length that is too long. The amplitude of the 6+6 map also depends on the
  assumed profile, with a fixed or a free origin.
- That the results hold for other membranes, angles or antiparallel interfaces, or with hBN on
  the sample.
- Absolute relaxation amplitudes or onset angles for real WSe₂.
- That 10 mrad can measure the relaxation at 2°. R2 failed: on SiNx the fit is worse than assuming a
  rigid twist, and without SiNx and noise only as good (section 4b).
- That the 10 mrad method copes with an unknown tilt in any direction. R3 passed for one tilt
  (5 mrad along 60°). The library check after R3 couldn't resolve the direction dependence without a
  tilt fit, and didn't test the fit itself.
- That the simulated slabs show the full opposite order for vertical movement (graphite, WSe₂, diamond).
  The model only predicts it for thick blocks, and WSe₂ and diamond have no clear order.

## Wrapping up

1. **Report the depth-profile test as it came out:** the amplitude depends on the profile, the data
   don't pick the profile, and the mean of d stays a sign of tilt.
2. **Ask the supervisor:** is ~1–2 mrad available at 200 kV? Can the probe be defocused on purpose
   at 10 mrad, with a known defocus? What is the smallest usable scan step (1–2 Å?) and the
   drift? Also ask about the detector and mrad per pixel, dwell time
   and current, whether any hBN stays on the sample, and which stacks and angles to expect.
3. **Run one realistic 10 mrad scan with SiNx** (decided 2026-11-29). **Done 2026-12-06** (section 4b):
   R0, R1 and R3 pass, R2 fails. No more simulations are planned.
4. **Make the final figures.** Findings figures exist for the 80 kV work. The 200 kV α, dose,
   depth-profile, free-origin and z results need figures, and figure 8 still needs a title.
5. **Bring the written material up to date.** The README status, its test count and timing, and
   the test time in `CLAUDE.md` are out of date. Recompute the tilt-series numbers or leave them
   out. Check the references and inputs still marked TODO or PROVISIONAL, such as the
   Debye–Waller factors, the SiNx gap and density, and the sources in `configs/materials/`.
6. **Keep the backup up to date.** The first backup was made on 2026-11-29. Repeat it now that the
   10 mrad run is done: `/work3` has **no backup** and is lost when the DTU affiliation ends. This copies
   everything except the raw patterns (they can be simulated again) to the cluster home folder:
   `rsync -a --exclude='*.zarr' /work3/s234448/wse2_data/ ~/wse2_data_backup/`
   Back up the laptop's gitignored `data/` folder separately. Many of the analysis scripts and
   results exist only there.

Not needed to wrap up: a starting-point search for 1+1 (unlikely in the experiment) and more
relaxations (parallel N+N on SiNx at 1° and 0.5°).
