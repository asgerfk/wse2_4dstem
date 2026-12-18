# Short results notebook: design (2026-12-07)

## Intent

A short version of `notebooks/project_overview.ipynb` that Asger can show to their supervisor and
the research group. Asger exports it to HTML (`nbconvert --execute --no-input`) and sends that.
The full notebook stays the detailed record and is not changed.

Readers know TEM and 2D materials, but not this project. They want what we found, how sure we
are, and what it means for the measurements. Target: 25–30 minutes of reading, about 3,500–4,500
words of text and the 16 figures in the outline below.

## Goals, non-goals, anti-goals

- **Goals:** the main results with their confidence; the limits that change how they read
  (simulation only; the samples are antiparallel, all 4D-STEM is parallel); figures identical to
  the full notebook; numbers that agree with it.
- **Non-goals:** the project record: rule history, corrections log (section 10), provenance,
  backups, use of Claude, references list, file paths, convergence appendix. The full notebook
  keeps those; the short one says it exists.
- **Anti-goals:** new physics or new numbers that aren't in the full notebook; claims stronger
  than the full notebook's section 11; internal jargon (2c, 04a, R0–R3 names without
  explanation, run folder names) in the text.

## Approaches

1. **New notebook, own short text, figure code copied from the full notebook** (chosen). Same
   figures and built-in checks; text written for a group audience. Cost: the figure code exists
   twice, and later changes to the full notebook don't carry over.
2. Text plus images taken from the full notebook's HTML. Quick, but frozen and unchecked.
3. Tagged cells in the full notebook and a build script. Always in sync, but too much machinery
   for a one-off summary.

## Outline (figure numbers are new; the full notebook's number in brackets)

0. **Title and status box:** everything is simulated; the samples are antiparallel, while the
   4D-STEM simulations are parallel; one force field; the full notebook has the details.
1. **Summary:** the six main results with confidence (from section 1), plus the side project in
   two sentences.
2. **Background (short):** the question; samples and microscope; moiré, stacking and relaxation;
   what 4D-STEM measures and why α matters (disks separate below 4.4 mrad). A few key terms
   explained where they first appear. Fig. 1 [1] (how the steps fit together).
3. **Structure:** domains [3b], depth of the in-plane movement [4a], thickness series [4c], the
   gap and the bend [5a, 5c]. Parallel is mentioned in the text, not shown.
4. **80 kV, small α:** the signal survives 6+6 and SiNx [7]; 1+1 works [8]; 6+6 needs a model
   where the movement fades with depth [9, 10].
5. **200 kV planning:** α [11], dose [12], tilt and an unknown origin [13], and the depth-profile
   result (size depends on the assumed profile) [14a].
6. **10 mrad:** why it is different (one paragraph); the realistic test [15d] with the rules
   table in plain words.
7. **Side project:** graphite against diamond, one figure [16b] and two to four sentences.
8. **What we can and can't claim** (condensed 11.1 and 11.2) and **next steps / questions for
   the supervisor** (condensed 12.3–12.4).

## Decided

- File `notebooks/project_summary.ipynb`, no saved outputs in Git (like the full notebook). HTML
  goes to `results/project_summary/` (gitignored). Asger makes and sends the HTML.
- Figure cells are copied unchanged, including their checks, together with the setup, sources and
  helpers they need. Only the sources the kept figures use are copied.
- Captions are short: what is shown, then two to four points. Every number is taken from the full
  notebook's text or tables, never recalculated by hand.
- Writing style as in the full notebook: plain, terms explained the first time, the source of
  each number clear, confidence stated.

## Left to the builder

- Figure cells that need variables from an earlier cell that isn't kept (e.g. one figure reusing another's loaded maps):
  copy the earlier code without its plot, or restructure minimally; the figure must not change.
- Tables printed by figure cells may be dropped from the short version if the caption covers them.
- Exact wording and which caption numbers to keep.
- Check: the short notebook runs without errors, and its figures match the full notebook's HTML.
