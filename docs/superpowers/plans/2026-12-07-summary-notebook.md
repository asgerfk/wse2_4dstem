# Short results notebook Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `notebooks/project_summary.ipynb`, a 25–30 minute version of the overview notebook for the supervisor and the group, which Asger exports to HTML.

**Architecture:** A one-off build script (scratchpad, not in the repo) copies the needed code cells unchanged from `notebooks/project_overview.ipynb` by cell id and writes new Markdown cells around them. The notebook is then executed with nbconvert; its figures are compared pixel by pixel with the full notebook's.

**Tech Stack:** Jupyter (nbformat JSON written with `json.dumps(nb, ensure_ascii=False, indent=1)`), nbconvert, matplotlib, the project package `wse2_4dstem`.

**Spec:** `docs/superpowers/specs/2026-12-07-summary-notebook-design.md`

## Global Constraints

- Target 3,500–4,500 words of Markdown and the 16 figures of the outline; readers know TEM and 2D materials, not this project.
- Figure code copied unchanged, including its checks; only the sources the kept figures use.
- Every number in the new text is taken from the full notebook (text, tables or printed output); none recalculated by hand.
- No internal jargon in the text: no run-folder names, no step codes (02b, 04a…) without explanation, "2c" only as "the known structure".
- The status box states: everything is simulated; the samples are antiparallel while the 4D-STEM is parallel; one force field; the full notebook has the details.
- No saved outputs in Git; HTML to `results/project_summary/` (gitignored). The full notebook is not modified. Commit only when Asger asks.

## Review Focus

1. A copied cell that silently depends on a cell that wasn't copied (NameError at run time, or worse, a stale global like the `t` bug) → the notebook must run top to bottom in a fresh kernel without errors.
2. A figure that changes because a helper or global differs → every figure's pixels equal the full notebook's.
3. A number in the new text that the full notebook doesn't contain (rounding drift, a remembered value) → checked by the number check in Task 2.
4. A caption that refers to a figure number of the full notebook ("as in Fig. 5d") → all cross-references use the new numbers.
5. The parallel/antiparallel distinction lost in shortening → each results section says which stacking it shows.

---

### Task 1: Notebook skeleton with all figures

**Files:**
- Create: `notebooks/project_summary.ipynb`
- Create (scratch, not in repo): `<scratchpad>/summary/build.py`, `<scratchpad>/summary/compare.py`

**Interfaces:**
- Consumes: cell ids of `notebooks/project_overview.ipynb`.
- Produces: a notebook whose code cells have ids `setup`, `sources`, `helpers`, `domains-helper`, `carbon-data` and the kept figure ids below, each preceded by a Markdown cell with id `<figure id>-caption`; text cells `title`, `summary`, `background`, `structure`, `kv80`, `kv200`, `tenmrad`, `carbon`, `claims`, `next`. Task 2 fills the Markdown.

Cell order and content:

| New fig. | Code cell(s) copied | Full notebook |
|---|---|---|
| — | `setup` (plus `import re`, which `fig-13` takes from the uncopied `fig-02`), `sources` (filtered), `helpers` | |
| 1 | `fig-01` | 1 |
| 2 | `domains-helper` = the `draw_domains` function from `fig-03a` without its call; then `fig-03b` | 3b |
| 3–4 | `fig-04a`, `fig-04c` | 4a, 4c |
| 5–6 | `fig-05a`, `fig-05c` (uses `anti` from `fig-05a`) | 5a, 5c |
| 7–10 | `fig-07`, `fig-08`, `fig-09`, `fig-10` | 7–10 |
| 11–14 | `fig-11`, `fig-12`, `fig-13`, `fig-14a` | 11–14a |
| 15 | `tenmrad-results` | 15d |
| 16 | `carbon-data`, `fig-16b` | 16b |

- [ ] **Step 1: Write `build.py`.** It reads the full notebook, copies the cells above verbatim (new ids where the table says so), filters `sources` to the keys that appear as string literals in the copied cells (keep the dict's formatting; drop whole key blocks), and inserts Markdown cells containing `TODO(summary-text)` placeholders.
- [ ] **Step 2: Run it fresh.** Run: `PYTHONIOENCODING=utf-8 jupyter nbconvert --to html --execute --no-input --output-dir results/project_summary notebooks/project_summary.ipynb`. Expected: no error; 16 figures in the HTML.
- [ ] **Step 3: Write `compare.py`** that extracts each figure image by `id="cell-id=<id>"` from both HTML files (`results/project_overview/project_overview.html`, rebuilt from the committed notebook if older than it) and compares decoded pixels with `numpy.array_equal`. Expected: all 16 equal. Printed tables may differ only where a cell's `display` was dropped (none in this task).
- [ ] **Step 4: Check the filter.** `sources` keeps no key that no copied cell uses, and the notebook still runs (Step 2).

### Task 2: The text

**Files:**
- Modify: `notebooks/project_summary.ipynb` (Markdown cells only)
- Create (scratch): `<scratchpad>/summary/check_text.py`

**Interfaces:**
- Consumes: the Markdown cell ids from Task 1.

Content per cell (sources in the full notebook in brackets):
- `title`: title, readers, the status box from Global Constraints, one line on how to read errors (*error/reconstruction*: 0 perfect, 1 no better than a rigid twist) [how-to-read].
- `summary`: the six main results with confidence and the side project in two sentences [summary]; main limits.
- `background`: the question; samples and microscope (incl. why the samples are antiparallel); moiré, stacking and relaxation; what 4D-STEM measures, disk overlap above 4.4 mrad [2.1–2.4]; how the steps fit together (Fig. 1).
- `structure` and captions of Figs. 2–6 [5.1–5.4]: force-field caveat in one sentence (AA − AB is 78 % of RPA); domains; depth; thickness; gap and bend. Antiparallel shown, parallel compared in words.
- `kv80` and Figs. 7–10 [6]: signal survives 6+6 and SiNx; 1+1 works; 6+6 needs a fading model (best case).
- `kv200` and Figs. 11–14 [7]: α ≈ 1–2 mrad; 10⁴ e per point; unknown origin and tilt; the size depends on the assumed depth profile.
- `tenmrad` and Fig. 15 [8.1, 8.3]: why 10 mrad differs; the test, the four rules in plain words and their verdicts.
- `carbon` and Fig. 16 [9]: graphite against diamond in-plane depth; why.
- `claims` [11]: condensed supported / not shown.
- `next` [12.3, 12.4]: suggestions for the experiment and the questions for the supervisor.
- Each caption: what is shown (one or two sentences), then two to four points.

- [ ] **Step 1: Write all Markdown cells**, replacing every `TODO(summary-text)`.
- [ ] **Step 2: Write `check_text.py`** that reports: Markdown word count (expected 3,500–4,500); remaining `TODO`; hits for `_2026`, `PENDING`, `\b0[1-6][a-f]\b`, `\b2c\b`; `Fig\. \d+[a-f]` references that point to a figure number the summary doesn't have; and every number (regex `\d+(\.\d+)?`, ignoring figure numbers) that does not occur in the full notebook's Markdown sources or its HTML text.
- [ ] **Step 3: Run it and fix** until the count is in range, there are no TODOs or forbidden hits, and every reported number is either fixed or checked by hand against the full notebook (list the hand-checked ones in the report to Asger).

### Task 3: Build and check the HTML

**Files:** `results/project_summary/project_summary.html` (gitignored)

- [ ] **Step 1: Build once.** Same command as Task 1 Step 2. Expected: no error.
- [ ] **Step 2: Rerun `compare.py`.** Expected: all 16 figures equal to the full notebook's.
- [ ] **Step 3: Read the HTML text through once** (extracted text, not screenshots) for the Review Focus items 4 and 5 and for flow.
- [ ] **Step 4: Report to Asger** with the word count, the figure list, the hand-checked numbers and the HTML path; offer to commit (notebook, spec and plan; not the HTML).
