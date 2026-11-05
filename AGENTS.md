# Agent notes

## Audit layout

Each dataset's audit is run as `python src/audit_<dataset>.py cfg/audit_<dataset>.yaml`. The entry script holds
only the usage and `main()`; the dataset's code is the package `src/audits/<dataset>/` (its `__init__` docstring
describes the audit; modules in reading order: `settings` (pairs, config sections, the settings read as
`S.NAME`), `data`, `signals`, `fit`, `pages`, `report`), on the shared package `src/audit_core/` (config,
signal processing, breakpoint search and correction, the take figure's building blocks, pages, index notes and
table, alignment file, runner; its docstring describes the shared method).

## The released files

Every alignment file (`audit_ws/<dataset>/<dataset>_alignment.json`, ImbalanSense's included) carries `sources`
(the dataset and paper, how to get it, the DATA_DIR layout `reconstruct.py` expects, the authors' code and whether
it is needed), `coverage` (each stream of the dataset: corrected, reference, checked or not corrected, and why) and
`caveats` (per kind: the takes, what it means, what to do); the index pages show all three. `alignfile.write()`
copies `src/reconstruct.py` next to each file: a standalone script (NumPy, pandas; h5py for hgom) that rebuilds a
take's corrected data from the original files and the alignment file alone, for users without this repo, so it must
not import `audit_core`, `audits` or anything else of this repo. When a reader, a frame grid or an alignment-file
field changes, change `reconstruct.py` with it and run `python src/tests/test_reconstruct.py` (it checks the script
against the audits' own readers and outputs).

## Repository cleanliness and path boundaries

- Keep raw datasets, participant records, temporary files, logs, caches, exploratory code/results and ignored
  files out of tracked changes. Never force-add ignored files or introduce symlinks to expose them.
- Do not leak machine-specific paths, usernames, mount points, parent/sibling repository paths or private
  download/share URLs into code defaults, examples, documentation, HTML, embedded data or comments. Use
  configurable data roots and portable placeholders such as `DATA_DIR`. A generic dataset-relative layout
  required by `reconstruct.py` is appropriate; the developer's actual storage location is not.
- Published documentation and pages must stand on their own. Research material elsewhere may inform them,
  but do not include its directory layout, scratch classifications, file-moving history or conversation history.
- Do not link readers to local datasets (`data/public`), `scratch`, ignored files or generated working outputs
  (`audit_ws`). A link working on this machine does not make it a distributable dependency. In the paper index,
  local links are limited to the bundled paper PDFs and formal audit code; every unaudited entry must have an
  official online dataset entry or application page, not a local path or merely a link to the paper.
- The generated audit release described above is intentional: its index, alignment file and standalone
  `reconstruct.py` may link to each other within that release. Keep those links relative and self-contained;
  this does not authorize adding ignored working outputs to Git or linking to them from tracked documentation.

## Documentation consistency

- The six reference-audit notes (hgom, humaps, kedl, prism, underpressure, wgpd) describe the current
  method and qualitative findings only. Keep measured results, counts, quantiles, model scores, timing,
  speedup, memory and numerical-parity measurements out of these notes. Citation identifiers, hardware
  specifications, field definitions and configured method thresholds may remain. Do not retain claims
  whose quantitative evidence exists only in exploratory outputs, or narrate internal implementation versions.
- Generate all six reference-audit releases sequentially from one fixed final source/configuration state;
  do not edit generating inputs during that batch. Keep local run logs out of distributed releases.
- Define saved segment diagnostics and quality flags in the alignment metadata as well as the relevant
  generators. Distinguish the estimation window from the reporting window, sensor validity from reference
  validity, and a search-grid boundary from the breakpoint search radius.
- Exercise CPU, local CUDA and shared CUDA paths when available. GPU-only tests must explicitly skip when
  CUDA is unavailable, so a passing CPU run cannot imply GPU coverage.
- Verification records separate passed, skipped, failed and error counts, record the explicit device
  environment and interpreter/dependency versions, and identify the tested source state. Release provenance
  records each dataset's actual sequence and UTC start/end times. Keep only the current release's records
  in its metadata directory; archive superseded records and raw logs outside distributed outputs.
- Keep the paper index, audit notes, package docstrings, configuration, report/page generators and alignment
  metadata consistent when a change affects them. Update the generating source for generated descriptions;
  do not fix only a rendered output. Check affected names, years, titles, dataset IDs, counts, scope and links.
- Determine formal audit status from the maintained entry script, package, configuration and current results,
  not the presence of a PDF, a folder label or exploratory calculations. Distinguish dataset-level inclusion
  from per-stream coverage, exclusions and withheld corrections. Explain unaudited status briefly and precisely;
  distinguish access restrictions, unsuitable released signals, missing data and unsupported formats.
- Renaming or moving a referenced file requires updating its references. Local links must target files that
  are tracked or intentionally included in the same change, or files packaged together in an audit release.
  Do not rely on an ignored file merely because it exists locally.
- Before delivery, inspect the complete change, including newly added files, for forbidden paths, links and
  embedded content. Check relevant `.gitignore` rules, local link targets and index coverage/counts. Review
  `git status` and the diff for accidental data or exploratory artifacts, and run `git diff --check`.

## Commits

A commit the agent makes always carries its co-author: the message ends with a blank line and a
`Co-authored-by:` trailer naming it, for example:

    Co-authored-by: Cursor <cursoragent@cursor.com>
    Co-authored-by: DeepSeek Harness <noreply@deepseek.com>

## Test environment

Find a suitable installed mamba/conda environment providing pytest and the audit dependencies; do not
prescribe or publish a machine-local environment name, or assume the shell's default Python has the
dependencies. See `src/tests/README.md` for selection, activation and CPU/CUDA commands. Pytest-based direct
script entry points also require pytest. Run CPU and CUDA checks in separate processes with `AUDIT_DEVICE`
set explicitly. An explicit CPU pytest session hides CUDA before collection, so GPU-only tests skip even
on a GPU host; the CUDA run verifies those paths separately.

## Parallel jobs: limit BLAS threads

The audits run one worker process per physical core (`run.jobs` in the config). NumPy's BLAS starts a thread per
CPU in every process unless told otherwise, so a multi-process run without a limit oversubscribes the machine
(the load climbs to many times the number of CPUs and the session can hang).

- The audit scripts (and `audit_core`) set `OPENBLAS_NUM_THREADS=1` before importing NumPy. Ad-hoc scripts and
  `python -` snippets that import NumPy (directly or through pandas/scipy) *before* importing an audit module do
  not get it: prefix the command with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`.
- Run one heavy job at a time: never start a process pool while another pool or full audit run is going.

## Use the machine efficiently: vectorize and parallelize

Use vectorized operations and parallel computing to speed up scripts whenever possible.

## GPU

The breakpoint search's and the correction's inner loops run on the GPU when PyTorch (with CUDA) and Triton are
installed (`audit_core/accel.py`). One process holds the GPU: the audits create their worker pool inside
`runner.gpu_server()`, and the workers send it their batches. Each CUDA context consumes GPU memory, so ad-hoc
scripts that run a process pool over `fitting` should do the same (wrap the pool in `runner.gpu_server()`); a
process that calls `fitting` without the server uses the GPU itself.
`AUDIT_DEVICE=cpu` forces NumPy (e.g. to compare the two).
