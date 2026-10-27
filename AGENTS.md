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

## Commits

A commit the agent makes always carries its co-author: the message ends with a blank line and a
`Co-authored-by:` trailer naming it, for example:

    Co-authored-by: Cursor <cursoragent@cursor.com>
    Co-authored-by: DeepSeek Harness <noreply@deepseek.com>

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
installed (`audit_core/accel.py`; the results agree with NumPy's to ~1e-12). One process holds the GPU: the audits
create their worker pool inside `runner.gpu_server()`, and the workers send it their batches. A CUDA context alone
takes ~0.6 GB of GPU memory, so ad-hoc scripts that run a process pool over `fitting` should do the same (wrap the
pool in `runner.gpu_server()`); a process that calls `fitting` without the server uses the GPU itself.
`AUDIT_DEVICE=cpu` forces NumPy (e.g. to compare the two).
